// A pass over the entries of a Ring, which reads the ghost values of each rank.
#pragma once

#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/run_pass.hpp>

#include "ring.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <iterator>
#include <span>
#include <tuple>
#include <vector>

// The results of a pass on this rank alone. They have no ghosts that a pass would combine, which
// makes all ranks wait for each other at its end.
struct LocalResults {
  using value_type = double;
  std::vector<double> numbers;
  explicit LocalResults(const Ring& ring)
      : numbers(ring.owned(ring.rank()).size() * std::size_t{Ring::components}) {}
  std::span<double> values() { return numbers; }
  void zero() { std::ranges::fill(numbers, 0.0); }
};

// Where each rank finds the values around its entries.
class RingCells {
  struct Itself {
    static constexpr int size = 1;
    ansatz::core::LocalIndex operator()(ansatz::core::LocalIndex value, int /*i*/) const {
      return value;
    }
  };
  // The places before and behind each value, one pair after the other.
  struct Ends {
    static constexpr int size = 2;
    const ansatz::core::LocalIndex* places;
    ansatz::core::LocalIndex operator()(ansatz::core::LocalIndex value, int i) const {
      return places[(2 * value) + i];
    }
  };

 public:
  explicit RingCells(const Ring& ring) {
    const std::vector<int> own = ring.owned(ring.rank());
    std::vector<int> all = own;
    all.append_range(ring.ghosts(ring.rank()));
    // A ghost may be an entry of this rank as well, and has to be read as a ghost then.
    const auto find = [&](int entry, std::size_t from) {
      const auto begin = all.begin() + static_cast<std::ptrdiff_t>(from);
      return static_cast<ansatz::core::LocalIndex>(
          std::distance(all.begin(), std::ranges::find(begin, all.end(), entry)));
    };
    for (std::size_t i = 0; i < own.size(); ++i) {
      const auto place = static_cast<ansatz::core::LocalIndex>(i);
      const int before = (own[i] + Ring::entries - 1) % Ring::entries;
      const int behind = (own[i] + 1) % Ring::entries;
      const ansatz::core::LocalIndex left = i == 0 ? find(before, own.size()) : place - 1;
      const ansatz::core::LocalIndex right =
          i + 1 == own.size() ? find(behind, own.size()) : place + 1;
      for (int c = 0; c < Ring::components; ++c) {
        ends_.push_back((left * Ring::components) + c);
        ends_.push_back((right * Ring::components) + c);
      }
    }
    // The first and the last entry read ghosts, so their values come last.
    const auto values = static_cast<ansatz::core::LocalIndex>(ends_.size() / 2);
    constexpr ansatz::core::LocalIndex at_an_end = Ring::components;
    for (ansatz::core::LocalIndex i = at_an_end; i < values - at_an_end; ++i) { cells_.push_back(i); }
    interior_ = static_cast<ansatz::core::LocalIndex>(cells_.size());
    for (ansatz::core::LocalIndex i = 0; i < values; ++i) {
      if (i < at_an_end or i >= values - at_an_end) { cells_.push_back(i); }
    }
  }

  // Adds each value of `in`, times `a` to the value before it in `out`, and times `b` to the one
  // behind it, after setting `out` to 0. This writes to ghosts.
  template <class In, class Out>
  ansatz::core::Result<void, ansatz::core::EvaluationError> add_to_neighbors(
      double a, double b, const In& in, Out& out, const std::function<void()>& when_reading,
      ansatz::core::PassOptions options = {}) const {
    out.zero();
    // It reads no ghosts at all, so its batches write to them before the pass waits.
    const ansatz::core::ListedCellBatches<4> all_interior(
        cells_, static_cast<ansatz::core::LocalIndex>(cells_.size()));
    return ansatz::core::run_pass(
        in.layout().context(), all_interior,
        [a, b, call = &when_reading](const auto& /*batch*/, const auto& reads, auto& ends) {
          (*call)();
          ends[0] = a * std::get<0>(reads)[0];
          ends[1] = b * std::get<0>(reads)[0];
          return ansatz::core::EvaluationError::none;
        },
        std::tuple{ansatz::core::gather_from(in, Itself())},
        ansatz::core::scatter_into<ansatz::core::Combine::add>(out, Ends{ends_.data()}), options);
  }

  // Sets each value of `out` to `a` times the value before it and `b` times the one behind it.
  // Calls `when_reading` at each batch.
  template <class In, class Out>
  ansatz::core::Result<void, ansatz::core::EvaluationError> combine_neighbors(
      double a, double b, const In& in, Out& out,
      const std::function<void()>& when_reading = [] {},
      ansatz::core::PassOptions options = {}) const {
    using T = typename Out::value_type;
    out.zero();
    return ansatz::core::run_pass(
        in.layout().context(), batches(),
        [a, b, call = &when_reading](const auto& /*batch*/, const auto& reads, auto& local) {
          (*call)();
          const auto& [ends] = reads;
          local[0] = ansatz::core::Simd<T, 4>([&](int lane) {
            return static_cast<T>(a * static_cast<double>(ends[0][lane]) +
                                  b * static_cast<double>(ends[1][lane]));
          });
          return ansatz::core::EvaluationError::none;
        },
        std::tuple{ansatz::core::gather_from(in, Ends{ends_.data()})},
        ansatz::core::scatter_into<ansatz::core::Combine::add>(out, Itself()), options);
  }

  // Sets each value of `out` to the one before it in `first` plus 100 times the one behind it in
  // `second`. Calls `when_reading` at each batch.
  template <class First, class Second, class Out>
  ansatz::core::Result<void, ansatz::core::EvaluationError> combine_two(
      const First& first, const Second& second, Out& out,
      const std::function<void()>& when_reading = [] {}) const {
    out.zero();
    const Ends ends{ends_.data()};
    return ansatz::core::run_pass(
        first.layout().context(), batches(),
        [call = &when_reading](const auto& /*batch*/, const auto& reads, auto& local) {
          (*call)();
          const auto& [before, behind] = reads;
          local[0] = before[0] + 100.0 * behind[1];
          return ansatz::core::EvaluationError::none;
        },
        std::tuple{ansatz::core::gather_from(first, ends), ansatz::core::gather_from(second, ends)},
        ansatz::core::scatter_into<ansatz::core::Combine::add>(out, Itself()));
  }

 private:
  [[nodiscard]] ansatz::core::ListedCellBatches<4> batches() const { return {cells_, interior_}; }

  std::vector<ansatz::core::LocalIndex> ends_;
  std::vector<ansatz::core::LocalIndex> cells_;  // one for each value, those without ghosts first
  ansatz::core::LocalIndex interior_ = 0;        // how many of them read no ghosts
};

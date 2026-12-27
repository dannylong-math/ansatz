#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/max_over_ranks.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/sum_over_ranks.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../recording_communication.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::Lifetime;
using Serial = core::backend::Serial;
using Recording = RecordingCommunication<core::comm::Mpi>;

static_assert(core::DistributedVector<linalg::Vector<double, Serial, core::comm::Mpi>>);
static_assert(core::DistributedVector<linalg::Vector<float, Serial, core::comm::Mpi>>);

// The part of rank `rank` if `count` values are divided evenly, except that rank 1 gets none.
core::IndexRange part_of(int rank, int size, int count) {
  const int ranks = std::max(size - 1, 1);  // that have values
  const int place = rank > 1 ? rank - 1 : rank;
  if (rank == 1) { return {.begin = 0, .end = 0}; }
  return {.begin = count * place / ranks, .end = count * (place + 1) / ranks};
}

// The same two vectors of 12 values, divided among any number of ranks.
template <class T>
struct Vectors {
  static constexpr std::array x_values{3.0, 0.0, -4.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0};
  static constexpr std::array y_values{1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 1.0, 0.5};

  Vectors() {
    registry.allocate();
    std::ranges::fill(x.values(), T(1000));  // the ghost values would show up in every result
    std::ranges::fill(y.values(), T(1000));
    for (core::LocalIndex i = own.begin; i < own.end; ++i) {
      const auto here = static_cast<std::size_t>(i - own.begin);
      x.values()[here] = static_cast<T>(x_values[static_cast<std::size_t>(i)]);
      y.values()[here] = static_cast<T>(y_values[static_cast<std::size_t>(i)]);
    }
  }

  core::Context<Serial, Recording> context{Serial(), Recording()};
  core::MemoryRegistry<Serial, Recording> registry{context};
  core::IndexRange own =
      part_of(context.communication().rank(), context.communication().size(), 12);
  linalg::Layout<Serial, Recording> layout{
      registry.create_layout({.owned = own.end - own.begin, .ghost = 3})};
  linalg::Vector<T, Serial, Recording> x = layout.template create_vector<T>(Lifetime::persistent);
  linalg::Vector<T, Serial, Recording> y = layout.template create_vector<T>(Lifetime::persistent);
};

// Expects the same bits on every rank.
template <class T>
void expect_same_on_all_ranks(T result) {
  using Bits = std::conditional_t<sizeof(T) == 4, std::int32_t, std::int64_t>;
  const core::comm::Mpi communication;
  const auto bits = std::bit_cast<Bits>(result);
  std::array largest{bits, static_cast<Bits>(~bits)};  // the second one finds the smallest
  communication.max(largest);
  expect(that % largest[0] == bits);
  expect(that % static_cast<Bits>(~largest[1]) == bits);
}

const suite<"vector on several ranks"> vector_ranks_suite = [] {
  tag("fn:ansatz::linalg::Vector") / "dot and norms cover the owned values of all ranks"_test =
      []<class T>() {
        Vectors<T> v;
        auto& reductions = v.context.communication().log->reductions;
        // x x = 9 + 16 + 4 + 16 = 45, y y = 34.25, (x y)^2 = 9 + 144 + 2 + 4 + 4 + 1 = 164
        expect(that % v.x.dot(v.y) == T(-6));
        expect(that % v.x.norm() == static_cast<T>(std::sqrt(45.0)));
        expect(that % v.x.wrms_norm(v.y) == static_cast<T>(std::sqrt(164.0 / 12)));
        expect(that % v.x.weighted_max_norm(v.y) == T(12));
        expect(that % v.x.max_norm() == T(4));
        expect(that % reductions.size() == 5U) << "one message for each";
      } | std::tuple<double, float>{};

  tag("fn:ansatz::linalg::Vector::weighted_max_norm") /
      "a NaN on one rank reaches all of them"_test = [](int rank_with_nan) {
    Vectors<double> v;
    const core::comm::Mpi communication;
    if (rank_with_nan >= communication.size()) {
      expect(true) << "there is no such rank";
      return;
    }
    if (rank_with_nan == communication.rank() and not v.x.owned_values().empty()) {
      v.x.owned_values().back() = std::numeric_limits<double>::quiet_NaN();
    }
    const bool rank_has_values = rank_with_nan != 1;
    expect(that % std::isnan(v.x.weighted_max_norm(v.y)) == rank_has_values);
    expect(that % std::isnan(v.x.max_norm()) == rank_has_values);
    expect(that % std::isnan(v.x.norm()) == rank_has_values);
  } | std::vector{0, 1, 2, 3};

  tag("fn:ansatz::linalg::Vector::local_dot") / "several results share one message"_test = [] {
    Vectors<double> v;
    const auto& communication = v.context.communication();
    const bool failed = communication.rank() == communication.size() - 1;
    const auto [dot, norm, error, failures] =
        core::sum_over_ranks(v.context, v.x.local_dot(v.y), v.x.local_norm(),
                             v.x.local_wrms_norm(v.y), core::local_count(failed));
    expect(that % dot == -6.0);
    expect(that % norm == std::sqrt(45.0));
    expect(that % error == std::sqrt(164.0 / 12));
    expect(that % failures == 1);
    expect(that % communication.log->reductions == std::vector<std::size_t>{5});
  };

  tag("fn:ansatz::linalg::Vector::local_max_norm") /
      tag("fn:ansatz::linalg::Vector::local_weighted_max_norm") /
      "the parts of the ranks give the largest value of all"_test = [] {
    const Vectors<double> v;
    expect(that % core::max_over_ranks(v.context, v.x.local_max_norm()) == 4.0);
    expect(that % core::max_over_ranks(v.context, v.x.local_weighted_max_norm(v.y)) == 12.0);
    expect(that % v.context.communication().log->reductions.size() == 2U) << "none for the parts";
  };

  tag("fn:ansatz::linalg::Vector::local_dot") / "work can go on while a result travels"_test = [] {
    Vectors<double> v;
    auto pending = core::start_sum_over_ranks(v.context, v.x.local_dot(v.y), v.y.local_norm());
    v.y = 2 * v.x;  // the result is that of the values before
    expect(that % v.y.dot(v.x) == 90.0);
    const auto [dot, norm] = pending.wait();
    expect(that % dot == -6.0);
    expect(that % norm == std::sqrt(34.25));
  };

  tag("fn:ansatz::linalg::Vector::set_random") / "gives each rank other numbers, without a message"_test = [] {
    const core::Context<Serial, Recording> context{Serial(), Recording()};
    core::MemoryRegistry<Serial, Recording> registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 2}));
    auto x = layout.create_vector<double>(Lifetime::persistent);
    registry.allocate();
    x.set_random(7);
    // Computed in Python from the definition of SplitMix64.
    constexpr std::array first{-0.78121095086365, 0.8183589972094503};
    constexpr std::array second{0.3359640658994105, 0.10477006678395373};
    const int rank = context.communication().rank();
    for (std::size_t i = 0; i < 2; ++i) {
      expect((x.values()[i] == first.at(i)) == (rank == 0)) << "i=" << i;
      expect((x.values()[i] == second.at(i)) == (rank == 1)) << "i=" << i;
    }
    expect(context.communication().log->reductions.empty());
  };

  // The parts of the ranks nearly cancel: 1e16 + 1 - 1e16 is 0 or 1, depending on which two are
  // added first. It takes the three ranks with values of a run on 4 ranks to see this. With fewer,
  // the test cannot fail because of the order.
  tag("fn:ansatz::linalg::Vector::dot") / "is the same each time and on all ranks"_test =
      []<class T>() {
        Vectors<T> v;
        const int rank = v.context.communication().rank();
        std::ranges::fill(v.x.owned_values(), T(0));
        std::ranges::fill(v.y.owned_values(), T(1));
        if (not v.x.owned_values().empty()) {
          constexpr std::array parts{1e16, 0.0, 1.0, -1e16};
          v.x.owned_values()[0] = static_cast<T>(parts[static_cast<std::size_t>(rank)]);
        }
        const T first = v.x.dot(v.y);
        for (int repetition = 0; repetition < 20; ++repetition) {
          const int place = (rank + repetition) % 4;  // the ranks arrive in changing order
          std::this_thread::sleep_for(std::chrono::microseconds(200 * place));
          const T result = v.x.dot(v.y);
          expect(that % result == first) << "repetition=" << repetition;
          expect_same_on_all_ranks(result);
        }
      } | std::tuple<double, float>{};
};
}  // namespace

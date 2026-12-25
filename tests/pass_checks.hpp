// Tests of core::run_pass for any backend, on small artificial grids.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/core/simd.hpp>

#include <span>
#include <string_view>
#include <tuple>
#include <vector>

// Cells in a row: cell i lies between the nodes i and i + 1.
struct Line {
  static constexpr int size = 2;
  ansatz::core::LocalIndex operator()(ansatz::core::LocalIndex cell, int i) const {
    return cell + i;
  }
};

// One value for each cell.
struct PerCell {
  static constexpr int size = 1;
  ansatz::core::LocalIndex operator()(ansatz::core::LocalIndex cell, int /*i*/) const {
    return cell;
  }
};

// The simplest thing with values. Real programs use the arrays of a registry or vectors.
template <class T>
struct Numbers {
  std::vector<T> numbers;
  std::span<T> values() { return numbers; }
  std::span<const T> values() const { return numbers; }
};

// Fails if a value is negative in any lane, and otherwise passes the values on.
struct CopyPositive {
  ansatz::core::EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& out) const {
    const auto& [u] = in;
    out = u;
    if (ansatz::core::any_of(u[0] < 0)) { return ansatz::core::EvaluationError::invalid_state; }
    if (ansatz::core::any_of(u[0] == 0)) { return ansatz::core::EvaluationError::other; }
    return ansatz::core::EvaluationError::none;
  }
};

template <class... Backends>
void add_pass_tests() {
  using namespace boost::ut;
  using namespace std::string_view_literals;
  namespace core = ansatz::core;
  using core::CellBatches;
  using core::Combine;
  using core::EvaluationError;

  tag("fn:ansatz::core::run_pass") / "adds what neighboring cells contribute"_test = []<class B>() {
    const core::Context context{B()};
    const Numbers<double> u{{0, 1, 4, 9, 16, 25, 36, 49}};
    Numbers<double> out{std::vector<double>(8, 100.0)};
    // Seven cells, so the last batch has three.
    const auto result = core::run_pass(
        context, CellBatches<4>({.begin = 0, .end = 7}),
        [](const auto& /*batch*/, const auto& in, auto& local) {
          const auto& [v] = in;
          local[0] = v[0] - v[1];
          local[1] = v[1] - v[0];
          return EvaluationError::none;
        },
        std::tuple{core::gather_from(u, Line())}, core::scatter_into<Combine::add>(out, Line()));
    expect(static_cast<bool>(result));
    // Second differences of the squares, on top of the 100 that was there.
    expect(that % out.numbers == std::vector<double>{99, 98, 98, 98, 98, 98, 98, 113});
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / "leaves alone what a kernel does not write"_test = []<class B>() {
    const core::Context context{B()};
    const auto write_nothing = [](const auto&, const auto&, auto&) { return EvaluationError::none; };
    Numbers<double> sum{{-1, -2, -3}};
    const CellBatches<2> batches({.begin = 0, .end = 2});
    const auto added = core::run_pass(context, batches, write_nothing, std::tuple{},
                                      core::scatter_into<Combine::add>(sum, Line()));
    expect(static_cast<bool>(added));
    expect(that % sum.numbers == std::vector<double>{-1, -2, -3});
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / "tells the kernel which cells it computes"_test = []<class B>() {
    const core::Context context{B()};
    Numbers<double> out{std::vector<double>(10)};
    // Cells 3 to 8, in batches of four and two.
    const auto result = core::run_pass(
        context, CellBatches<4>({.begin = 3, .end = 9}),
        [](const auto& batch, const auto& /*in*/, auto& local) {
          local[0] = core::Simd<double, 4>([&](int lane) { return 10 * batch[lane] + batch.size(); });
          return EvaluationError::none;
        },
        std::tuple{}, core::scatter_into<Combine::add>(out, PerCell()));
    expect(static_cast<bool>(result));
    expect(that % out.numbers == std::vector<double>{0, 0, 0, 34, 44, 54, 64, 72, 82, 0});
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / "a failure names the first failing batch"_test = []<class B>() {
    const core::Context context{B()};
    const Numbers<double> in{{1, 1, 1, 1, 1, 0, 1, 1, 1, -1}};
    Numbers<double> out{std::vector<double>(10)};
    const auto run = [&](core::IndexRange cells) {
      return core::run_pass(context, CellBatches<4>(cells), CopyPositive(),
                            std::tuple{core::gather_from(in, PerCell())},
                            core::scatter_into<Combine::add>(out, PerCell()));
    };
    const auto both = run({.begin = 0, .end = 10});
    expect(not both) << fatal;
    expect(both.error().error_code == EvaluationError::other);
    expect(that % both.error().message == "other in batch 1 (cells 4, 5, 6, 7)"sv);
    // The other batches are computed all the same.
    expect(that % out.numbers == std::vector<double>{1, 1, 1, 1, 0, 0, 0, 0, 0, 0});

    const auto incomplete = run({.begin = 8, .end = 10});
    expect(not incomplete) << fatal;
    expect(incomplete.error().error_code == EvaluationError::invalid_state);
    expect(that % incomplete.error().message == "invalid_state in batch 0 (cells 8, 9)"sv);
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / "missing cells of the last batch cannot fail"_test = []<class B>() {
    const core::Context context{B()};
    // The value behind the last cell is one that the kernel rejects.
    const Numbers<double> in{{1, 2, 3, 4, 5, -1, -1, -1}};
    Numbers<double> out{std::vector<double>(8)};
    const auto result = core::run_pass(context, CellBatches<4>({.begin = 0, .end = 5}),
                                       CopyPositive(), std::tuple{core::gather_from(in, PerCell())},
                                       core::scatter_into<Combine::add>(out, PerCell()));
    expect(static_cast<bool>(result));
    expect(that % out.numbers == std::vector<double>{1, 2, 3, 4, 5, 0, 0, 0});
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / "succeeds without cells"_test = []<class B>() {
    const core::Context context{B()};
    const auto fail = [](const auto&, const auto&, auto&) { return EvaluationError::other; };
    const Numbers<double> in; // empty, as on a rank without cells
    Numbers<double> out;
    const auto result = core::run_pass(context, CellBatches<4>({.begin = 2, .end = 2}), fail,
                                       std::tuple{core::gather_from(in, PerCell())},
                                       core::scatter_into<Combine::add>(out, PerCell()));
    expect(static_cast<bool>(result));
  } | std::tuple<Backends...>{};
}

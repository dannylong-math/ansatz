#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/linalg/composed_operators.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/inner_solve.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/neumann_series.hpp>
#include <ansatz/linalg/precision_cast.hpp>

#include "ring.hpp"
#include "ring_operators.hpp"

#include <cstddef>
#include <limits>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;

// What entry i holds. The second component is 100 more.
std::vector<double> all_entries() {
  std::vector<double> x(Ring::entries);
  for (std::size_t i = 0; i < x.size(); ++i) { x[i] = static_cast<double>(i * i); }
  return x;
}

const suite<"composed operators on several ranks"> composed_operators_ranks_suite = [] {
  tag("fn:ansatz::linalg::SumOperator::apply") / tag("fn:ansatz::linalg::ComposedOperator::apply") /
      "each part gets the ghost values that it needs"_test = [](bool some_ranks_empty) {
    Ring ring(some_ranks_empty);
    RingTransport a(ring);
    // 2 A A + A
    linalg::SumOperator nested(
        linalg::ScaledOperator(2, linalg::ComposedOperator(a, a, ring.layout())), a, ring.layout());
    ring.connect(nested);
    auto x = ring.create_vector<double>();
    auto y = ring.create_vector<double>();
    const std::vector<int> own = ring.owned(ring.rank());
    const std::vector<double> all = all_entries();
    for (std::size_t i = 0; i < own.size(); ++i) {
      const double value = all[static_cast<std::size_t>(own[i])];
      x.values()[2 * i] = value;
      x.values()[2 * i + 1] = value + 100;
    }
    expect(bool(nested.apply(x, y)));

    const std::vector<double> once = ring_transport(all);
    const std::vector<double> twice = ring_transport(once);
    for (std::size_t i = 0; i < own.size(); ++i) {
      const auto entry = static_cast<std::size_t>(own[i]);
      const double expected = 2 * twice[entry] + once[entry];
      expect(that % y.values()[2 * i] == expected) << "entry=" << entry;
      expect(that % y.values()[2 * i + 1] == expected + 300) << "each A multiplies a constant by 1";
    }
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::SumOperator::apply") / tag("fn:ansatz::linalg::ComposedOperator::apply") /
      "a rank goes on after a failure, and only it reports one"_test = [](int failing) {
    Ring ring(false);
    RingTransport a(ring, failing);
    linalg::SumOperator nested(
        linalg::ComposedOperator(a, a, ring.layout()),
        linalg::ScaledOperator(2, linalg::ComposedOperator(a, a, ring.layout())), ring.layout());
    ring.connect(nested);
    const auto x = ring.create_vector<double>();
    auto y = ring.create_vector<double>();
    const auto result = nested.apply(x, y);
    const bool is_last_rank = ring.rank() + 1 == ring.size();
    expect(that % bool(result) == not is_last_rank);
    if (is_last_rank and not result) {
      expect(result.error().error_code == core::EvaluationError::invalid_state);
    }
    expect(that % a.applications == 4) << "the other ranks wait for the messages of each";
    expect(bool(nested.apply(x, y))) << "the ranks are still in step";
  } | std::vector{1, 2, 3, 4};

  tag("fn:ansatz::linalg::NeumannSeries::apply") /
      "a rank goes on with the series after a failure"_test = [](int failing) {
    Ring ring(false);
    RingTransport n(ring, failing);
    linalg::NeumannSeries series(n, 3, ring.layout());
    ring.connect(series);
    const auto x = ring.create_vector<double>();
    auto y = ring.create_vector<double>();
    expect(that % bool(series.apply(x, y)) == (ring.rank() + 1 != ring.size()));
    expect(that % n.applications == 3);
    expect(bool(series.apply(x, y))) << "the ranks are still in step";
  } | std::vector{1, 2, 3};

  tag("fn:ansatz::linalg::InnerSolve::apply") / "a failure on one rank ends the solves of all"_test =
      [](int failing) {
    Ring ring(false);
    RingTransport a(ring);
    RingTransport inner_a(ring, failing);
    linalg::Gmres outer({}, ring.layout());
    linalg::Gmres inner({}, ring.layout());
    ring.connect(outer);
    ring.connect(inner);
    linalg::InnerSolve inverse({.relative_tolerance = 1e-2}, inner, inner_a);
    auto b = ring.create_vector<double>();
    auto x = ring.create_vector<double>();
    const std::vector<int> own = ring.owned(ring.rank());
    for (std::size_t i = 0; i < own.size(); ++i) { b.values()[2 * i] = own[i] * own[i]; }
    const auto result = outer.solve(a, inverse, b, x, 1e-10);
    expect(not result) << fatal;
    expect(result.error().error_code == linalg::LinearSolveError::evaluation_failed);
    expect(that % inner_a.applications == failing);
    expect(bool(outer.solve(a, inverse, b, x, 1e-10))) << "the ranks are still in step";
  } | std::vector{1, 3, 9};

  tag("fn:ansatz::linalg::InnerSolve::apply") / "ranks stay together if one gives it NaN"_test = [] {
    Ring ring(false);
    RingTransport a(ring);
    linalg::Gmres inner({}, ring.layout());
    ring.connect(inner);
    linalg::ComposedOperator product(linalg::InnerSolve({}, inner, a), a, ring.layout());
    ring.connect(product);
    auto x = ring.create_vector<double>();
    auto y = ring.create_vector<double>();
    if (ring.rank() == 0) { x.values()[5] = std::numeric_limits<double>::quiet_NaN(); }
    const auto result = product.apply(x, y);
    expect(not result) << fatal;
    expect(result.error().error_code == core::EvaluationError::inner_solve_failed);
  };

  tag("fn:ansatz::linalg::PrecisionCast::apply") /
      "an inner solve in float exchanges its own ghost values"_test = [](int failing) {
    Ring ring(true);
    RingTransport a(ring);
    RingTransport inner_a(ring, failing);
    linalg::Gmres outer({}, ring.layout());
    linalg::Gmres<Ring::Vector<float>> inner({}, ring.layout());
    ring.connect(outer);
    ring.connect(inner);
    linalg::PrecisionCast inverse(linalg::InnerSolve({.relative_tolerance = 1e-3}, inner, inner_a), ring.layout());
    ring.connect(inverse);
    auto b = ring.create_vector<double>();
    auto x = ring.create_vector<double>();
    const std::vector<int> own = ring.owned(ring.rank());
    for (std::size_t i = 0; i < own.size(); ++i) { b.values()[2 * i] = own[i] * own[i]; }
    constexpr double tolerance = 1e-11;
    const auto result = outer.solve(a, inverse, b, x, tolerance);
    expect(that % bool(result) == (failing == 0)) << "on all ranks";
    if (failing > 0) { expect(bool(outer.solve(a, inverse, b, x, tolerance))) << "still in step"; }
    expect(that % outer.last_statistics().step <= 6) << "each step gains a factor of about 1000";
  } | std::vector{0, 4};
};
}  // namespace

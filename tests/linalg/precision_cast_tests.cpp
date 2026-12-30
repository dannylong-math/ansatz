#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/composed_operators.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/inner_solve.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/neumann_series.hpp>
#include <ansatz/linalg/precision_cast.hpp>
#include <ansatz/linalg/vector.hpp>

#include "krylov_problems.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using Vector = linalg::Vector<double>;
using FloatVector = linalg::Vector<float>;

struct FloatIdentity {
  std::string failure;
  Evaluation apply(const FloatVector& x, FloatVector& y) const {
    y = x;
    if (failure.empty()) { return core::ok(); }
    return core::recoverable(core::EvaluationError::invalid_state, failure);
  }
};

// A diagonal matrix of any size, whose entries grow from `first` by `step`, and start again after 10.
struct Growing {
  double first;
  double step;
  template <class V>
  Evaluation apply(const V& x, V& y) const {
    for (std::size_t i = 0; i < x.owned_values().size(); ++i) {
      const double factor = first + step * static_cast<double>(i % 10);
      y.values()[i] = static_cast<typename V::value_type>(factor * double{x.values()[i]});
    }
    return core::ok();
  }
};

// Replaces A by H A, or A H, for the reflection H = I - 2 v v^T / (v^T v).
void reflect(Matrix& a, const std::vector<double>& v, bool from_the_left) {
  double square = 0;
  for (const double entry : v) { square += entry * entry; }
  for (std::size_t j = 0; j < v.size(); ++j) {
    const auto entry = [&](std::size_t i) -> double& { return from_the_left ? a.rows[i][j] : a.rows[j][i]; };
    double product = 0;
    for (std::size_t i = 0; i < v.size(); ++i) { product += v[i] * entry(i); }
    for (std::size_t i = 0; i < v.size(); ++i) { entry(i) -= 2 * product / square * v[i]; }
  }
}

// A matrix without symmetry, whose singular values go from 1 down to 1 / condition.
Matrix dense_with_condition(std::size_t n, double condition) {
  std::vector<double> singular_values(n);
  std::vector<double> left(n);
  std::vector<double> right(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto place = static_cast<double>(i);
    singular_values[i] = std::pow(condition, -place / static_cast<double>(n - 1));
    left[i] = std::sin(1 + place);
    right[i] = std::cos(place * place);
  }
  Matrix a = diagonal(singular_values);
  reflect(a, left, true);
  reflect(a, right, false);
  return a;
}

const suite<"precision cast"> precision_cast_suite = [] {
  tag("fn:ansatz::linalg::PrecisionCast::apply") / "rounds what goes in"_test = [] {
    System system(2);
    linalg::PrecisionCast identity(FloatIdentity{}, system.layout);
    static_assert(linalg::LinearOperator<decltype(identity), Vector>);
    system.connect(identity);
    system.set(system.b, {0.1, 0.5});
    expect(bool(identity.apply(system.b, system.x)));
    expect(that % system.solution() == std::vector{double{0.1F}, 0.5});
  };

  tag("fn:ansatz::linalg::PrecisionCast::apply") / "a more precise operator can be used as well"_test = [] {
    System<float> system(2);
    linalg::PrecisionCast<Matrix, Vector> cast(diagonal({1.0 / 3, 3}), system.layout);
    system.connect(cast);
    system.set(system.b, {3, 1});
    expect(bool(cast.apply(system.b, system.x)));
    expect(that % system.solution() == std::vector{1.0, 3.0});
  };

  tag("fn:ansatz::linalg::PrecisionCast::apply") / "a failure is passed on"_test = [] {
    System system(2);
    linalg::PrecisionCast fails(FloatIdentity{"no density"}, system.layout);
    system.connect(fails);
    const auto result = fails.apply(system.b, system.x);
    expect(not result) << fatal;
    expect(that % result.error().message == std::string("no density"));
  };

  tag("fn:ansatz::linalg::PrecisionCast::apply") / "has to be connected first"_test = [] {
    System system(2);
    linalg::PrecisionCast identity(FloatIdentity{}, system.layout);
    expect(throws<core::FatalError>([&] { identity.apply(system.b, system.x).ignore(); }));
  };

  tag("fn:ansatz::linalg::PrecisionCast::after_resize") / "a temporary operator is told"_test = [] {
    System system(2);
    int resizes = 0;
    linalg::PrecisionCast identity(CountsResizes{&resizes}, system.layout);
    system.connect(identity);
    system.resize(3);
    expect(that % resizes == 1);
    expect(bool(identity.apply(system.b, system.x)));
    expect(that % system.solution() == std::vector{1.0, 1.0, 1.0});
  };

  tag("fn:ansatz::linalg::PrecisionCast") / tag("fn:ansatz::linalg::InnerSolve") /
      "an inner solve in float gives a solution as accurate as double"_test = [] {
    System system(50);
    Matrix a = transport(50);
    std::ranges::fill(system.b.values(), 1.0);
    linalg::Gmres outer({}, system.layout);
    linalg::Gmres<FloatVector> inner({.start_from_zero = true}, system.layout);
    linalg::PrecisionCast preconditioner(
        linalg::InnerSolve({.relative_tolerance = 1e-3}, inner, a), system.layout);
    system.connect(outer);
    system.connect(inner);
    system.connect(preconditioner);
    constexpr double tolerance = 1e-13;  // float alone stops at about 1e-6
    expect(bool(outer.solve(a, preconditioner, system.b, system.x, tolerance)));
    expect(that % a.residual(system.b, system.x) <= tolerance);
    expect(that % outer.last_statistics().step <= 6) << "each step gains a factor of about 1000";
    expect(that % inner.last_statistics().step > 5) << "the work is done in float";
  };

  tag("fn:ansatz::linalg::PrecisionCast") / tag("fn:ansatz::linalg::InnerSolveSettings::accept_any_progress") /
      "an inner solve in float helps beyond the precision of float"_test = [](double condition) {
    System system(40);
    Matrix a = dense_with_condition(40, condition);
    std::ranges::fill(system.x.values(), 1.0);
    expect(bool(a.apply(system.x, system.b)));  // so the solution is 1 everywhere
    system.x.zero();
    linalg::Gmres outer({.restart = 60}, system.layout);
    linalg::Gmres<FloatVector> inner({.restart = 60, .start_from_zero = true}, system.layout);
    linalg::PrecisionCast preconditioner(
        linalg::InnerSolve({.relative_tolerance = 1e-3, .accept_any_progress = true}, inner, a),
        system.layout);
    system.connect(outer);
    system.connect(inner);
    system.connect(preconditioner);
    constexpr double tolerance = 1e-13;
    const auto result = outer.solve(a, preconditioner, system.b, system.x, tolerance);
    expect(bool(result)) << (result ? "" : result.error().message);
    expect(that % a.residual(system.b, system.x) <= tolerance);
    expect(that % outer.last_statistics().step < 30) << "without a preconditioner it needs 40";
  } | std::vector{1e6, 1e8};

  tag("fn:ansatz::linalg::PrecisionCast") / tag("fn:ansatz::linalg::NeumannSeries") /
      "all operators can be nested, also after a change of the size"_test = [] {
    using linalg::ComposedOperator;
    using linalg::ScaledOperator;
    using linalg::SumOperator;
    System system(10);
    // The entries are 2, 2.1 and so on.
    SumOperator a(ScaledOperator(0.5, Growing{2, 0}), Growing{1, 0.1}, system.layout);
    using FloatSum = SumOperator<Growing, ScaledOperator<Growing>, FloatVector>;
    linalg::Gmres outer({}, system.layout);
    // A series that changes little, and then the inverse of A, computed in float.
    ComposedOperator preconditioner(
        linalg::PrecisionCast(
            linalg::InnerSolve({.relative_tolerance = 1e-2},
                               linalg::Gmres<FloatVector>({.start_from_zero = true}, system.layout),
                               FloatSum(Growing{1, 0}, ScaledOperator(1, Growing{1, 0.1}), system.layout)),
            system.layout),
        linalg::NeumannSeries(Growing{0, 0.01}, 2, system.layout), system.layout);
    system.connect(a);
    system.connect(outer);
    system.connect(preconditioner);
    for (const core::LocalIndex size : {10, 200, 5}) {
      system.resize(size);  // b is 1 everywhere
      constexpr double tolerance = 1e-13;
      expect(bool(outer.solve(a, preconditioner, system.b, system.x, tolerance))) << "size=" << size;
      expect(that % system.x.values().size() == static_cast<std::size_t>(size));
      for (std::size_t i = 0; i < system.x.values().size(); ++i) {
        expect(approx(system.x.values()[i], 1 / (2 + static_cast<double>(i % 10) / 10), tolerance)) << "i=" << i;
      }
    }
  };
};
}  // namespace

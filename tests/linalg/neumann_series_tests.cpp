#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/composed_operators.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/neumann_series.hpp>
#include <ansatz/linalg/vector.hpp>

#include "krylov_problems.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using Vector = linalg::Vector<double>;

// Fails in one application and leaves 0, but works in all others.
struct FailsAt {
  int failing;
  int applications = 0;
  Evaluation apply(const Vector& x, Vector& y) {
    y = x;
    if (++applications != failing) { return core::ok(); }
    y.zero();
    return core::recoverable(core::EvaluationError::invalid_state,
                             "failure " + std::to_string(applications));
  }
};

const suite<"neumann series"> neumann_series_suite = [] {
  tag("fn:ansatz::linalg::NeumannSeries::apply") / "adds up the powers of the operator"_test = [] {
    System system(2);
    system.set(system.b, {0, 1});
    Matrix n{{{2, 1}, {0, 3}}};
    // Its powers times b are {0, 1}, {1, 3}, {5, 9} and {19, 27}.
    struct Case {
      int degree;
      std::vector<double> sum;
    };
    for (const Case& c : {Case{0, {0, 1}}, Case{1, {1, 4}}, Case{2, {6, 13}}, Case{3, {25, 40}}}) {
      linalg::NeumannSeries series(n, c.degree, system.layout);
      system.connect(series);
      system.set(system.x, {7, 7});  // ignored
      n.applications = 0;
      expect(bool(series.apply(system.b, system.x)));
      expect(that % system.solution() == c.sum) << "degree=" << c.degree;
      expect(that % n.applications == c.degree);
    }
  };

  tag("fn:ansatz::linalg::NeumannSeries::apply") / "saves steps of GMRES that is not flexible"_test = [] {
    System system(50);
    std::ranges::fill(system.b.values(), 1.0);
    Matrix a = transport(50);
    // A = 2.1 (I - N), so the series is about 2.1 times the inverse of A.
    Matrix n = transport(50);
    for (std::size_t i = 0; i < 50; ++i) {
      for (double& number : n.rows[i]) { number /= -2.1; }
      n.rows[i][i] = 0;
    }
    linalg::Gmres solver({.restart = 50, .flexible = false}, system.layout);
    linalg::NeumannSeries series(n, 7, system.layout);
    system.connect(solver);
    system.connect(series);
    constexpr double tolerance = 1e-10;
    expect(bool(solver.solve(a, system.b, system.x, tolerance)));
    const int steps = solver.last_statistics().step;
    system.x.zero();
    expect(bool(solver.solve(a, series, system.b, system.x, tolerance)));
    expect(that % a.residual(system.b, system.x) <= tolerance);
    expect(that % (2 * solver.last_statistics().step) < steps);
  };

  tag("fn:ansatz::linalg::NeumannSeries::apply") / "the first failure is returned after all steps"_test =
      [](int failing) {
    System system(2);
    FailsAt n{failing};
    linalg::NeumannSeries series(n, 3, system.layout);
    system.connect(series);
    const auto result = series.apply(system.b, system.x);
    expect(not result) << fatal;
    expect(that % result.error().message == "failure " + std::to_string(failing));
    expect(that % n.applications == 3);
  } | std::vector{1, 2, 3};

  tag("fn:ansatz::linalg::NeumannSeries") / tag("fn:ansatz::linalg::NeumannSeries::after_resize") /
      "a temporary operator is owned, connected and resized"_test = [] {
    System system(2);
    int resizes = 0;
    linalg::NeumannSeries series(
        linalg::SumOperator(CountsResizes{&resizes}, CountsResizes{&resizes}, system.layout), 2, system.layout);
    system.connect(series);
    system.resize(100);
    expect(that % resizes == 2) << "one for each part";
    expect(bool(series.apply(system.b, system.x)));
    expect(that % system.solution() == std::vector<double>(100, 1 + 2 + 4));
  };

  tag("fn:ansatz::linalg::NeumannSeries") / "mistakes in its use are errors"_test = [] {
    System system(2);
    Matrix n = diagonal({1, 1});
    expect(throws<core::FatalError>([&] { linalg::NeumannSeries(n, -1, system.layout); }));
    linalg::NeumannSeries series(n, 1, system.layout);
    expect(throws<core::FatalError>([&] { series.apply(system.b, system.x).ignore(); })) << "not connected";
  };
};
}  // namespace

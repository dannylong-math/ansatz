#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/composed_operators.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/inner_solve.hpp>
#include <ansatz/linalg/vector.hpp>

#include "krylov_problems.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::EvaluationError;
using Vector = linalg::Vector<double>;

constexpr double nan = std::numeric_limits<double>::quiet_NaN();

struct Identity {
  static Evaluation apply(const Vector& x, Vector& y) {
    y = x;
    return core::ok();
  }
};

// A solver that wants to know about changes of the size.
struct NoticingSolver : linalg::Gmres<Vector> {
  int* resizes;
  NoticingSolver(const linalg::Layout<>& layout, int* count) : Gmres({}, layout), resizes(count) {}
  void after_resize() { ++*resizes; }
};

void expect_inner_solve_failed(const Evaluation& result, const std::string& message) {
  expect(not result) << fatal;
  expect(result.error().error_code == EvaluationError::inner_solve_failed);
  expect(result.error().message.contains(message)) << result.error().message;
}

const suite<"inner solve"> inner_solve_suite = [] {
  tag("fn:ansatz::linalg::InnerSolve::apply") / "applies the inverse"_test = [] {
    System system(3);
    linalg::Gmres solver({}, system.layout);
    system.connect(solver);
    Matrix a = diagonal({1, 2, 4});
    linalg::InnerSolve inverse({.relative_tolerance = 1e-13}, solver, a);
    system.set(system.b, {1, 4, 12});
    system.set(system.x, {nan, nan, nan});  // not a guess
    expect(bool(inverse.apply(system.b, system.x))) << fatal;
    constexpr double tolerance = 1e-12;
    expect(approx(system.x.values()[0], 1.0, tolerance));
    expect(approx(system.x.values()[1], 2.0, tolerance));
    expect(approx(system.x.values()[2], 3.0, tolerance));

    system.b.zero();
    expect(bool(inverse.apply(system.b, system.x)));
    expect(that % system.solution() == std::vector{0.0, 0.0, 0.0});
  };

  tag("fn:ansatz::linalg::InnerSolveSettings::relative_tolerance") /
      "does not depend on the size of the vector"_test = [](double size) {
    System system(50);
    linalg::Gmres solver({}, system.layout);
    system.connect(solver);
    Matrix a = transport(50);
    linalg::InnerSolve inverse({.relative_tolerance = 1e-3}, solver, a);
    std::ranges::fill(system.b.values(), size);
    expect(bool(inverse.apply(system.b, system.x)));
    const double relative = a.residual(system.b, system.x) / system.b.norm();
    expect(that % relative <= 1e-3);
    expect(that % relative > 1e-5) << "it stops once it is good enough";
  } | std::vector{1e-6, 1.0, 1e6};

  tag("fn:ansatz::linalg::InnerSolve::apply") / "preconditions GMRES, with a preconditioner of its own"_test = [] {
    System system(50);
    std::ranges::fill(system.b.values(), 1.0);
    linalg::Gmres outer({}, system.layout);
    linalg::Gmres inner({}, system.layout);
    system.connect(outer);
    system.connect(inner);
    Matrix a = transport(50);
    Matrix p = diagonal(std::vector(50, 1 / 2.1));
    linalg::InnerSolve inverse({.relative_tolerance = 1e-2}, inner, a, p);
    constexpr double tolerance = 1e-10;
    expect(bool(outer.solve(a, inverse, system.b, system.x, tolerance)));
    expect(that % a.residual(system.b, system.x) <= tolerance);
    expect(that % outer.last_statistics().step <= 7) << "each step gains a factor of about 100";
    expect(that % p.applications > 0);
  };

  tag("fn:ansatz::linalg::InnerSolve::apply") / "a failure of the operator is passed on"_test = [] {
    struct Fails {
      static Evaluation apply(const Vector& /*x*/, Vector& y) {
        y.zero();
        return core::recoverable(EvaluationError::invalid_state, "no density");
      }
    };
    System system(2);
    linalg::Gmres solver({}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 1});
    linalg::InnerSolve inverse({.accept_any_progress = true}, solver, Fails{});
    expect_inner_solve_failed(inverse.apply(system.b, system.x), "no density");
  };

  tag("fn:ansatz::linalg::InnerSolveSettings::accept_any_progress") /
      "decides whether a solve that ends early is a failure"_test = [] {
    System system(50);
    linalg::Gmres solver({.max_iterations = 3}, system.layout);
    system.connect(solver);
    std::ranges::fill(system.b.values(), 1.0);
    Matrix a = transport(50);
    linalg::InnerSolve strict({.relative_tolerance = 1e-10}, solver, a);
    expect_inner_solve_failed(strict.apply(system.b, system.x), "used all iterations");

    linalg::InnerSolve lenient({.relative_tolerance = 0, .accept_any_progress = true}, solver, a);
    expect(bool(lenient.apply(system.b, system.x)));
    expect(that % solver.last_statistics().step == 3);
    expect(that % a.residual(system.b, system.x) < 0.9 * system.b.norm()) << "the result so far";
  };

  tag("fn:ansatz::linalg::InnerSolveSettings::accept_any_progress") /
      "a solve that gained nothing is still a failure"_test = [](int max_iterations) {
    System system(50);
    linalg::Gmres solver({.restart = 2, .max_iterations = max_iterations}, system.layout);
    system.connect(solver);
    Matrix a = shift(50);
    system.b.zero();
    system.b.values()[0] = 1;
    linalg::InnerSolve inverse({.accept_any_progress = true}, solver, a);
    expect_inner_solve_failed(inverse.apply(system.b, system.x), "GMRES");
  } | std::vector{1, 2, 100};

  tag("fn:ansatz::linalg::InnerSolveSettings::accept_any_progress") /
      "an operator that fails after some progress is still a failure"_test = [] {
    struct FailsLater {
      Matrix a = transport(50);
      Evaluation apply(const Vector& x, Vector& y) {
        a.apply(x, y).ignore();
        if (a.applications < 10) { return core::ok(); }
        return core::recoverable(EvaluationError::invalid_state, "no density");
      }
    };
    System system(50);
    linalg::Gmres solver({.restart = 3}, system.layout);
    system.connect(solver);
    std::ranges::fill(system.b.values(), 1.0);
    linalg::InnerSolve inverse({.relative_tolerance = 0, .accept_any_progress = true}, solver, FailsLater{});
    expect_inner_solve_failed(inverse.apply(system.b, system.x), "no density");
    const auto& statistics = solver.last_statistics();
    expect(that % statistics.residual_norm < statistics.initial_residual_norm);
  };

  tag("fn:ansatz::linalg::InnerSolveSettings::accept_any_progress") /
      "an operator that gives NaN is still a failure"_test = [] {
    System system(2);
    linalg::Gmres solver({}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 1});
    linalg::InnerSolve inverse({.accept_any_progress = true}, solver, diagonal({nan, 1}));
    expect_inner_solve_failed(inverse.apply(system.b, system.x), "not finite");
  };

  tag("fn:ansatz::linalg::InnerSolve::apply") / "a vector that is not finite is a failure"_test = [](double bad) {
    System system(2);
    linalg::Gmres solver({}, system.layout);
    system.connect(solver);
    linalg::InnerSolve inverse({}, solver, diagonal({1, 2}));
    system.set(system.b, {bad, 1});
    expect_inner_solve_failed(inverse.apply(system.b, system.x), "the right-hand side of an inner solve");
  } | std::vector{nan, std::numeric_limits<double>::infinity()};

  tag("fn:ansatz::linalg::InnerSolveSettings::relative_tolerance") / "has to be from 0 to below 1"_test =
      [](double wrong) {
    System system(2);
    linalg::Gmres solver({}, system.layout);
    Matrix a = diagonal({1, 2});
    expect(throws<core::FatalError>([&] {
      const linalg::InnerSolve inverse({.relative_tolerance = wrong}, solver, a);
    }));
  } | std::vector{-1e-3, 1.0, nan};

  tag("fn:ansatz::linalg::InnerSolve") / "temporary parts are owned, connected and resized"_test = [] {
    System system(2);
    // (2 I + 2 I)^-1
    linalg::InnerSolve inverse(
        {.relative_tolerance = 1e-13}, linalg::Gmres({}, system.layout),
        linalg::SumOperator(linalg::ScaledOperator(2, Identity{}), linalg::ScaledOperator(2, Identity{}),
                            system.layout),
        linalg::ComposedOperator(Identity{}, Identity{}, system.layout));
    system.connect(inverse);
    system.registry.resize(system.layout, {.owned = 100}, []<class T>(std::span<const T>, std::span<T> to) {
      std::ranges::fill(to, T(8));
    });
    expect(bool(inverse.apply(system.b, system.x)));
    expect(approx(system.x.values()[0], 2.0, 1e-12));
    expect(approx(system.x.values()[99], 2.0, 1e-12));
  };

  tag("fn:ansatz::linalg::InnerSolve::after_resize") / "each temporary part is told"_test = [] {
    System system(2);
    int of_solver = 0;
    int of_operator = 0;
    int of_preconditioner = 0;
    linalg::InnerSolve inverse({}, NoticingSolver(system.layout, &of_solver), CountsResizes{&of_operator},
                               CountsResizes{&of_preconditioner});
    system.connect(inverse);
    system.resize(3);
    expect(that % of_solver == 1);
    expect(that % of_operator == 1);
    expect(that % of_preconditioner == 1);
    expect(bool(inverse.apply(system.b, system.x)));
    expect(approx(system.x.values()[2], 1.0, 1e-14));
  };
};
}  // namespace

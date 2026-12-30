// Systems of nonlinear equations for tests of solvers, and what they need to run on one rank.
#pragma once

#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/nonlin/nonlinear_solver.hpp>

#include <cstddef>
#include <ostream>
#include <utility>
#include <vector>

namespace ansatz::nonlin {
inline std::ostream& operator<<(std::ostream& out, SolveError error) {
  return out << to_string(error);
}
}  // namespace ansatz::nonlin

using Evaluation = ansatz::core::Result<void, ansatz::core::EvaluationError>;

// x^2 + y^2 = 25 and x y = 12, with the solution (4, 3) among others. The first equation can be
// written in another unit, which multiplies it.
struct CircleAndHyperbola {
  template <class V>
  Evaluation residual(const V& u, V& out) {
    const auto [x, y] = both(u);
    set(out, unit * (x * x + y * y - 25), x * y - 12);
    return ansatz::core::ok();
  }
  template <class V>
  Evaluation jvp_setup(const V& u) {
    const auto [x, y] = both(u);
    setup = {x, y};
    return ansatz::core::ok();
  }
  template <class V>
  Evaluation jvp(const V& /*u*/, const V& v, V& out) {
    const auto [dx, dy] = both(v);
    set(out, unit * 2 * (setup.x * dx + setup.y * dy), setup.x * dy + setup.y * dx);
    return ansatz::core::ok();
  }

  struct Pair {
    double x;
    double y;
  };
  static Pair both(const auto& u) { return {u.owned_values()[0], u.owned_values()[1]}; }
  template <class V>
  static void set(V& out, double first, double second) {
    out.owned_values()[0] = static_cast<typename V::value_type>(first);
    out.owned_values()[1] = static_cast<typename V::value_type>(second);
  }

  double unit = 1;
  Pair setup{};  // the state of the last jvp_setup, which jvp uses
};

// u^3 = b for each entry.
struct Cubes {
  template <class V>
  Evaluation residual(const V& u, V& out) {
    for (std::size_t i = 0; i < b.size(); ++i) {
      const double x = u.owned_values()[i];
      out.owned_values()[i] = x * x * x - b[i];
    }
    return ansatz::core::ok();
  }
  template <class V>
  Evaluation jvp_setup(const V& u) {
    for (std::size_t i = 0; i < b.size(); ++i) {
      slope[i] = 3 * u.owned_values()[i] * u.owned_values()[i];
    }
    return ansatz::core::ok();
  }
  template <class V>
  Evaluation jvp(const V& /*u*/, const V& v, V& out) {
    for (std::size_t i = 0; i < b.size(); ++i) { out.owned_values()[i] = slope[i] * v.owned_values()[i]; }
    return ansatz::core::ok();
  }

  std::vector<double> b;
  std::vector<double> slope = std::vector<double>(b.size());
};

// Also solves the linear systems exactly.
struct PreconditionedCubes : Cubes {
  template <class V>
  Evaluation precondition(const V& r, V& z) {
    for (std::size_t i = 0; i < b.size(); ++i) { z.owned_values()[i] = r.owned_values()[i] / slope[i]; }
    ++preconditioned;
    return ansatz::core::ok();
  }

  int preconditioned = 0;  // how often it was called
};

// The same with a preconditioner that has a setup of its own.
struct LaggedCubes : Cubes {
  template <class V>
  Evaluation precondition_setup(const V& u) {
    if (is_broken) { return ansatz::core::recoverable(ansatz::core::EvaluationError::invalid_state, "no setup"); }
    ++setups;
    old_slope = slope;  // from jvp_setup at the same state
    prepared_at = u.owned_values()[0];
    return ansatz::core::ok();
  }
  template <class V>
  Evaluation precondition(const V& r, V& z) {
    for (std::size_t i = 0; i < b.size(); ++i) { z.owned_values()[i] = r.owned_values()[i] / old_slope[i]; }
    return ansatz::core::ok();
  }

  bool is_broken = false;
  int setups = 0;
  double prepared_at = 0;  // the first unknown at the last setup
  std::vector<double> old_slope{};
};

// g(u) = 0 for one unknown. The Jacobian counts as 1, so that a full step from u leads to u - g(u).
template <class G>
struct UnitSlope {
  template <class V>
  Evaluation residual(const V& u, V& out) {
    out.owned_values()[0] = g(u.owned_values()[0]);
    return ansatz::core::ok();
  }
  template <class V>
  Evaluation jvp_setup(const V& /*u*/) {
    return ansatz::core::ok();
  }
  template <class V>
  Evaluation jvp(const V& /*u*/, const V& v, V& out) {
    out = v;
    return ansatz::core::ok();
  }

  G g;
};

enum class Function { residual, jvp_setup, jvp, precondition_setup, precondition };

// Reports a failure of another equation at one call of one of its functions, which does all its
// work first. With `is_failing` false, as on other ranks, it changes nothing.
template <class E>
struct FailsAt {
  template <class V>
  Evaluation residual(const V& u, V& out) {
    return check(Function::residual, equation.residual(u, out));
  }
  template <class V>
  Evaluation jvp_setup(const V& u) {
    return check(Function::jvp_setup, equation.jvp_setup(u));
  }
  template <class V>
  Evaluation jvp(const V& u, const V& v, V& out) {
    return check(Function::jvp, equation.jvp(u, v, out));
  }
  template <class V>
    requires ansatz::nonlin::PreconditionedEquation<E, V>
  Evaluation precondition(const V& r, V& z) {
    return check(Function::precondition, equation.precondition(r, z));
  }
  template <class V>
    requires ansatz::nonlin::PreconditionerSetup<E, V>
  Evaluation precondition_setup(const V& u) {
    return check(Function::precondition_setup, equation.precondition_setup(u));
  }
  Evaluation check(Function called, Evaluation result) {
    if (called != function or ++calls != failing_call or not is_failing) { return result; }
    return std::move(result).and_also([] {
      return Evaluation(ansatz::core::recoverable(ansatz::core::EvaluationError::invalid_state, "no density"));
    });
  }

  E equation;
  Function function;
  int failing_call;
  bool is_failing = true;
  int calls = 0;  // of the function that fails
};

// A state on one rank, a Newton solver for it, and GMRES for its linear systems.
template <class T = double>
struct Newton {
  using Vector = ansatz::linalg::Vector<T>;

  explicit Newton(const std::vector<T>& guess, const ansatz::nonlin::NewtonSettings& settings = {},
                  const ansatz::linalg::GmresSettings& linear_settings = {.start_from_zero = true})
      : layout(registry.create_layout(
            {.owned = static_cast<ansatz::core::LocalIndex>(guess.size())})),
        gmres(linear_settings, layout), solver(settings, layout) {
    registry.connect(gmres);
    registry.connect(solver);
    solver.add_linear_solver(gmres);
    registry.allocate();
    set(u, guess);
  }

  static void set(Vector& vector, const std::vector<T>& numbers) {
    for (std::size_t i = 0; i < numbers.size(); ++i) { vector.values()[i] = numbers[i]; }
  }
  [[nodiscard]] Vector create() const {
    return layout.template create_vector<T>(ansatz::core::Lifetime::persistent);
  }

  ansatz::core::Context<> context;
  ansatz::core::MemoryRegistry<> registry{context};
  ansatz::linalg::Layout<> layout;
  Vector u = create();
  ansatz::linalg::Gmres<Vector> gmres;
  ansatz::nonlin::NewtonSolver<Vector> solver;
};

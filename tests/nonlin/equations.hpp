// Systems of nonlinear equations for tests of solvers.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/nonlin/nonlinear_solver.hpp>

#include <ostream>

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

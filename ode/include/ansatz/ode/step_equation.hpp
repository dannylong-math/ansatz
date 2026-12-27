/// @file
/// The nonlinear equations that an implicit method solves in each step.
#pragma once

#include <ansatz/core/result.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/nonlinear_solver.hpp>
#include <ansatz/sbp/time_slab.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace ansatz::ode::detail {

// The functions of an equation F(t, u, u_dot) = 0. All of them set every entry of their output.
template <core::DistributedVector V> struct ImplicitFunctions {
  std::function<EvaluationResult(double, const V&, const V&, V&)> residual;
  std::function<EvaluationResult(double, const V&, const V&)> jvp_setup; // or empty
  std::function<EvaluationResult(double, const V&, const V&, const V&, const V&, V&)> jvp;
  std::function<EvaluationResult(const V&, V&)> precondition; // or empty

  // The same for all nodes of a slab in one call. Each can be empty.
  using Times = std::span<const double>;
  using In = std::span<const V>;
  using Out = std::span<V>;
  std::function<EvaluationResult(Times, In, In, Out)> slab_residual;
  std::function<EvaluationResult(Times, In, In)> slab_jvp_setup;
  std::function<EvaluationResult(Times, In, In, In, In, Out)> slab_jvp;
};

// How often each of them was called.
struct ImplicitCounts {
  std::size_t residual = 0;
  std::size_t jvp_setup = 0;
  std::size_t jvp = 0;
};

// The largest number of times at which a method solves together.
inline constexpr int max_slab_nodes = 5;

// An implicit method that solves for the states U_k at one or several times in a step together,
// with their time derivatives (sum_j derivative[k, j] U_j - initial[k] start) / dt. The last time
// is the end of the step, so that its state is the new one.
struct ImplicitScheme {
  std::vector<double> nodes;      // the times, as parts of the step
  std::vector<double> derivative; // row by row
  std::vector<double> initial;
};

// The method of ansatz::sbp::TimeSlab. With one node it is the backward Euler method.
[[nodiscard]] inline ImplicitScheme radau_scheme(int node_count) {
  ImplicitScheme scheme;
  const auto fill = [&]<std::size_t N>(const sbp::TimeSlab<N>& slab) {
    for (std::size_t k = 0; k < N; ++k) {
      scheme.nodes.push_back(slab.nodes()[k]);
      scheme.initial.push_back(slab.initial()[k]);
      for (std::size_t j = 0; j < N; ++j) scheme.derivative.push_back(slab.derivative()[k, j]);
    }
  };
  const auto count = static_cast<std::size_t>(node_count);
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    ((count == I + 1 ? fill(sbp::TimeSlab<I + 1>()) : void()), ...);
  }(std::make_index_sequence<max_slab_nodes>());
  return scheme;
}

// The equations F(t_k, U_k, U_dot_k) = 0 of a step at the nodes of a scheme, which depend on each
// other through the time derivatives U_dot_k. All vectors come as one for each node.
//
// The Jacobian is that at the state of each node, and not one for all. Newton's method then needs
// few iterations also if the state changes much in a step.
template <core::DistributedVector V> struct NodeEquations {
  using Number = typename V::value_type;
  using In = std::span<const V>;
  using Out = std::span<V>;

  EvaluationResult residual(In u, Out out) {
    differentiate(u, &start, work);
    if (functions.slab_residual) {
      ++counts.residual;
      return functions.slab_residual(times(), u, work, out);
    }
    return for_each_node([&](std::size_t k) {
      ++counts.residual;
      return functions.residual(time_of(k), u[k], work[k], out[k]);
    });
  }
  EvaluationResult jvp_setup(In u) {
    differentiate(u, &start, u_dot);
    if (functions.jvp_setup && has_slab_products()) {
      ++counts.jvp_setup;
      return functions.slab_jvp_setup(times(), u, u_dot);
    }
    if (must_repeat_setup()) return core::ok();
    return for_each_node([&](std::size_t k) { return set_up_node(u, k); });
  }
  EvaluationResult jvp(In u, In v, Out out) {
    differentiate(v, nullptr, work);
    if (has_slab_products()) {
      ++counts.jvp;
      return functions.slab_jvp(times(), u, u_dot, v, work, out);
    }
    return for_each_node([&](std::size_t k) {
      return (must_repeat_setup() ? set_up_node(u, k) : EvaluationResult(core::ok())).and_also([&] {
        ++counts.jvp;
        return functions.jvp(time_of(k), u[k], u_dot[k], v[k], work[k], out[k]);
      });
    });
  }
  EvaluationResult precondition(In r, Out z) {
    return for_each_node([&](std::size_t k) { return functions.precondition(r[k], z[k]); });
  }

  // Whether the products are those for all nodes. They cannot use the data of a setup for one node,
  // nor the other way round.
  [[nodiscard]] bool has_slab_products() const {
    return functions.slab_jvp && (functions.slab_jvp_setup || !functions.jvp_setup);
  }
  // Whether each product needs a setup of its own: the functions for a single node keep the data
  // of one state only, and that of the next node would replace them.
  [[nodiscard]] bool must_repeat_setup() const {
    return functions.jvp_setup && scheme.nodes.size() > 1;
  }
  EvaluationResult set_up_node(In u, std::size_t k) {
    if (!functions.jvp_setup) return core::ok();
    ++counts.jvp_setup;
    return functions.jvp_setup(time_of(k), u[k], u_dot[k]);
  }
  // Exactly the end of the step for the last node.
  [[nodiscard]] double time_of(std::size_t k) const { return end - (1 - scheme.nodes[k]) * dt; }
  [[nodiscard]] std::span<const double> times() {
    for (std::size_t k = 0; k < scheme.nodes.size(); ++k) node_times[k] = time_of(k);
    return std::span<const double>(node_times).first(scheme.nodes.size());
  }

  // Calls a function for all nodes, also after a failure, as other ranks wait for this one.
  EvaluationResult for_each_node(const auto& f) const {
    EvaluationResult result = core::ok();
    for (std::size_t k = 0; k < scheme.nodes.size(); ++k) {
      result = std::move(result).and_also([&] { return f(k); });
    }
    return result;
  }
  // The time derivatives of the states at the nodes, or without a start, their change with u.
  void differentiate(In u, const V* from, Out derivative) const {
    const std::size_t n = scheme.nodes.size();
    const std::size_t terms = from == nullptr ? n : n + 1;
    std::array<Number, max_slab_nodes + 1> coefficients{};
    std::array<const V*, max_slab_nodes + 1> vectors{};
    for (std::size_t j = 0; j < n; ++j) vectors[j] = &u[j];
    vectors[n] = from;
    for (std::size_t k = 0; k < n; ++k) {
      for (std::size_t j = 0; j < n; ++j) {
        coefficients[j] = static_cast<Number>(scheme.derivative[k * n + j] / dt);
      }
      coefficients[n] = static_cast<Number>(-scheme.initial[k] / dt);
      derivative[k].set_linear_combination(std::span<const Number>(coefficients).first(terms),
                                           std::span<const V* const>(vectors).first(terms));
    }
  }

  ImplicitFunctions<V>& functions;
  const ImplicitScheme& scheme;
  double end; // the time at the end of the step
  double dt;
  const V& start; // the state at the start of the step
  Out u_dot;      // belongs to the state of the last jvp_setup, whatever else is called after it
  Out work;
  ImplicitCounts counts{};
  std::array<double, max_slab_nodes> node_times{}; // from times()
};

// The vectors of all nodes in an unknown U of a solver: a single vector, or one with blocks.
template <class V, class U> auto nodes_of(U& unknown) {
  if constexpr (std::same_as<std::remove_const_t<U>, V>) {
    return std::span<U>(&unknown, 1);
  } else {
    return unknown.blocks();
  }
}

// The equations of a step as one ansatz::nonlin::NonlinearEquation for an unknown of type U.
template <core::DistributedVector V, core::DistributedVector U> struct StepEquation {
  EvaluationResult residual(const U& u, U& out) {
    return equations.residual(nodes_of<V>(u), nodes_of<V>(out));
  }
  EvaluationResult jvp_setup(const U& u) { return equations.jvp_setup(nodes_of<V>(u)); }
  EvaluationResult jvp(const U& u, const U& v, U& out) {
    return equations.jvp(nodes_of<V>(u), nodes_of<V>(v), nodes_of<V>(out));
  }

  NodeEquations<V>& equations;
};

// The same with a preconditioner, as an ansatz::nonlin::PreconditionedEquation. The stepper updates
// it before the solve, and not the solver. So it is no ansatz::nonlin::PreconditionerSetup, and the
// schedule of a solver does not apply to it.
template <core::DistributedVector V, core::DistributedVector U>
struct PreconditionedStepEquation : StepEquation<V, U> {
  EvaluationResult precondition(const U& r, U& z) {
    return this->equations.precondition(nodes_of<V>(r), nodes_of<V>(z));
  }
};

// Whether a solver solves the equations of a step for an unknown of type U.
template <class S, class V, class U>
concept StepSolver = NonlinearSolver<S, StepEquation<V, U>, U> &&
                     NonlinearSolver<S, PreconditionedStepEquation<V, U>, U>;

} // namespace ansatz::ode::detail

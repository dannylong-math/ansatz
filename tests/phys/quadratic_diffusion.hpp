// The equation u' = t (u^2 + u)'' with linear functions on a periodic line with cells of length 1
// and a diagonal mass matrix, with derivatives written by hand. The product with the Jacobian takes
// 2 t u from a field that its setup computes. The formulas for whole vectors are below, for
// comparison.
#pragma once

#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/phys/steps.hpp>

#include <algorithm>
#include <cstddef>
#include <tuple>
#include <vector>

namespace quadratic_diffusion {
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace phys = ansatz::phys;
using core::EvaluationError;
using Vector = linalg::Vector<double>;

// Half of a cell belongs to each of its nodes. Fails if a value of the state is negative.
struct ResidualKernel {
  double time;
  EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& out) const {
    const auto& [u, u_dot] = in;
    const auto flux = time * (u[1] * u[1] + u[1] - u[0] * u[0] - u[0]);
    out[0] = 0.5 * u_dot[0] - flux;
    out[1] = 0.5 * u_dot[1] + flux;
    return core::any_of(u[0] < 0.0) ? EvaluationError::invalid_state : EvaluationError::none;
  }
};

// Name of the field with 2 t u, which the products with the Jacobian take from their setup.
struct Factor {};

struct ProductKernel {
  double time;
  EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& out) const {
    const auto& [v, v_dot, factor] = in;
    const auto flux = (factor[1] + time) * v[1] - (factor[0] + time) * v[0];
    out[0] = 0.5 * v_dot[0] - flux;
    out[1] = 0.5 * v_dot[1] + flux;
    return EvaluationError::none;
  }
};

struct Method {
  using value_type = double;
  static constexpr int component_count = 1;
  static constexpr int lanes = 2;

  [[nodiscard]] static auto auxiliary_fields() {
    return std::tuple(phys::auxiliary_field(Factor()));
  }
  [[nodiscard]] static auto implicit_residual_steps(double t) {
    return std::tuple(phys::cell_pass<core::Combine::add>(
        ResidualKernel{t}, phys::reads(phys::field::state, phys::field::time_derivative),
        phys::field::output));
  }
  // Fails if a value of the state is negative.
  [[nodiscard]] static auto jvp_setup_steps(double t) {
    return std::tuple(phys::field_operation(
        [t](const auto& u, auto& factor) -> core::Result<void, EvaluationError> {
          factor = 2.0 * t * u;
          if (std::ranges::all_of(u.owned_values(), [](double x) { return x >= 0; })) {
            return core::ok();
          }
          return core::recoverable(EvaluationError::invalid_state, "a negative value");
        },
        phys::reads(phys::field::state), Factor()));
  }
  [[nodiscard]] static auto jvp_steps(double t) {
    return std::tuple(phys::cell_pass<core::Combine::add>(
        ProductKernel{t},
        phys::reads(phys::field::state_change, phys::field::time_derivative_change, Factor()),
        phys::field::output));
  }
};

// The sum of 2 x[i] - x[i - 1] - x[i + 1], where x is a function of the number of a node.
inline double second_difference(std::size_t i, std::size_t size, const auto& x) {
  return 2 * x(i) - x((i + size - 1) % size) - x((i + 1) % size);
}

inline std::vector<double> residual(double t, const std::vector<double>& u,
                                    const std::vector<double>& u_dot) {
  std::vector<double> out(u.size());
  for (std::size_t i = 0; i < u.size(); ++i) {
    out[i] = u_dot[i] + second_difference(i, u.size(), [&](std::size_t j) {
               return t * (u[j] * u[j] + u[j]);
             });
  }
  return out;
}

// The derivative of `residual` along the direction (v, v_dot).
inline std::vector<double> product(double t, const std::vector<double>& u,
                                   const std::vector<double>& v,
                                   const std::vector<double>& v_dot) {
  std::vector<double> out(u.size());
  for (std::size_t i = 0; i < u.size(); ++i) {
    out[i] = v_dot[i] + second_difference(i, u.size(), [&](std::size_t j) {
               return t * (2 * u[j] + 1) * v[j];
             });
  }
  return out;
}

// States and time derivatives at the nodes of a slab.
inline const std::vector<std::vector<double>> states{
    {1, 2, 4, 8, 16}, {3, 1, 0, 2, 5}, {2, 2, 1, 7, 0}};
inline const std::vector<std::vector<double>> rates{
    {5, 4, 3, 2, 1}, {0, -1, 2, 0, 3}, {-6, 1, 1, 0, 2}};
inline const std::vector times{0.5, 1.0, 2.0};

// Vectors for each node with these values, and the residual of the method.
struct Problem {
  using LinearSpace = mesh::FunctionSpace<1, mesh::ContinuousNodes<1>>;
  using Residual = phys::CellResidual<Method, LinearSpace>;
  static constexpr std::size_t size = 5;

  // `slab_nodes` is the number of nodes for which the residual keeps what a setup computes.
  explicit Problem(int slab_nodes = 1) : residual(Method(), space, layout, slab_nodes) {
    registry.connect(residual);
    registry.allocate();
    for (std::size_t node = 0; node < times.size(); ++node) {
      std::ranges::copy(states[node], u[node].values().begin());
      std::ranges::copy(rates[node], u_dot[node].values().begin());
      std::ranges::fill(out[node].values(), 100.0);
    }
  }
  std::vector<Vector> create_vectors() {
    std::vector<Vector> vectors;
    vectors.reserve(times.size());
    for (std::size_t node = 0; node < times.size(); ++node) {
      vectors.push_back(layout.create_vector<double>(core::Lifetime::persistent));
    }
    return vectors;
  }
  static std::vector<double> values(const Vector& v) {
    return {v.owned_values().begin(), v.owned_values().end()};
  }

  core::Context<> context;
  LinearSpace space{{context.communication(), {.cells = {size}, .upper = {size}}}};
  core::MemoryRegistry<> registry{context};
  linalg::Layout<> layout{registry.create_layout(space.shape())};
  std::vector<Vector> u = create_vectors();
  std::vector<Vector> u_dot = create_vectors();
  std::vector<Vector> out = create_vectors();
  Residual residual;
};
}  // namespace quadratic_diffusion

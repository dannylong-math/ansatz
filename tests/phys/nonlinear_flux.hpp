// A conservation law with a nonlinear flux, for tests of Jacobians.
#pragma once

#include <ansatz/core/combine.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/phys/advection_diffusion.hpp>
#include <ansatz/phys/flux_kernels.hpp>
#include <ansatz/phys/steps.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>

#include <array>
#include <cstddef>
#include <tuple>

namespace nonlinear_flux {
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace phys = ansatz::phys;
namespace tensor = ansatz::tensor;

// The flux a u^2 / 2 - (1 + u^2) grad u, for a residual that is a cubic function of the state.
template <core::Number Real, int Dimension>
struct NonlinearFlux {
  using Input = phys::AdvectionDiffusionFlux<Real, Dimension>::Input;
  using Output = phys::AdvectionDiffusionFlux<Real, Dimension>::Output;
  linalg::SmallVector<Real, std::size_t{Dimension}> velocity;

  Output operator()(const Input& in) const {
    const auto u = in.value();
    Output out;
    out.set_flux(Real(0.5) * u[0] * outer(u, velocity) - (Real(1) + u[0] * u[0]) * in.gradient());
    return out;
  }
};

template <class Basis, int Dimension, class T>
class Nonlinear {
  using Real = core::Simd<T, 4>;
  using Evaluator = tensor::CellEvaluator<Basis, Dimension, 1, Real>;
  using Flux = NonlinearFlux<Real, Dimension>;

public:
  using value_type = T;
  static constexpr int component_count = 1;
  static constexpr int lanes = 4;

  explicit Nonlinear(const std::array<double, std::size_t{Dimension}>& cell_size)
      : evaluator_(cell_size) {
    for (std::size_t d = 0; d < cell_size.size(); ++d) { flux_.velocity[d] = T(1) - T(d); }
  }
  [[nodiscard]] static auto auxiliary_fields() { return std::tuple(); }
  [[nodiscard]] auto implicit_residual_steps() const {
    return std::tuple(phys::cell_pass<core::Combine::add>(
        phys::ImplicitFluxKernel<Evaluator, Flux>{evaluator_, flux_},
        phys::reads(phys::field::state, phys::field::time_derivative), phys::field::output));
  }
  [[nodiscard]] auto jvp_steps() const {
    return std::tuple(phys::flux_jvp_pass(evaluator_, flux_));
  }

private:
  Evaluator evaluator_;
  Flux flux_;
};
}  // namespace nonlinear_flux

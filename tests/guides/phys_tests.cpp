// The code shown in website/src/content/docs/guides/phys.mdx, between the markers //! [tag]. The rest
// of the code there comes from examples/flow.cpp.

#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/ode/time_stepper.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <numbers>

namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace ode = ansatz::ode;
namespace phys = ansatz::phys;
namespace sbp = ansatz::sbp;

//! [flux]
#include <ansatz/phys/flux_kernels.hpp>
#include <ansatz/phys/lumped_mass.hpp>
#include <ansatz/phys/steps.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>

#include <tuple>

namespace tensor = ansatz::tensor;
using Real = core::Simd<double, 4>; // the same point in 4 cells at once

// Burgers' equation in 1D: the time derivative of u is minus the slope of this flux.
struct BurgersFlux {
  // It needs the value and the gradient of u at a point, and gives a flux for test gradients.
  using Fields = tensor::PointFields<Real, 1, 1, 1, tensor::eval::value + tensor::eval::gradient,
                                     tensor::eval::gradient>;
  using Input = Fields::Input;
  using Output = Fields::Output;
  double viscosity;

  Output operator()(const Input& in) const {
    const linalg::SmallVector<Real, 1> half_u{0.5 * in.value()[0]};
    Output out;
    out.set_flux(outer(in.value(), half_u) - Real(viscosity) * in.gradient());
    return out;
  }
};
//! [flux]

//! [physics]
template <class Basis> struct Burgers {
  using value_type = double;
  static constexpr int component_count = 1;
  static constexpr int lanes = 4;
  using Evaluator = tensor::CellEvaluator<Basis, 1, 1, Real>;

  Evaluator evaluator; // created from the size of a cell
  BurgersFlux flux;

  // The mass matrix, which is computed once.
  static auto auxiliary_fields() {
    return std::tuple(phys::auxiliary_field(phys::LumpedMass()));
  }
  auto setup_steps() const { return std::tuple(phys::compute_lumped_mass(evaluator)); }

  // Add the integrals over all cells, then divide by the mass matrix.
  auto explicit_residual_steps() const {
    const phys::FluxKernel<Evaluator, BurgersFlux> kernel{evaluator, flux};
    return std::tuple(phys::cell_pass<core::Combine::add>(kernel, phys::reads(phys::field::state),
                                                          phys::field::output),
                      phys::divide_by_lumped_mass());
  }
};
//! [physics]

namespace {
using namespace boost::ut;

const suite<"guide of phys"> phys_guide_suite = [] {
  tag("fn:ansatz::phys::CellResidual") / tag("fn:ansatz::phys::FluxKernel") /
      "own equations"_test = [] {
        constexpr double viscosity = 0.05;
        constexpr double end_time = 0.2;
        // A known solution, by the transformation of Cole and Hopf.
        const auto exact = [](double x, double t) {
          constexpr double k = 2 * std::numbers::pi;
          const double decay = std::exp(-viscosity * k * k * t);
          return 2 * viscosity * k * decay * std::sin(k * x) / (2 + decay * std::cos(k * x));
        };

        const core::Context<> context;
        const mesh::CartesianMesh<1> cells(context.communication(), {.cells = {16}});
        const mesh::FunctionSpace<1, mesh::ContinuousNodes<3>> space(cells);
        core::MemoryRegistry registry(context);
        const linalg::Layout layout(registry.create_layout(space.shape()));
        auto u = layout.create_vector<double>(core::Lifetime::persistent);
        //! [use]
        using Basis = sbp::PolynomialOperator<sbp::Lobatto, 4>;
        const Burgers<Basis> physics{.evaluator = Burgers<Basis>::Evaluator(cells.cell_size()),
                                     .flux = {.viscosity = viscosity}};
        phys::CellResidual residual(physics, space, layout); // as before
        //! [use]
        ode::TimeStepper stepper({.end_time = end_time, .time_step = 5e-4}, layout);
        stepper.add_explicit_residual<ode::Overwrite>(std::ref(residual));
        registry.connect(residual);
        registry.connect(stepper);
        registry.allocate();

        const auto coordinates = space.node_coordinates(cells, Basis::nodes());
        const core::LocalIndex nodes = space.shape().owned;
        const auto largest_error = [&](double t) {
          double largest = 0;
          for (core::LocalIndex node = 0; node < nodes; ++node) {
            const double value = u.values()[static_cast<std::size_t>(node)];
            largest = std::max(largest, std::abs(value - exact(coordinates(node)[0], t)));
          }
          return largest;
        };
        for (core::LocalIndex node = 0; node < nodes; ++node) {
          u.values()[static_cast<std::size_t>(node)] = exact(coordinates(node)[0], 0);
        }
        expect(that % largest_error(end_time) > 0.05) << "the solution changes";
        expect(static_cast<bool>(stepper.solve(u)));
        expect(that % largest_error(end_time) < 1e-5);
      };
};
}  // namespace

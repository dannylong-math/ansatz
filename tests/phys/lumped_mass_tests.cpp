#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/phys/lumped_mass.hpp>
#include <ansatz/phys/steps.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>

#include <cstddef>
#include <span>
#include <tuple>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace phys = ansatz::phys;
namespace sbp = ansatz::sbp;
namespace tensor = ansatz::tensor;

// Divides 1 by the mass, for three components.
struct InverseMass {
  using value_type = double;
  static constexpr int component_count = 3;
  static constexpr int lanes = 4;
  using Evaluator = tensor::CellEvaluator<sbp::PolynomialOperator<sbp::Lobatto, 3>, 1,
                                          component_count, core::Simd<double, lanes>>;

  Evaluator evaluator;

  [[nodiscard]] static auto auxiliary_fields() {
    return std::tuple(phys::auxiliary_field(phys::LumpedMass()));
  }
  [[nodiscard]] auto setup_steps() const {
    return std::tuple(phys::compute_lumped_mass(evaluator));
  }
  [[nodiscard]] static auto explicit_residual_steps() {
    return std::tuple(
        phys::field_operation(
            [](linalg::Vector<double>& out) -> core::Result<void, core::EvaluationError> {
              for (double& value : out.owned_values()) { value = 1; }
              return core::ok();
            },
            phys::reads(), phys::field::output),
        phys::divide_by_lumped_mass());
  }
};

const suite<"lumped mass"> lumped_mass_suite = [] {
  tag("fn:ansatz::phys::compute_lumped_mass") / tag("fn:ansatz::phys::divide_by_lumped_mass") /
      "is the same for each component"_test = [] {
        const core::Context context;
        const mesh::CartesianMesh<1> cells(context.communication(), {.cells = {5}, .upper = {15}});
        const mesh::FunctionSpace<1, mesh::ContinuousNodes<2>, 3> space(cells);
        core::MemoryRegistry registry(context);
        const linalg::Layout layout(registry.create_layout(space.shape()));
        const linalg::Vector u = layout.create_vector<double>(core::Lifetime::persistent);
        linalg::Vector out = layout.create_vector<double>(core::Lifetime::scratch);
        phys::CellResidual residual(InverseMass{InverseMass::Evaluator(cells.cell_size())}, space,
                                    layout);
        registry.connect(residual);
        registry.allocate();
        expect(static_cast<bool>(residual(0.0, u, out)));

        // The weights of Simpson's rule in a cell of length 3 are 1/2, 2 and 1/2. Two cells share
        // each node at an end, and nodes at an end and in the middle take turns.
        const std::span<const double> got = out.values();
        expect(that % got.size() == std::size_t{30}) << fatal;
        constexpr double tolerance = 1e-14;
        for (std::size_t node = 0; node < 10; ++node) {
          const double want = node % 2 == 0 ? 1.0 : 0.5;
          for (std::size_t c = 0; c < 3; ++c) {
            expect(approx(got[3 * node + c], want, tolerance)) << "node" << node << "component" << c;
          }
        }
      };
};
}  // namespace

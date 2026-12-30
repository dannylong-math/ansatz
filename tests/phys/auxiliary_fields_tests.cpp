// A method with a viscosity that is continuous between cells. The first pass computes one number
// for each cell, and each vertex gets the largest of its cells. The second pass uses the linear
// function through these values. In the test, some of them are negative, which makes no sense for a
// viscosity but shows that the maximum does not start at 0.
#include <boost/ut.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/phys/steps.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace phys = ansatz::phys;
namespace sbp = ansatz::sbp;
namespace tensor = ansatz::tensor;
namespace eval = ansatz::tensor::eval;
using core::EvaluationError;

// The largest value in the cell, for each of its vertices.
struct LargestValue {
  EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& out) const {
    const auto& [u] = in;
    auto largest = u[0];
    for (const auto& value : u) { largest = core::max(largest, value); }
    out.fill(largest);
    return EvaluationError::none;
  }
};

// The integral of viscosity * slope of u * slope of each test function.
template <class Real>
struct Diffusion {
  template <std::size_t Nodes>
  using Basis = tensor::LagrangeBasis<sbp::Lobatto, Nodes, sbp::Gauss, 3>;
  using Solution = tensor::CellEvaluator<Basis<3>, 1, 1, Real>;
  using Viscosity = tensor::CellEvaluator<Basis<2>, 1, 1, Real>;
  struct Scratch {
    Solution::template Fields<eval::gradient> solution;
    Viscosity::template Fields<eval::value> viscosity;
  };
  Solution solution;
  Viscosity viscosity;

  EvaluationError operator()(const auto& /*batch*/, const auto& in, Scratch& fields,
                             auto& out) const {
    const auto& [u, eps] = in;
    solution.evaluate(u, fields.solution);
    viscosity.evaluate(eps, fields.viscosity);
    solution.for_each_point([&](std::size_t q) {
      fields.solution.set_flux(q, fields.viscosity.value(q)[0] * fields.solution.gradient(q));
    });
    solution.integrate(eval::gradient, fields.solution, out);
    return EvaluationError::none;
  }
};

struct Viscosity {};

using LinearSpace = mesh::FunctionSpace<1, mesh::ContinuousNodes<1>>;
using QuadraticSpace = mesh::FunctionSpace<1, mesh::ContinuousNodes<2>>;

class ContinuousViscosity {
public:
  using value_type = double;
  static constexpr int component_count = 1;
  static constexpr int lanes = 4;

  ContinuousViscosity(std::array<double, 1> cell_size, LinearSpace vertices)
      : cell_size_(cell_size), vertices_(std::move(vertices)) {}

  [[nodiscard]] auto auxiliary_fields() const {
    return std::tuple(phys::auxiliary_field(Viscosity(), vertices_));
  }
  [[nodiscard]] auto explicit_residual_steps() const {
    using Kernel = Diffusion<core::Simd<double, lanes>>;
    using phys::field::output;
    using phys::field::state;
    return std::tuple(
        phys::cell_pass<core::Combine::max>(LargestValue(), phys::reads(state), Viscosity()),
        phys::cell_pass<core::Combine::add>(
            Kernel{.solution = Kernel::Solution(cell_size_),
                   .viscosity = Kernel::Viscosity(cell_size_)},
            phys::reads(state, Viscosity()), output));
  }

private:
  std::array<double, 1> cell_size_;
  LinearSpace vertices_;
};

// The same with plain loops, for cells of length h. Node 2k is the lower end of cell k, and node
// 2k + 1 its middle. The rule of Simpson is exact, as the integrand is a cubic function.
std::vector<double> expected(const std::vector<double>& u, double h) {
  constexpr std::array weights{1. / 6, 4. / 6, 1. / 6};
  // The slopes of the three test functions of a cell of length 1, at each point.
  constexpr std::array<std::array<double, 3>, 3> slopes{{{-3, 4, -1}, {-1, 0, 1}, {1, -4, 3}}};
  const std::size_t cells = u.size() / 2;
  const auto node = [&](std::size_t cell, std::size_t i) { return (2 * cell + i) % u.size(); };
  const auto largest = [&](std::size_t cell) {
    return std::max({u[node(cell, 0)], u[node(cell, 1)], u[node(cell, 2)]});
  };
  std::vector<double> out(u.size());
  for (std::size_t cell = 0; cell < cells; ++cell) {
    const double lower = std::max(largest((cell + cells - 1) % cells), largest(cell));
    const double upper = std::max(largest(cell), largest((cell + 1) % cells));
    const std::array viscosity{lower, (lower + upper) / 2, upper};
    for (std::size_t q = 0; q < 3; ++q) {
      double slope = 0;
      for (std::size_t j = 0; j < 3; ++j) { slope += slopes[q][j] * u[node(cell, j)] / h; }
      for (std::size_t i = 0; i < 3; ++i) {
        out[node(cell, i)] += weights[q] * viscosity[q] * slope * slopes[q][i];
      }
    }
  }
  return out;
}

const suite<"auxiliary fields"> auxiliary_fields_suite = [] {
  tag("fn:ansatz::phys::CellResidual") / tag("fn:ansatz::phys::auxiliary_field") /
      "a second pass reads what the first one combined with max"_test = [] {
        const core::Context context;
        const mesh::CartesianMesh<1> cells(context.communication(), {.cells = {6}, .upper = {3}});
        const QuadraticSpace space(cells);
        core::MemoryRegistry registry(context);
        const linalg::Layout layout(registry.create_layout(space.shape()));
        linalg::Vector u = layout.create_vector<double>(core::Lifetime::persistent);
        linalg::Vector out = layout.create_vector<double>(core::Lifetime::scratch);
        phys::CellResidual residual(ContinuousViscosity(cells.cell_size(), LinearSpace(cells)),
                                    space, layout);
        registry.connect(residual);
        registry.allocate();

        // The second state is smaller, so a viscosity left over from the first one would be noticed.
        for (const double size : {1.0, 0.01}) {
          std::vector<double> values{3, -1, 4, 1, -5, 9, -2, -6, -5, -3, -4, 8};
          for (double& value : values) { value *= size; }
          std::ranges::copy(values, u.values().begin());
          expect(static_cast<bool>(residual(0.0, u, out)));
          const std::vector<double> want = expected(values, 0.5);
          for (std::size_t i = 0; i < want.size(); ++i) {
            const double tolerance = 1e-12 * size * size;
            expect(approx(out.values()[i], want[i], tolerance)) << "size" << size << "node" << i;
          }
        }
      };
};
}  // namespace

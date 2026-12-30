#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/phys/cell_residual.hpp>

#include "continuous_viscosity.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace phys = ansatz::phys;
using continuous_viscosity::expected;
using continuous_viscosity::LinearSpace;
using continuous_viscosity::Method;
using continuous_viscosity::QuadraticSpace;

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
        phys::CellResidual residual(Method(cells.cell_size(), LinearSpace(cells)),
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

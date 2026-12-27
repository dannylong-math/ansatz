// The code shown in website/src/content/docs/guides/mesh.mdx, between the markers //! [tag]. More of
// it is in mesh_pass.hpp, and that for several ranks in mesh_mpi_tests.cpp.

#include <boost/ut.hpp>
#include <ansatz/linalg/vector.hpp>

#include "mesh_pass.hpp"

#include <cstddef>
#include <vector>

//! [nodes]
// Cubic functions that may jump between cells: no node is shared.
struct DiscontinuousCubic {
  static constexpr int end_nodes = 0;
  static constexpr int inner_nodes = 4;
};
using Jumping = mesh::FunctionSpace<2, DiscontinuousCubic>;
//! [nodes]

namespace {
using namespace boost::ut;
namespace linalg = ansatz::linalg;

const suite<"mesh guide"> mesh_guide_suite = [] {
  tag("fn:ansatz::mesh::CartesianMesh") / "each cell knows its place and its neighbors"_test = [] {
    //! [mesh]
    const core::Context context; // this program runs on one rank
    const Mesh cells(context.communication(), {.cells = {8, 4}, .upper = {2, 1}});

    const auto [dx, dy] = cells.cell_size();
    const auto [x, y] = cells.lower_corner(9);           // the second cell of the second row
    const core::LocalIndex left = cells.neighbor(8, {-1, 0}); // beyond the periodic border
    //! [mesh]
    expect(that % dx == 0.25);
    expect(that % dy == 0.25);
    expect(that % x == 0.25);
    expect(that % y == 0.25);
    expect(that % left == 15);
  };

  tag("fn:ansatz::mesh::FunctionSpace") / "a pass runs over all cells of a space"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const Mesh cells(context.communication(), {.cells = {8, 4}});
    const Space space(cells);
    const linalg::Layout layout(registry.create_layout(space.shape()), space.ghost_neighbors());
    auto u = layout.create_vector<double>(core::Lifetime::persistent);
    auto differences = layout.create_vector<double>(core::Lifetime::scratch);
    registry.allocate();
    expect(that % u.owned_values().size() == std::size_t{16 * 8}) << "each shared node once";

    // Both ends of the box are the same nodes, and have the coordinates of the lower end.
    set_values(cells, space, u, [](double x, double /*y*/) { return x == 0 ? 9.0 : 0.0; });
    expect(static_cast<bool>(add_differences(space, u, differences)));
    // Nodes at x = 0 have the value 9. Three of the nine nodes of a cell next to them have it, so
    // the mean is 3, and four cells meet at the corner of a cell.
    expect(approx(differences.values()[0], 24.0, 1e-13));
  };

  tag("fn:ansatz::mesh::LineNodes") / "own nodes make a space"_test = [] {
    const Mesh cells(core::comm::Single(), {.cells = {8, 4}});
    expect(that % Jumping(cells).shape().owned == 8 * 4 * 16);
  };
};
}  // namespace

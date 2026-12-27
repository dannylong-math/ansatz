// The code with several ranks shown in website/src/content/docs/guides/mesh.mdx, between the
// markers //! [tag].

#include <boost/ut.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/linalg/vector.hpp>

#include "mesh_pass.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <span>

namespace {
using namespace boost::ut;
namespace linalg = ansatz::linalg;

// A function without jumps at the borders of the box.
double wave(double x, double y) {
  return std::sin(2 * std::numbers::pi * x) + std::cos(2 * std::numbers::pi * y);
}

// Compares a field with add_differences(wave) on a rank alone.
template <class V>
void expect_like_alone(const V& u, const V& differences,
                       const mesh::PerDirection<core::GlobalIndex, 2>& box) {
  const core::Context alone;
  const Mesh cells(alone.communication(), {.cells = box});
  const Space space(cells);
  core::MemoryRegistry registry(alone);
  const linalg::Layout layout(registry.create_layout(space.shape()));
  auto v = layout.create_vector<double>(core::Lifetime::persistent);
  auto want = layout.create_vector<double>(core::Lifetime::scratch);
  registry.allocate();
  set_values(cells, space, v, wave);
  expect(static_cast<bool>(add_differences(space, v, want)));
  constexpr double tolerance = 1e-12;
  expect(want.norm() > 1.0);
  expect(approx(differences.norm(), want.norm(), tolerance));
  expect(approx(differences.dot(u), want.dot(v), tolerance));
}

const suite<"mesh guide with several ranks"> mesh_mpi_guide_suite = [] {
  tag("fn:ansatz::mesh::FunctionSpace::ghost_neighbors") /
      "a pass reads and writes across the borders between ranks"_test = [] {
        //! [ranks]
        const core::Context context{core::backend::Serial(), core::comm::Mpi()};
        Mesh cells(context.communication(), {.cells = {8, 6}});
        Space space(cells);

        core::MemoryRegistry registry(context);
        const linalg::Layout layout(
            registry.create_layout(space.shape(), {.sharing = core::Sharing::in_place}),
            space.ghost_neighbors());
        //! [ranks]
        auto u = layout.create_vector<double>(core::Lifetime::persistent);
        auto differences = layout.create_vector<double>(core::Lifetime::scratch);
        registry.allocate();
        set_values(cells, space, u, wave);
        expect(static_cast<bool>(add_differences(space, u, differences)));
        expect_like_alone(u, differences, {8, 6});

        //! [change]
        cells = Mesh(context.communication(), {.cells = {16, 12}});
        space = Space(cells);
        const auto transfer = []<class T>(std::span<const T> /*old*/, std::span<T> /*now*/) {};
        registry.resize(layout, space.shape(), transfer);  // all vectors over the layout
        layout.replace_neighbors(space.ghost_neighbors());

        set_values(cells, space, u, wave);
        //! [change]
        std::ranges::fill(differences.owned_values(), 0.0);  // undefined after the change
        expect(static_cast<bool>(add_differences(space, u, differences)));
        expect_like_alone(u, differences, {16, 12});
      };
};
}  // namespace

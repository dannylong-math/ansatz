// Every mesh satisfies the concept of the namespace that uses it.
#include <boost/ut.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/phys/concepts.hpp>

#include "../topology_checks.hpp"
#include "cartesian_checks.hpp"

#include <utility>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace mesh = ansatz::mesh;
namespace phys = ansatz::phys;

static_assert(phys::Topology<mesh::CartesianMesh<1>>);
static_assert(phys::Topology<mesh::CartesianMesh<2>>);
static_assert(phys::Topology<mesh::CartesianMesh<3>>);

static_assert(mesh::CartesianMesh<2>::dimension == 2);
static_assert(mesh::CartesianMesh<2>::is_uniform);
static_assert(mesh::CartesianMesh<2>::is_axis_aligned);
static_assert(not mesh::CartesianMesh<2>::has_hanging_nodes);

template <auto Dimension>
struct Fixed {
  static constexpr auto dimension = Dimension;
};
struct Changeable {
  static inline int dimension = 3;
};

// Exactly what the concept lists, so that check_topology cannot use anything else.
template <class Dimension, class GhostCells>
struct Archetype : Dimension {
  static constexpr bool is_uniform = false;
  static constexpr bool is_axis_aligned = false;
  static constexpr bool has_hanging_nodes = true;
  [[nodiscard]] static core::IndexRange owned_cells() { return {0, 2}; }
  [[nodiscard]] static GhostCells ghost_cells() { return {2, 3}; }
};
using TopologyArchetype = Archetype<Fixed<3>, core::IndexRange>;
static_assert(phys::Topology<TopologyArchetype>);
static_assert(not phys::Topology<Archetype<Fixed<0>, core::IndexRange>>);
static_assert(not phys::Topology<Archetype<Fixed<2.5>, core::IndexRange>>);
static_assert(not phys::Topology<Archetype<Changeable, core::IndexRange>>);
static_assert(not phys::Topology<Archetype<Fixed<3>, std::pair<int, int>>>);

struct DecidedAtRunTime {
  static constexpr int dimension = 3;
  static constexpr bool is_uniform = true;
  static constexpr bool is_axis_aligned = true;
  bool has_hanging_nodes = false;
  [[nodiscard]] static core::IndexRange owned_cells() { return {0, 2}; }
  [[nodiscard]] static core::IndexRange ghost_cells() { return {2, 3}; }
};
static_assert(not phys::Topology<DecidedAtRunTime>);

const suite<"topology of meshes"> topology_suite = [] {
  tag("fn:ansatz::phys::Topology") / "cells are numbered without gaps"_test = [] {
    check_topology(TopologyArchetype());
    check_topology(mesh::CartesianMesh<1>(core::comm::Single(), {.cells = {1}}));
    for (const auto& part : meshes_of_all_ranks<3>({.cells = {4, 1, 2}}, 4)) { check_topology(part); }
    for (const auto& part : meshes_of_all_ranks<1>({.cells = {2}}, 4)) { check_topology(part); }
  };
};
}  // namespace

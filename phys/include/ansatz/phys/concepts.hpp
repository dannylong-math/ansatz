/// @file
/// What `ansatz::phys` needs from the other namespaces. A type that satisfies a concept here can
/// be used without a change to `ansatz::phys`.
#pragma once

#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/ghost_neighbor.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/phys/steps.hpp>

#include <concepts>
#include <type_traits>
#include <vector>

/// Governing equations, as kernels that run on the cells of a mesh.
namespace ansatz::phys {

/// The cells of a mesh on one rank, and what a kernel can rely on in all of them.
///
/// Constants, known at compile time so that a kernel can choose a faster way with
/// `if constexpr`:
///
/// - `dimension` is the number of directions, an integer of at least 1.
/// - `is_uniform` is true if all cells have the same size.
/// - `is_axis_aligned` is true if the edges of all cells are parallel to the axes.
/// - `has_hanging_nodes` is true if a cell can touch smaller ones, so that corners of the smaller
///   cells lie inside its faces or edges.
///
/// Functions:
///
/// - `owned_cells()` gives the cells that belong to this rank. They start at 0. Each cell belongs
///   to one rank.
/// - `ghost_cells()` gives the cells of other ranks that this one knows about. Their numbers
///   follow those of the owned cells.
///
/// @tparam M Type of the mesh.
template <class M>
concept Topology = requires(const M& mesh) {
  typename std::integral_constant<int, M::dimension>;
  requires(std::integral_constant<int, M::dimension>::value >= 1);
  typename std::bool_constant<M::is_uniform>;
  typename std::bool_constant<M::is_axis_aligned>;
  typename std::bool_constant<M::has_hanging_nodes>;
  { mesh.owned_cells() } -> std::same_as<core::IndexRange>;
  { mesh.ghost_cells() } -> std::same_as<core::IndexRange>;
};

/// The unknowns of a field on a mesh, and which of them belong to each cell.
///
/// - `shape()` tells how much of a field this rank holds.
/// - `ghost_neighbors()` tells what this rank exchanges with others, as a list of
///   `ansatz::core::GhostNeighbor`.
/// - `index_map()` tells where the values of a cell are in a field. It is valid as long as
///   the space.
/// - `batches<Lanes>()` gives the cells of this rank, that many at once. With 1, their number is
///   that of the cells.
///
/// Spaces on the same mesh number the cells in the same way. If their batches say which cells are
/// interior, as an `ansatz::core::InteriorFirstBatchList`, this holds for the fields of all spaces
/// on the mesh.
///
/// @tparam S Type of the space.
template <class S>
concept FunctionSpace = requires(const S& space) {
  { space.shape() } -> std::same_as<core::Shape>;
  { space.ghost_neighbors() } -> std::convertible_to<std::vector<core::GhostNeighbor>>;
  { space.index_map() } -> core::CellMap;
  { space.template batches<1>() } -> core::CellBatchList;
  { space.template batches<4>() } -> core::CellBatchList;
};

namespace detail {

// The lists of steps that a method can have. `get` calls the function for one, with the time if the
// function takes it.
struct SetupList {
  static auto get(auto& physics) -> decltype(physics.setup_steps()) {
    return physics.setup_steps();
  }
};
struct ExplicitList {
  static auto get(auto& physics) -> decltype(physics.explicit_residual_steps()) {
    return physics.explicit_residual_steps();
  }
  static auto get(auto& physics, double t) -> decltype(physics.explicit_residual_steps(t)) {
    return physics.explicit_residual_steps(t);
  }
};
struct ImplicitList {
  static auto get(auto& physics) -> decltype(physics.implicit_residual_steps()) {
    return physics.implicit_residual_steps();
  }
  static auto get(auto& physics, double t) -> decltype(physics.implicit_residual_steps(t)) {
    return physics.implicit_residual_steps(t);
  }
};
struct JvpSetupList {
  static auto get(auto& physics) -> decltype(physics.jvp_setup_steps()) {
    return physics.jvp_setup_steps();
  }
  static auto get(auto& physics, double t) -> decltype(physics.jvp_setup_steps(t)) {
    return physics.jvp_setup_steps(t);
  }
};
struct JvpList {
  static auto get(auto& physics) -> decltype(physics.jvp_steps()) {
    return physics.jvp_steps();
  }
  static auto get(auto& physics, double t) -> decltype(physics.jvp_steps(t)) {
    return physics.jvp_steps(t);
  }
};
struct MassInverseList {
  static auto get(auto& physics) -> decltype(physics.mass_inverse_steps()) {
    return physics.mass_inverse_steps();
  }
};

template <class P, class List>
concept HasStepsInTime = requires(const P& physics, double t) {
  { List::get(physics, t) } -> StepList;
};

template <class P, class List>
concept HasSteps = HasStepsInTime<P, List> || requires(const P& physics) {
  { List::get(physics) } -> StepList;
};

// Whether a list can be used, or is not there at all. A function for one that is not `const`, or
// returns something else, is a mistake, and not the same as none.
template <class P, class List>
concept HasStepsOrNone =
    HasSteps<P, List> || !(requires(P& physics) { List::get(physics); } ||
                           requires(P& physics, double t) { List::get(physics, t); });

} // namespace detail

/// Governing equations together with the numerical method that solves them, as
/// `ansatz::phys::CellResidual` needs them.
///
/// It knows what happens in a cell, but no vectors and not how cells are arranged.
///
/// - `value_type` is the type of the numbers in its fields.
/// - `component_count` is the number of components of the state.
/// - `lanes` is how many cells its kernels compute at once.
/// - `auxiliary_fields()` declares the fields that it needs for intermediate results. The
///   `std::tuple` can be empty.
/// - `explicit_residual_steps()` returns the steps that compute the time derivative of the state,
///   for explicit time stepping.
/// - `implicit_residual_steps()` returns those that compute \f$F(t, u, \dot u)\f$, for implicit
///   time stepping. A method has at least one of the two lists. With both, the same object serves
///   explicit and implicit runs.
/// - `jvp_steps()` returns the steps for a product of the Jacobian of the implicit residual with a
///   vector, which implicit time stepping needs.
/// - `jvp_setup_steps()` is optional. It returns steps that prepare for many products at the same
///   state. They write auxiliary fields, which only they and `jvp_steps()` can use, as each node of
///   a time slab has its own.
/// - `mass_inverse_steps()` is optional. It returns steps that multiply the field `field::state`
///   with a diagonal matrix that is close to the inverse of \f$\frac{\partial F}{\partial \dot
///   u}\f$, and has positive entries. It tells implicit time stepping how large a residual may be.
/// - `setup_steps()` is optional. It returns steps that run once before the first residual, and
///   again after a change of the size. They compute auxiliary fields that do not depend on the
///   state, such as a mass matrix, and can use no other fields.
///
/// Steps are created anew for each residual. If those of a residual depend on the time, such as a
/// source, their function takes it: `explicit_residual_steps(t)`, with a `double`.
///
/// These functions are `const`.
///
/// @tparam P Type of the physics.
template <class P>
concept CellPhysics = core::RealNumber<typename P::value_type> && requires(const P& physics) {
  typename std::bool_constant<(P::component_count >= 1 && P::lanes >= 1)>;
  { physics.auxiliary_fields() } -> AuxiliaryFieldList;
} && (detail::HasSteps<P, detail::ExplicitList> || detail::HasSteps<P, detail::ImplicitList>) &&
                      detail::HasStepsOrNone<P, detail::SetupList> &&
                      detail::HasStepsOrNone<P, detail::ExplicitList> &&
                      detail::HasStepsOrNone<P, detail::ImplicitList> &&
                      detail::HasStepsOrNone<P, detail::JvpSetupList> &&
                      detail::HasStepsOrNone<P, detail::JvpList> &&
                      detail::HasStepsOrNone<P, detail::MassInverseList>;

} // namespace ansatz::phys

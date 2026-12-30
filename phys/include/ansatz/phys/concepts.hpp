/// @file
/// What `ansatz::phys` needs from the other namespaces. A type that satisfies a concept here can
/// be used without a change to `ansatz::phys`.
#pragma once

#include <ansatz/core/index.hpp>

#include <concepts>
#include <type_traits>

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

} // namespace ansatz::phys

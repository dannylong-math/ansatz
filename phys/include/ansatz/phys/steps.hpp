/// @file
/// What a numerical method computes in one residual, as a list of steps that the compiler knows.
///
/// ```cpp
/// [[nodiscard]] auto explicit_residual_steps() const {
///   return std::tuple(phys::cell_pass<core::Combine::add>(
///       Flux(evaluator_), phys::reads(phys::field::state), phys::field::output));
/// }
/// ```
///
/// Steps name the fields that they use, and do not refer to vectors. `ansatz::phys::CellResidual`
/// runs them.
#pragma once

#include <ansatz/core/combine.hpp>

#include <concepts>
#include <tuple>
#include <type_traits>
#include <utility>

namespace ansatz::phys {

/// Names of the fields that every residual has. Each name is a type, with a constant for calls.
namespace field {

/// Type of `state`.
struct State {};
/// The state at which the residual is computed. It can only be read.
inline constexpr State state;

/// Type of `output`.
struct Output {};
/// The result, such as the time derivative of the state.
inline constexpr Output output;

} // namespace field

/// The names of the fields that a step reads, in the order in which its function gets them.
///
/// @tparam Names Types of the names.
template <class... Names> struct Reads {
  /// Whether a field is among them.
  ///
  /// @tparam Name Type of its name.
  template <class Name> static constexpr bool contains = (std::same_as<Name, Names> || ...);
};

/// Lists the fields that a step reads.
///
/// @param names The names, such as `field::state`. There may be none.
/// @return The list, for `cell_pass`.
template <class... Names>
[[nodiscard]] constexpr Reads<Names...> reads([[maybe_unused]] Names... names) noexcept {
  return {};
}

/// A step that runs a kernel for all cells. `cell_pass` creates it.
///
/// @tparam combine How results of several cells for the same value are combined.
/// @tparam Kernel Type of the kernel.
/// @tparam Inputs Names of the fields that it reads, as `Reads`.
/// @tparam Result Name of the field that it writes.
template <core::Combine combine, class Kernel, class Inputs, class Result> struct CellPass {
  static_assert(!Inputs::template contains<Result>, "a pass cannot read the field that it writes");

  using result = Result; ///< Name of the field that it writes.

  Kernel kernel; ///< Computes a batch of cells.
};

/// States that a kernel runs for all cells.
///
/// If a pass is the first step of a list that writes a field, its results replace what the field
/// held. Those of later passes are combined with it, so several passes can add to the output.
///
/// @tparam combine How results of neighboring cells for the same value are combined.
/// @param kernel What `ansatz::core::run_pass` calls for each batch of cells. It gets the fields in
///   the order of `inputs`. If it has a type `Scratch`, it gets scratch memory as well.
/// @param inputs The fields that it reads, from `reads`.
/// @param result Name of the field that it writes, which is not among `inputs`.
/// @return The step.
template <core::Combine combine, class Kernel, class... Names, class Result>
[[nodiscard]] constexpr CellPass<combine, Kernel, Reads<Names...>, Result>
cell_pass(Kernel kernel, [[maybe_unused]] Reads<Names...> inputs, [[maybe_unused]] Result result) {
  return {.kernel = std::move(kernel)};
}

namespace detail {

template <class T> inline constexpr bool is_step_list = false;
template <class... Steps> inline constexpr bool is_step_list<std::tuple<Steps...>> = true;

} // namespace detail

/// Steps to run one after the other: a `std::tuple` of what `cell_pass` returns.
template <class T>
concept StepList = detail::is_step_list<std::remove_cvref_t<T>>;

} // namespace ansatz::phys

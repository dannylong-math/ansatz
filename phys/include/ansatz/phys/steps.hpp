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

/// Names of the fields that `ansatz::phys::CellResidual` provides. Each name is a type, with a
/// constant for calls.
///
/// | Steps | `state` | `time_derivative` | `state_change` | `time_derivative_change` | `output` |
/// | --- | --- | --- | --- | --- | --- |
/// | `explicit_residual_steps` | \f$u\f$ | | | | \f$\dot u\f$ |
/// | `implicit_residual_steps` | \f$u\f$ | \f$\dot u\f$ | | | \f$F(t, u, \dot u)\f$ |
/// | `jvp_setup_steps` | \f$u\f$ | \f$\dot u\f$ | | | |
/// | `jvp_steps` | \f$u\f$ | \f$\dot u\f$ | \f$v\f$ | \f$\dot v\f$ | \f$\frac{\partial F}{\partial u} v + \frac{\partial F}{\partial \dot u} \dot v\f$ |
/// | `mass_inverse_steps` | \f$r\f$ | | | | \f$M^{-1} r\f$, for a diagonal \f$M\f$ |
namespace field {

/// Type of `state`.
struct State {};
/// The state at which the residual is computed. It can only be read.
inline constexpr State state;

/// Type of `time_derivative`.
struct TimeDerivative {};
/// The time derivative of the state in an implicit residual, where it is an input.
inline constexpr TimeDerivative time_derivative;

/// Type of `state_change`.
struct StateChange {};
/// The direction in which a product with the Jacobian changes the state.
inline constexpr StateChange state_change;

/// Type of `time_derivative_change`.
struct TimeDerivativeChange {};
/// The change of the time derivative that belongs to `state_change`.
inline constexpr TimeDerivativeChange time_derivative_change;

/// Type of `output`.
struct Output {};
/// The result, such as the time derivative of the state.
inline constexpr Output output;

} // namespace field

/// A field that a method needs in addition to the state and the output. `auxiliary_field` creates
/// it.
///
/// @tparam Name Type of its name.
/// @tparam Space Type of its function space, or `StateSpace`.
template <class Name, class Space> struct AuxiliaryField {
  using name = Name;  ///< Type of its name.
  const Space* space; ///< Which of its values belong to each cell. Null for `StateSpace`.
};

/// Stands for the function space of the state.
struct StateSpace {};

/// Declares a field that a method needs for intermediate results.
///
/// ```cpp
/// struct Viscosity {}; // the name
///
/// [[nodiscard]] auto auxiliary_fields() const {
///   return std::tuple(phys::auxiliary_field(Viscosity(), vertices_));
/// }
/// ```
///
/// It has numbers of the same type as the state.
///
/// @param name Name of the field, an object of an empty type that the method defines for it.
/// @param space Its unknowns, on the same mesh as those of the state. It has to live as long as the
///   physics, so it is usually a member.
/// @return The declaration.
template <class Name, class Space>
[[nodiscard]] constexpr AuxiliaryField<Name, Space> auxiliary_field([[maybe_unused]] Name name,
                                                                    const Space& space) noexcept {
  return {.space = &space};
}

/// Declares a field on the function space of the state, with as many components.
///
/// It has the same layout as the state, so algebra can combine both.
///
/// @param name Name of the field, an object of an empty type that the method defines for it.
/// @return The declaration.
template <class Name>
[[nodiscard]] constexpr AuxiliaryField<Name, StateSpace>
auxiliary_field([[maybe_unused]] Name name) noexcept {
  return {.space = nullptr};
}

/// Not possible, as the space would end at once.
template <class Name, class Space>
AuxiliaryField<Name, Space> auxiliary_field(Name name, const Space&& space) = delete;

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
/// @return The list, for `cell_pass` and `field_operation`.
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
/// held. Those of later passes are combined with it, so several passes can add to the output. A
/// field keeps its values until a step writes it again, also from one residual to the next.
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

/// A step that runs once for whole vectors. `field_operation` creates it.
///
/// @tparam Function Type of the function.
/// @tparam Inputs Names of the fields that it reads, as `Reads`.
/// @tparam Result Name of the field that it changes.
template <class Function, class Inputs, class Result> struct FieldOperation {
  using result = Result; ///< Name of the field that it changes.

  Function function; ///< Does the work.
};

/// States that a function runs once for whole vectors, such as a solve with a mass matrix.
///
/// ```cpp
/// phys::field_operation(
///     [](const auto& mass, auto& out) -> core::Result<void, core::EvaluationError> {
///       out.set_quotient(out, mass);
///       return core::ok();
///     },
///     phys::reads(Mass()), phys::field::output);
/// ```
///
/// @param function Called as `function(inputs..., result)` with the vectors, of which only the last
///   can be changed. That one holds what earlier steps left there. If there are none in the same
///   list, the output is 0, while an auxiliary field still has the values of the last residual, or
///   undefined ones after a change of the size. The function returns a
///   `core::Result<void, core::EvaluationError>`. All ranks call it together. If it communicates,
///   it does so also after a failure. Ghost values are not up to date.
/// @param inputs The fields that it reads, from `reads`.
/// @param result Name of the field that it changes.
/// @return The step.
template <class Function, class... Names, class Result>
[[nodiscard]] constexpr FieldOperation<Function, Reads<Names...>, Result>
field_operation(Function function, [[maybe_unused]] Reads<Names...> inputs,
                [[maybe_unused]] Result result) {
  return {.function = std::move(function)};
}

namespace detail {

template <class T> inline constexpr bool is_step_list = false;
template <class... Steps> inline constexpr bool is_step_list<std::tuple<Steps...>> = true;

template <class T> inline constexpr bool is_field_list = false;
template <class... Names, class... Spaces>
inline constexpr bool is_field_list<std::tuple<AuxiliaryField<Names, Spaces>...>> = true;

} // namespace detail

/// The auxiliary fields of a method: a `std::tuple` of what `auxiliary_field` returns.
template <class T>
concept AuxiliaryFieldList = detail::is_field_list<std::remove_cvref_t<T>>;

/// Steps to run one after the other: a `std::tuple` of what `cell_pass` and `field_operation`
/// return.
template <class T>
concept StepList = detail::is_step_list<std::remove_cvref_t<T>>;

} // namespace ansatz::phys

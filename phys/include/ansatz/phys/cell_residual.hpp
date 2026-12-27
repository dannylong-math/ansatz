/// @file
/// Runs the steps of a method on the cells of a mesh, for a time stepper.
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/kernel_scratch.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/phys/concepts.hpp>
#include <ansatz/phys/steps.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>

namespace ansatz::phys {

namespace detail {

// A vector, the name that steps use for it, and where the values of each cell are.
template <class Name, class Vector, core::CellMap Map>
struct NamedField {
  using name = Name;
  Vector* vector;
  Map map;
};

// Finds a field by its name.
template <class Name, class... Fields>
[[nodiscard]] constexpr const auto& find_field(const std::tuple<Fields...>& fields) {
  constexpr std::array matches{std::same_as<Name, typename Fields::name>...};
  static_assert(std::ranges::count(matches, true) > 0,
                "a step uses a field that the method does not have");
  static_assert(std::ranges::count(matches, true) < 2,
                "a method has two fields with the same name");
  constexpr auto place =
      static_cast<std::size_t>(std::ranges::find(matches, true) - matches.begin());
  return std::get<place>(fields);
}

// An auxiliary field and its values.
template <class Field, class Vector>
struct StoredField {
  using name = Field::name;
  Field field;
  Vector vector;
};

// The same for each field of a method.
template <class Fields, class Vector>
struct StoredFields;
template <class... Fields, class Vector>
struct StoredFields<std::tuple<Fields...>, Vector> {
  using type = std::tuple<StoredField<Fields, Vector>...>;
};

// The scratch memory of a step, if it needs any.
template <class Step, class Registry>
struct StepScratch {
  explicit StepScratch(Registry& /*registry*/) {}
};
template <core::Combine combine, core::KernelWithScratch Kernel, class Inputs, class Result,
          core::Backend B, core::Communication C>
struct StepScratch<CellPass<combine, Kernel, Inputs, Result>, core::MemoryRegistry<B, C>> {
  explicit StepScratch(core::MemoryRegistry<B, C>& registry) : memory(registry) {}
  core::KernelScratch<Kernel, B, C> memory;
};

// The same for each step of a list.
template <class Steps, class Registry>
struct ScratchOf;
template <class... Steps, class Registry>
struct ScratchOf<std::tuple<Steps...>, Registry> {
  using type = std::tuple<StepScratch<Steps, Registry>...>;
  [[nodiscard]] static type create(Registry& registry) {
    return type{StepScratch<Steps, Registry>(registry)...}; // braces keep the order
  }
};

// Whether no step before step `I` of a list writes the same field.
template <std::size_t I, class Steps>
inline constexpr bool is_first_to_write = []<std::size_t... Before>(
                                              std::index_sequence<Before...>) {
  using Result = std::tuple_element_t<I, Steps>::result;
  return (!std::same_as<Result, typename std::tuple_element_t<Before, Steps>::result> && ...);
}(std::make_index_sequence<I>());

} // namespace detail

/// Computes a residual with the steps that a method declares, on all cells of a mesh.
///
/// ```cpp
/// phys::CellResidual residual(physics, space, layout);
/// registry.connect(residual); // creates the arrays that the method needs
/// stepper.add_explicit_residual<ode::Overwrite>(std::ref(residual));
/// ```
///
/// The registry and the time stepper refer to this object, so it stays at its place in memory: it
/// can be neither copied nor moved.
///
/// @tparam Physics Type of the physics.
/// @tparam Space Type of the function space of the state.
/// @tparam B Type of the backend.
/// @tparam C Type of the communication.
template <CellPhysics Physics, FunctionSpace Space, core::Backend B = core::backend::Serial,
          core::Communication C = core::comm::Single>
class CellResidual {
public:
  using value_type = Physics::value_type;               ///< Type of the numbers.
  using vector_type = linalg::Vector<value_type, B, C>; ///< Type of the vectors.
  using layout_type = linalg::Layout<B, C>;             ///< Type of the layout.
  /// What a residual returns.
  using result_type = core::Result<void, core::EvaluationError>;

  /// Combines a method with a mesh.
  ///
  /// @param physics The equations and the method, of which this object keeps a copy.
  /// @param space Where the values of each cell are in the state. It has to live longer than this
  ///   object.
  /// @param layout The layout of the state.
  /// @throws core::FatalError if the space does not fit the layout or the physics.
  CellResidual(Physics physics, const Space& space, layout_type layout)
      : physics_(std::move(physics)), space_(&space), layout_(std::move(layout)) {
    const core::Shape expected = space.shape();
    const core::Shape& shape = layout_.shape();
    if (expected.owned != shape.owned || expected.ghost != shape.ghost ||
        expected.components != shape.components) {
      core::fatal("the layout of the state does not have the size of its function space");
    }
    if (expected.components != Physics::component_count) {
      core::fatal("the function space has another number of components than the physics");
    }
  }

  /// Not possible, as the space would end at once.
  CellResidual(Physics physics, const Space&& space, layout_type layout) = delete;

  CellResidual(const CellResidual&) = delete;
  CellResidual& operator=(const CellResidual&) = delete;

  /// Creates the arrays that the method needs. `ansatz::core::MemoryRegistry::connect` calls it.
  ///
  /// @param registry Allocates them.
  void create_storage(core::MemoryRegistry<B, C>& registry) {
    // One after the other, as all ranks have to create their arrays in the same order.
    StoredFields auxiliary = std::apply(
        [&](const auto&... field) {
          return StoredFields{detail::StoredField{field, create_vector(registry, *field.space)}...};
        },
        physics_.auxiliary_fields());
    auto explicit_scratch = ExplicitScratch::create(registry);
    storage_ = std::make_unique<Storage>(std::move(auxiliary), std::move(explicit_scratch));
  }

  /// Computes the time derivative of the state. This is an `ansatz::ode::ExplicitResidual`.
  ///
  /// All ranks call it together. After a failure of one step, the others still run, as other ranks
  /// may wait for messages.
  ///
  /// @param t The time. Steps do not use it yet.
  /// @param u The state. Its ghost values are refreshed.
  /// @param[out] u_dot The time derivative. What it held before does not matter.
  /// @return A success, or the first failure on this rank.
  /// @pre The registry has called `create_storage` and allocated its arrays.
  // TODO: give the time to the steps, once a method has a source that depends on it.
  result_type operator()([[maybe_unused]] double t, const vector_type& u, vector_type& u_dot) {
    assert(storage_ != nullptr && "a CellResidual was used before MemoryRegistry::connect");
    return run(physics_.explicit_residual_steps(), storage_->explicit_scratch,
               std::tuple_cat(std::tuple(name_field<field::State>(u, space_->index_map()),
                                         name_field<field::Output>(u_dot, space_->index_map())),
                              name_auxiliary_fields()));
  }

private:
  /// The steps of the explicit residual.
  using ExplicitSteps = decltype(std::declval<const Physics&>().explicit_residual_steps());
  /// The scratch memory of their kernels.
  using ExplicitScratch = detail::ScratchOf<ExplicitSteps, core::MemoryRegistry<B, C>>;

  /// The auxiliary fields with their values, as a `std::tuple`.
  using StoredFields =
      detail::StoredFields<decltype(std::declval<const Physics&>().auxiliary_fields()),
                           vector_type>::type;

  /// Everything that takes memory from the registry.
  struct Storage {
    StoredFields auxiliary; ///< The auxiliary fields.
    ExplicitScratch::type explicit_scratch; ///< For each step of the explicit residual.
  };

  /// Creates a vector for an auxiliary field.
  ///
  /// @param registry Allocates it.
  /// @param space Its unknowns.
  /// @return The vector.
  // TODO: with several ranks, the layout needs the neighbors and the sharing of that of the state.
  [[nodiscard]] static vector_type create_vector(core::MemoryRegistry<B, C>& registry,
                                                 const FunctionSpace auto& space) {
    const layout_type layout(registry.create_layout(space.shape()));
    return layout.template create_vector<value_type>(core::Lifetime::scratch);
  }

  /// Lets steps find the auxiliary fields.
  ///
  /// @return A `std::tuple` of what `name_field` returns.
  [[nodiscard]] auto name_auxiliary_fields() {
    return std::apply(
        [](auto&... stored) {
          return std::tuple(name_field<typename std::remove_cvref_t<decltype(stored)>::name>(
              stored.vector, stored.field.space->index_map())...);
        },
        storage_->auxiliary);
  }

  /// Lets steps find a vector by a name.
  ///
  /// @tparam Name Type of the name.
  /// @param vector The vector.
  /// @param map Where the values of each cell are.
  /// @return What `run` takes in its list of fields.
  template <class Name, class Vector, core::CellMap Map>
  [[nodiscard]] static detail::NamedField<Name, Vector, Map> name_field(Vector& vector, Map map) {
    return {.vector = &vector, .map = std::move(map)};
  }

  /// Runs steps one after the other, also after a failure.
  ///
  /// @param steps The steps.
  /// @param scratch Their scratch memory.
  /// @param fields All fields that they can use.
  /// @return The first failure, or a success.
  template <class... Steps, class Scratch, class Fields>
  result_type run(const std::tuple<Steps...>& steps, Scratch& scratch, const Fields& fields) {
    result_type result = core::ok();
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      ((result = std::move(result).and_also([&] {
         constexpr bool is_first = detail::is_first_to_write<I, std::tuple<Steps...>>;
         return run_step<is_first>(std::get<I>(steps), std::get<I>(scratch), fields);
       })),
       ...);
    }(std::index_sequence_for<Steps...>());
    return result;
  }

  /// Runs a pass over the cells.
  ///
  /// @tparam IsFirst Whether it is the first of its list to write its result.
  /// @param pass The step.
  /// @param scratch The scratch memory of its kernel, if it needs any.
  /// @param fields All fields that it can use.
  /// @return Whether the kernel succeeded for all cells of this rank.
  template <bool IsFirst, core::Combine combine, class Kernel, class... Names, class Result,
            class Scratch, class Fields>
  result_type run_step(const CellPass<combine, Kernel, Reads<Names...>, Result>& pass,
                       Scratch& scratch, const Fields& fields) {
    const auto& result = detail::find_field<Result>(fields);
    if constexpr (IsFirst) {
      // TODO: a GPU has to do this in its own memory.
      std::ranges::fill(result.vector->owned_values(), core::neutral_value<value_type>(combine));
    }
    const std::tuple reads{core::gather_from(*detail::find_field<Names>(fields).vector,
                                             detail::find_field<Names>(fields).map)...};
    const auto write = core::scatter_into<combine>(*result.vector, result.map);
    const auto cells = space_->template batches<Physics::lanes>();
    if constexpr (core::KernelWithScratch<Kernel>) {
      return core::run_pass(layout_.context(), cells, pass.kernel, scratch.memory, reads, write);
    } else {
      return core::run_pass(layout_.context(), cells, pass.kernel, reads, write);
    }
  }

  Physics physics_;    ///< The equations and the method.
  const Space* space_; ///< Where the values of each cell are in the state.
  layout_type layout_; ///< The layout of the state.
  std::unique_ptr<Storage> storage_; ///< The arrays, once there is a registry.
};

} // namespace ansatz::phys

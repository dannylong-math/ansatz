/// @file
/// Runs the steps of a method on the cells of a mesh, for a time stepper.
#pragma once

#include <ansatz/core/agree_on_failure.hpp>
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
#include <span>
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

template <class Physics>
[[nodiscard]] auto setup_steps([[maybe_unused]] const Physics& physics) {
  if constexpr (HasSetup<Physics>) {
    return physics.setup_steps();
  } else {
    return std::tuple();
  }
}

template <class Physics>
[[nodiscard]] auto explicit_steps(const Physics& physics, [[maybe_unused]] double t) {
  if constexpr (HasStepsInTime<Physics>) {
    return physics.explicit_residual_steps(t);
  } else {
    return physics.explicit_residual_steps();
  }
}

} // namespace detail

/// Computes a residual with the steps that a method declares, on all cells of a mesh.
///
/// ```cpp
/// const linalg::Layout layout(registry.create_layout(space.shape()), space.ghost_neighbors());
/// phys::CellResidual residual(physics, space, layout);
/// registry.connect(residual); // creates the arrays that the method needs
/// stepper.add_explicit_residual<ode::Overwrite>(std::ref(residual));
/// ```
///
/// The registry and the time stepper refer to this object, so it stays at its place in memory: it
/// can be neither copied nor moved.
///
/// On several ranks, all of them do the same, each with its own part of the mesh. Auxiliary fields
/// get ghost values like the state, and ranks share their memory in the same way.
///
/// If the mesh changes, its parts have to follow in this order:
///
/// ```cpp
/// space = Space(finer); // the object that was given to the constructor
/// residual.replace_physics(Physics(parameters, finer.cell_size()));
/// registry.resize(layout, space.shape(), transfer); // also resizes the auxiliary fields
/// ```
///
/// This works on one rank only, and with a layout that was created without neighbors. A layout cannot
/// replace its neighbors yet.
///
/// A residual stops with a `core::FatalError` if the sizes do not fit each other. It cannot notice
/// physics with an old size of the cells.
///
/// If this object ends before the registry, call `registry.disconnect(residual)` first. Otherwise
/// the next change of a size uses it after its end.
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
    require_size_of_space();
    if (space.shape().components != Physics::component_count) {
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
    registry_ = &registry;
    // One after the other, as all ranks have to create their arrays in the same order.
    StoredFields auxiliary = std::apply(
        [&](const auto&... field) {
          return StoredFields{detail::StoredField{field, create_vector(registry, field)}...};
        },
        physics_.auxiliary_fields());
    auto setup_scratch = SetupScratch::create(registry);
    auto explicit_scratch = ExplicitScratch::create(registry);
    storage_ = std::make_unique<Storage>(std::move(auxiliary), std::move(setup_scratch),
                                         std::move(explicit_scratch));
    is_set_up_ = false; // the arrays are new
  }

  /// Replaces the equations and the method, such as for another size of the cells or other spaces of
  /// auxiliary fields. The next residual prepares again.
  ///
  /// If the size of the state or of an auxiliary field changes, call
  /// `ansatz::core::MemoryRegistry::resize` afterwards, as described at this class.
  ///
  /// All ranks call it together, as they also prepare together.
  ///
  /// @param physics The new physics, of which this object keeps a copy.
  void replace_physics(Physics physics) {
    physics_ = std::move(physics);
    is_set_up_ = false;
    if (storage_ == nullptr) return;
    // The declarations point to spaces that may have ended with the old physics.
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      const auto fields = physics_.auxiliary_fields();
      ((std::get<I>(storage_->auxiliary).field = std::get<I>(fields)), ...);
    }(std::make_index_sequence<std::tuple_size_v<StoredFields>>());
  }

  /// Gives auxiliary fields the size of their spaces, and lets the next residual prepare again.
  /// `ansatz::core::MemoryRegistry::resize` calls it, on all ranks.
  ///
  /// @throws core::FatalError if there is not enough memory.
  void after_resize() {
    is_set_up_ = false;
    std::apply([&](const auto&... stored) { (resize_vector(stored), ...); }, storage_->auxiliary);
  }

  /// Computes the time derivative of the state. This is an `ansatz::ode::ExplicitResidual`.
  ///
  /// All ranks call it together. After a failure of one step, the others still run, as other ranks
  /// may wait for messages.
  ///
  /// If the setup of the method fails on any rank, all of them return a failure and compute
  /// nothing. The next call tries again.
  ///
  /// @param t The time, for methods whose steps depend on it.
  /// @param u The state. Its ghost values are refreshed.
  /// @param[out] u_dot The time derivative. What it held before does not matter, as the first step
  ///   that writes it replaces that, or starts with 0 if it is a `field_operation`. Auxiliary fields
  ///   keep their values from one residual to the next until a step writes them.
  /// @return A success, or the first failure on this rank.
  /// @throws core::FatalError if a vector has another layout than the state, or if a function space
  ///   and its layout do not have the same size.
  /// @pre The registry has called `create_storage` and allocated its arrays.
  result_type operator()(double t, const vector_type& u, vector_type& u_dot) {
    assert(storage_ != nullptr && "a CellResidual was used before MemoryRegistry::connect");
    if (!(u.layout() == layout_) || !(u_dot.layout() == layout_)) {
      core::fatal("a residual was called with a vector that does not have the layout of the state");
    }
    require_size_of_space();
    std::apply([&](const auto&... stored) { (require_size_of_space(stored), ...); },
               storage_->auxiliary);
    if (result_type ready = set_up(); !ready) return ready;
    return run(detail::explicit_steps(physics_, t), storage_->explicit_scratch,
               std::tuple_cat(std::tuple(name_field<field::State>(u, space_->index_map()),
                                         name_field<field::Output>(u_dot, space_->index_map())),
                              name_auxiliary_fields()));
  }

private:
  /// The steps of the explicit residual.
  using ExplicitSteps = decltype(detail::explicit_steps(std::declval<const Physics&>(), 0.0));
  /// The steps that run before the first one.
  using SetupSteps = decltype(detail::setup_steps(std::declval<const Physics&>()));
  /// The scratch memory of the kernels of the setup.
  using SetupScratch = detail::ScratchOf<SetupSteps, core::MemoryRegistry<B, C>>;
  /// The scratch memory of the kernels of the explicit residual.
  using ExplicitScratch = detail::ScratchOf<ExplicitSteps, core::MemoryRegistry<B, C>>;

  /// The auxiliary fields with their values, as a `std::tuple`.
  using StoredFields =
      detail::StoredFields<decltype(std::declval<const Physics&>().auxiliary_fields()),
                           vector_type>::type;

  /// Everything that takes memory from the registry.
  struct Storage {
    StoredFields auxiliary; ///< The auxiliary fields.
    SetupScratch::type setup_scratch; ///< For each step of the setup.
    ExplicitScratch::type explicit_scratch; ///< For each step of the explicit residual.
  };

  /// Creates a vector for an auxiliary field.
  ///
  /// It is scratch memory, so a change of the size does not convert it. That is enough also for the
  /// results of the setup, which runs again then. Ranks share it like the state.
  ///
  /// @param registry Allocates it.
  /// @param field The declaration of the field.
  /// @return The vector.
  template <class Name, class FieldSpace>
  [[nodiscard]] vector_type create_vector(core::MemoryRegistry<B, C>& registry,
                                          const AuxiliaryField<Name, FieldSpace>& field) const {
    if constexpr (std::same_as<FieldSpace, StateSpace>) {
      return layout_.template create_vector<value_type>(core::Lifetime::scratch);
    } else {
      const auto sizes = registry.create_layout(field.space->shape(), layout_.options());
      // TODO: also give the neighbors, of which there are none, on one rank. A layout that got them
      // cannot exchange ghost values after a change of its size, until it can replace them.
      const layout_type layout = layout_.context().communication().size() == 1
                                     ? layout_type(sizes)
                                     : layout_type(sizes, field.space->ghost_neighbors());
      return layout.template create_vector<value_type>(core::Lifetime::scratch);
    }
  }

  /// Gives an auxiliary field the size of its space. Those on the space of the state have it already.
  ///
  /// @param stored The field.
  // TODO: with several ranks, the layout also needs the new neighbors of the space, once layouts
  // can replace them.
  template <class Name, class FieldSpace>
  void resize_vector(
      const detail::StoredField<AuxiliaryField<Name, FieldSpace>, vector_type>& stored) {
    if constexpr (!std::same_as<FieldSpace, StateSpace>) {
      // Also if this rank has the right size, as another one may not. There is nothing to convert.
      registry_->resize(stored.vector.layout(), stored.field.space->shape(),
                        []<class T>(std::span<const T> /*from*/, std::span<T> /*to*/) {});
    }
  }

  /// Stops unless the state has the size of its function space.
  ///
  /// @throws core::FatalError otherwise.
  void require_size_of_space() const {
    if (!has_size_of(layout_, *space_)) {
      core::fatal("the layout of the state does not have the size of its function space");
    }
  }

  /// Stops unless an auxiliary field has the size of its space, on as many cells as the state.
  ///
  /// @param stored The field.
  /// @throws core::FatalError otherwise.
  template <class Name, class FieldSpace>
  void require_size_of_space(
      const detail::StoredField<AuxiliaryField<Name, FieldSpace>, vector_type>& stored) const {
    if constexpr (!std::same_as<FieldSpace, StateSpace>) {
      const FieldSpace& space = *stored.field.space;
      if (space.template batches<1>().size() != space_->template batches<1>().size()) {
        core::fatal("the function spaces of the state and of an auxiliary field do not have the same "
                    "number of cells");
      }
      if (!has_size_of(stored.vector.layout(), space)) {
        core::fatal("an auxiliary field does not have the size of its function space; replace the "
                    "physics before the size of the state is changed");
      }
    }
  }

  /// Whether a layout has the size of a function space.
  ///
  /// @param layout The layout.
  /// @param space The space.
  /// @return True if all numbers of their shapes are equal.
  [[nodiscard]] static bool has_size_of(const layout_type& layout, const auto& space) {
    const core::Shape expected = space.shape();
    const core::Shape& shape = layout.shape();
    return expected.owned == shape.owned && expected.ghost == shape.ghost &&
           expected.components == shape.components;
  }

  /// Where the values of each cell are in an auxiliary field.
  ///
  /// @param field The declaration of the field.
  /// @return The map.
  template <class Name, class FieldSpace>
  [[nodiscard]] core::CellMap auto map_of(const AuxiliaryField<Name, FieldSpace>& field) const {
    if constexpr (std::same_as<FieldSpace, StateSpace>) {
      return space_->index_map();
    } else {
      return field.space->index_map();
    }
  }

  /// Lets steps find the auxiliary fields.
  ///
  /// @return A `std::tuple` of what `name_field` returns.
  [[nodiscard]] auto name_auxiliary_fields() {
    return std::apply(
        [&](auto&... stored) {
          return std::tuple(name_field<typename std::remove_cvref_t<decltype(stored)>::name>(
              stored.vector, map_of(stored.field))...);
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

  /// Runs the setup of the method, unless that is done.
  ///
  /// The ranks agree on the result, so that they also agree on whether it has to run again.
  ///
  /// @return A success, or a failure on all ranks.
  result_type set_up() {
    if constexpr (detail::HasSetup<Physics>) {
      if (is_set_up_) return core::ok();
      result_type result = core::agree_on_failure(
          layout_.context(),
          run(detail::setup_steps(physics_), storage_->setup_scratch, name_auxiliary_fields()));
      is_set_up_ = static_cast<bool>(result);
      return result;
    } else {
      return core::ok();
    }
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

  /// Runs an operation on whole vectors.
  ///
  /// @tparam IsFirst Whether it is the first of its list to write its result. The output is 0 then,
  ///   while other fields keep their values.
  /// @param operation The step.
  /// @param fields All fields that it can use.
  /// @return What the function returns.
  template <bool IsFirst, class Function, class... Names, class Result, class Scratch, class Fields>
  result_type run_step(const FieldOperation<Function, Reads<Names...>, Result>& operation,
                       Scratch& /*scratch*/, const Fields& fields) {
    if constexpr (IsFirst && std::same_as<Result, field::Output>) {
      std::ranges::fill(detail::find_field<Result>(fields).vector->owned_values(), value_type(0));
    }
    return operation.function(std::as_const(*detail::find_field<Names>(fields).vector)...,
                              *detail::find_field<Result>(fields).vector);
  }

  Physics physics_;    ///< The equations and the method.
  const Space* space_; ///< Where the values of each cell are in the state.
  layout_type layout_; ///< The layout of the state.
  core::MemoryRegistry<B, C>* registry_ = nullptr; ///< Where the arrays are from.
  std::unique_ptr<Storage> storage_; ///< The arrays, once there is a registry.
  bool is_set_up_ = false; ///< Whether the setup was done for the current size.
};

} // namespace ansatz::phys

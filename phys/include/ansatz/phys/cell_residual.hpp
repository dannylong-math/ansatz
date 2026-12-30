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
#include <initializer_list>
#include <memory>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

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

// An auxiliary field and its values. There is one vector for each node of a slab if the setup of
// products writes it, and a single one otherwise.
template <class Field, class Vector>
struct StoredField {
  using name = Field::name;
  Field field;
  std::vector<Vector> vectors;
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

// The steps of a list, or none if the method does not have it.
template <class List, class Physics>
[[nodiscard]] auto steps_of([[maybe_unused]] const Physics& physics, [[maybe_unused]] double t) {
  if constexpr (HasStepsInTime<Physics, List>) {
    return List::get(physics, t);
  } else if constexpr (HasSteps<Physics, List>) {
    return List::get(physics);
  } else {
    return std::tuple();
  }
}

// Whether a step of a list writes a field.
template <class Name, class Steps>
inline constexpr bool is_written_by = false;
template <class Name, class... Steps>
inline constexpr bool is_written_by<Name, std::tuple<Steps...>> =
    (std::same_as<Name, typename Steps::result> || ...);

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
/// For an implicit method, the same object is the residual \f$F(t, u, \dot u)\f$, if the physics
/// has one:
///
/// ```cpp
/// stepper.add_implicit_residual<ode::Overwrite>(std::ref(residual))
///     .add_jvp_setup(residual.jvp_setup())
///     .add_jvp<ode::Overwrite>(residual.jvp());
/// ```
///
/// A residual that contains a mass matrix is small on small cells, so the solver has to know how
/// small. The time stepper finds that in `residual_scale()`. If the physics has no
/// `mass_inverse_steps`, or if a lambda calls this object, the stepper needs
/// `ansatz::ode::TimeStepper::add_residual_scale`. Without a scale, a step can end with a wrong
/// state and no error.
///
/// The solver of the steps works on all nodes of a time slab. A program that creates it includes
/// `<ansatz/linalg/block_basis.hpp>` too, see `ansatz::ode::TimeStepper::slab_layout`.
///
/// If the physics takes its products from `ansatz::core::jvp`, as `AdvectionDiffusion` does, a
/// program that uses `jvp()` links to the CMake target `ansatz::derivatives`.
///
/// The registry and the time stepper refer to this object, so it stays at its place in memory: it
/// can be neither copied nor moved.
///
/// On several ranks, all of them do the same, each with its own part of the mesh. Auxiliary fields
/// get ghost values like the state, and ranks share their memory in the same way.
///
/// If the mesh changes, everything else has to follow in this order, on all ranks:
///
/// ```cpp
/// space = Space(finer); // the object that was given to the constructor
/// residual.replace_physics(Physics(parameters, finer.cell_size()));
/// registry.resize(layout, space.shape(), transfer);
/// layout.replace_neighbors(space.ghost_neighbors());
/// ```
///
/// Auxiliary fields get their new sizes and neighbors during `resize`. If `transfer` needs the old
/// mesh and space, keep them, for example with `const Space old = std::exchange(space, ...)`.
///
/// A residual stops with a `core::FatalError` if the sizes do not fit each other. It cannot notice
/// physics with an old size of the cells, or physics of a mesh that was split between ranks in
/// another way but has as many cells on each of them. The results are then wrong.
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
  /// @param slab_nodes For how many nodes of a time slab `jvp_setup` keeps its results, at least 1.
  ///   Only a method with `jvp_setup_steps` needs more than one, and takes memory for each.
  /// @throws core::FatalError if the space does not fit the layout or the physics, or if there is
  ///   no node.
  CellResidual(Physics physics, const Space& space, layout_type layout, int slab_nodes = 1)
      : physics_(std::move(physics)), space_(&space), layout_(std::move(layout)),
        slab_nodes_(slab_nodes) {
    if (slab_nodes < 1) core::fatal("a time slab has at least one node");
    require_size_of_space();
    if (space.shape().components != Physics::component_count) {
      core::fatal("the function space has another number of components than the physics");
    }
  }

  /// Not possible, as the space would end at once.
  CellResidual(Physics physics, const Space&& space, layout_type layout,
               int slab_nodes = 1) = delete;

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
          return StoredFields{detail::StoredField{field, create_vectors(registry, field)}...};
        },
        physics_.auxiliary_fields());
    auto setup_scratch = Scratch<detail::SetupList>::create(registry);
    auto explicit_scratch = Scratch<detail::ExplicitList>::create(registry);
    auto implicit_scratch = Scratch<detail::ImplicitList>::create(registry);
    auto jvp_setup_scratch = Scratch<detail::JvpSetupList>::create(registry);
    auto jvp_scratch = Scratch<detail::JvpList>::create(registry);
    auto mass_inverse_scratch = Scratch<detail::MassInverseList>::create(registry);
    storage_ = std::make_unique<Storage>(std::move(auxiliary), std::move(setup_scratch),
                                         std::move(explicit_scratch), std::move(implicit_scratch),
                                         std::move(jvp_setup_scratch), std::move(jvp_scratch),
                                         std::move(mass_inverse_scratch));
    forget_setups(); // the arrays are new
  }

  /// Replaces the equations and the method, such as for another size of the cells or other spaces
  /// of auxiliary fields. The next residual prepares again.
  ///
  /// If the size of the state or of an auxiliary field changes, call
  /// `ansatz::core::MemoryRegistry::resize` afterwards, as described at this class.
  ///
  /// All ranks call it together, as they also prepare together. Products need a new `jvp_setup`
  /// first.
  ///
  /// @param physics The new physics, of which this object keeps a copy.
  void replace_physics(Physics physics) {
    physics_ = std::move(physics);
    forget_setups();
    if (storage_ == nullptr) return;
    // The declarations point to spaces that may have ended with the old physics.
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      const auto fields = physics_.auxiliary_fields();
      ((std::get<I>(storage_->auxiliary).field = std::get<I>(fields)), ...);
    }(std::make_index_sequence<std::tuple_size_v<StoredFields>>());
  }

  /// Gives auxiliary fields the size and the neighbors of their spaces, and lets the next residual
  /// prepare again. Products need a new `jvp_setup` too.
  /// `ansatz::core::MemoryRegistry::resize` calls it, on all ranks.
  ///
  /// @throws core::FatalError if there is not enough memory.
  void after_resize() {
    forget_setups();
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
  ///   that writes it replaces that, or starts with 0 if it is a `field_operation`. Auxiliary
  ///   fields keep their values from one residual to the next until a step writes them.
  /// @return A success, or the first failure on this rank.
  /// @throws core::FatalError if a vector has another layout than the state, or if a function space
  ///   and its layout do not have the same size.
  /// @pre The registry has called `create_storage` and allocated its arrays. The output is another
  ///   vector than the inputs.
  result_type operator()(double t, const vector_type& u, vector_type& u_dot)
    requires detail::HasSteps<Physics, detail::ExplicitList>
  {
    if (result_type ready = prepare({&u}, &u_dot); !ready) return ready;
    return run(detail::steps_of<detail::ExplicitList>(physics_, t), storage_->explicit_scratch,
               std::tuple_cat(std::tuple(name_field<field::State>(u),
                                         name_field<field::Output>(u_dot)),
                              name_auxiliary_fields()));
  }

  /// Computes the residual \f$F(t, u, \dot u)\f$. This is an `ansatz::ode::ImplicitResidual`.
  ///
  /// All ranks call it together. What the explicit form says about failures holds here too.
  ///
  /// @param t The time, for methods whose steps depend on it.
  /// @param u The state. Ghost values are refreshed, here and in `u_dot`, if a pass reads the
  ///   field.
  /// @param u_dot The time derivative of the state.
  /// @param[out] out The residual. What it held before does not matter.
  /// @return A success, or the first failure on this rank.
  /// @throws core::FatalError if a vector has another layout than the state, or if a function space
  ///   and its layout do not have the same size.
  /// @pre The registry has called `create_storage` and allocated its arrays. The output is another
  ///   vector than the inputs.
  result_type operator()(double t, const vector_type& u, const vector_type& u_dot, vector_type& out)
    requires detail::HasSteps<Physics, detail::ImplicitList>
  {
    if (result_type ready = prepare({&u, &u_dot}, &out); !ready) return ready;
    return run(detail::steps_of<detail::ImplicitList>(physics_, t), storage_->implicit_scratch,
               std::tuple_cat(std::tuple(name_field<field::State>(u),
                                         name_field<field::TimeDerivative>(u_dot),
                                         name_field<field::Output>(out)),
                              name_auxiliary_fields()));
  }

  /// Computes the residuals at all nodes of a time slab, one after the other. This is an
  /// `ansatz::ode::SlabImplicitResidual`.
  ///
  /// @param t The time of each node.
  /// @param u The state at each node.
  /// @param u_dot The time derivative at each node.
  /// @param[out] out The residual at each node.
  /// @return A success, or the first failure on this rank. The other nodes are computed also after
  ///   a failure.
  /// @throws core::FatalError as the form for one node does, or if the spans have different sizes.
  // TODO(benchmarks): one loop over the cells for all nodes, with one message for all ghost values.
  result_type operator()(std::span<const double> t, std::span<const vector_type> u,
                         std::span<const vector_type> u_dot, std::span<vector_type> out)
    requires detail::HasSteps<Physics, detail::ImplicitList>
  {
    require_size_of_slab(t.size(), {u.size(), u_dot.size(), out.size()});
    return for_each_node(t.size(),
                         [&](std::size_t k) { return (*this)(t[k], u[k], u_dot[k], out[k]); });
  }

  /// The function that `jvp_setup` returns: an `ansatz::ode::JacobianVectorProductSetup`, and an
  /// `ansatz::ode::SlabJacobianVectorProductSetup`.
  class JvpSetup {
  public:
    /// Prepares for products at one state.
    ///
    /// @param t The time.
    /// @param u The state.
    /// @param u_dot Its time derivative.
    /// @return A success, or the first failure on this rank.
    result_type operator()(double t, const vector_type& u, const vector_type& u_dot) const {
      return (*this)({&t, 1}, {&u, 1}, {&u_dot, 1});
    }

    /// Prepares for products at all nodes of a slab.
    ///
    /// @param t The time of each node.
    /// @param u The state at each node.
    /// @param u_dot The time derivative at each node.
    /// @return A success, or the first failure on this rank.
    result_type operator()(std::span<const double> t, std::span<const vector_type> u,
                           std::span<const vector_type> u_dot) const {
      return residual_->set_up_products(t, u, u_dot);
    }

  private:
    friend CellResidual;
    /// From `jvp_setup`.
    ///
    /// @param residual Does the work.
    explicit JvpSetup(CellResidual& residual) : residual_(&residual) {}
    CellResidual* residual_; ///< Does the work.
  };

  /// The function that `jvp` returns: an `ansatz::ode::JacobianVectorProduct`, and an
  /// `ansatz::ode::SlabJacobianVectorProduct`.
  class Jvp {
  public:
    /// Computes a product at one state.
    ///
    /// @param t The time.
    /// @param u The state.
    /// @param u_dot Its time derivative.
    /// @param v The change of the state.
    /// @param v_dot The change of the time derivative.
    /// @param[out] out The product. What it held before does not matter.
    /// @return A success, or the first failure on this rank.
    result_type operator()(double t, const vector_type& u, const vector_type& u_dot,
                           const vector_type& v, const vector_type& v_dot, vector_type& out) const {
      return (*this)({&t, 1}, {&u, 1}, {&u_dot, 1}, {&v, 1}, {&v_dot, 1}, {&out, 1});
    }

    /// Computes a product at each node of a slab.
    ///
    /// @param t The time of each node.
    /// @param u The state at each node.
    /// @param u_dot The time derivative at each node.
    /// @param v The change of each state.
    /// @param v_dot The change of each time derivative.
    /// @param[out] out The product at each node. What it held before does not matter.
    /// @return A success, or the first failure on this rank.
    result_type operator()(std::span<const double> t, std::span<const vector_type> u,
                           std::span<const vector_type> u_dot, std::span<const vector_type> v,
                           std::span<const vector_type> v_dot, std::span<vector_type> out) const {
      return residual_->multiply(t, u, u_dot, v, v_dot, out);
    }

  private:
    friend CellResidual;
    /// From `jvp`.
    ///
    /// @param residual Does the work.
    explicit Jvp(CellResidual& residual) : residual_(&residual) {}
    CellResidual* residual_; ///< Does the work.
  };

  /// The function that prepares for products at one state, or at the states of all nodes of a slab.
  ///
  /// It replaces what it kept before. For a method without `jvp_setup_steps`, it does nothing but
  /// check sizes, and can be left out. All ranks call it together. It stops with a
  /// `core::FatalError` if a slab has more nodes than the constructor was told, and the method
  /// keeps data for them.
  ///
  /// @return A small object that refers to this one, for `ansatz::ode::TimeStepper::add_jvp_setup`.
  [[nodiscard]] JvpSetup jvp_setup() noexcept
    requires detail::HasSteps<Physics, detail::JvpList>
  {
    return JvpSetup(*this);
  }

  /// The function that multiplies the Jacobian of the implicit residual with a vector:
  /// \f$\frac{\partial F}{\partial u} v + \frac{\partial F}{\partial \dot u} \dot v\f$.
  ///
  /// All ranks call it together. It uses the data of the last `jvp_setup`, whatever residuals were
  /// computed since then, and stops with a `core::FatalError` if they are missing: before the first
  /// setup, after a change of the size or the physics, or if the setup was for fewer nodes.
  ///
  /// @return A small object that refers to this one, for `ansatz::ode::TimeStepper::add_jvp`. Its
  ///   output is replaced, so add it with `ansatz::ode::Overwrite`.
  [[nodiscard]] Jvp jvp() noexcept
    requires detail::HasSteps<Physics, detail::JvpList>
  {
    return Jvp(*this);
  }

  /// Multiplies with a diagonal matrix that is close to the inverse of the mass matrix.
  ///
  /// All ranks call it together.
  ///
  /// @param r The vector.
  /// @param[out] z The product.
  /// @return A success, or the first failure on this rank.
  /// @throws core::FatalError if a vector has another layout than the state, or if a function space
  ///   and its layout do not have the same size.
  /// @pre `r` and `z` are different vectors.
  result_type divide_by_mass(const vector_type& r, vector_type& z)
    requires detail::HasSteps<Physics, detail::MassInverseList>
  {
    if (result_type ready = prepare({&r}, &z); !ready) return ready;
    return run(detail::steps_of<detail::MassInverseList>(physics_, 0.0),
               storage_->mass_inverse_scratch,
               std::tuple_cat(std::tuple(name_field<field::State>(r), name_field<field::Output>(z)),
                              name_auxiliary_fields()));
  }

  /// The function that says how large the implicit residual may be: an entry of the state may have
  /// an error of 1 / (its weight), which changes the residual by the mass matrix times that,
  /// divided by the size of the step.
  ///
  /// `ansatz::ode::TimeStepper::add_implicit_residual` calls it, so a program does not have to.
  ///
  /// @return A small object that refers to this one. It is an `ansatz::ode::ResidualScale` whose
  ///   output is replaced.
  [[nodiscard]] auto residual_scale() noexcept
    requires detail::HasSteps<Physics, detail::MassInverseList>
  {
    return [this](double dt, const vector_type& /*u*/, const vector_type& weights,
                  vector_type& scale) -> result_type {
      result_type result = divide_by_mass(weights, scale);
      scale *= static_cast<value_type>(dt);
      return result;
    };
  }

private:
  /// The scratch memory of the kernels of a list.
  ///
  /// @tparam List The list.
  template <class List>
  using Scratch =
      detail::ScratchOf<decltype(detail::steps_of<List>(std::declval<const Physics&>(), 0.0)),
                        core::MemoryRegistry<B, C>>;

  /// The steps that prepare for products.
  using JvpSetupSteps =
      decltype(detail::steps_of<detail::JvpSetupList>(std::declval<const Physics&>(), 0.0));
  /// Whether that prepares anything.
  static constexpr bool has_jvp_setup = std::tuple_size_v<JvpSetupSteps> > 0;

  /// Whether an auxiliary field holds what the setup of products has computed.
  ///
  /// @tparam Name Name of the field.
  template <class Name>
  static constexpr bool belongs_to_products = detail::is_written_by<Name, JvpSetupSteps>;

  /// The auxiliary fields with their values, as a `std::tuple`.
  using StoredFields =
      detail::StoredFields<decltype(std::declval<const Physics&>().auxiliary_fields()),
                           vector_type>::type;

  /// Everything that takes memory from the registry.
  struct Storage {
    StoredFields auxiliary; ///< The auxiliary fields.
    Scratch<detail::SetupList>::type setup_scratch;       ///< For the steps of the setup.
    Scratch<detail::ExplicitList>::type explicit_scratch; ///< For those of the explicit residual.
    Scratch<detail::ImplicitList>::type implicit_scratch; ///< For those of the implicit residual.
    Scratch<detail::JvpSetupList>::type jvp_setup_scratch; ///< For those of the setup of products.
    Scratch<detail::JvpList>::type jvp_scratch;           ///< For those of the products.
    /// For those of the inverse of the mass matrix.
    Scratch<detail::MassInverseList>::type mass_inverse_scratch;
  };

  /// Lets the next call run the setup of the method again, and products ask for a new one.
  void forget_setups() {
    is_set_up_ = false;
    prepared_nodes_ = 0;
  }

  /// Does the work of `jvp_setup`.
  ///
  /// @param t The time of each node.
  /// @param u The state at each node.
  /// @param u_dot The time derivative at each node.
  /// @return A success, or the first failure on this rank.
  result_type set_up_products(std::span<const double> t, std::span<const vector_type> u,
                              std::span<const vector_type> u_dot) {
    require_size_of_slab(t.size(), {u.size(), u_dot.size()});
    if (has_jvp_setup && t.size() > static_cast<std::size_t>(slab_nodes_)) {
      core::fatal("a CellResidual was not created for as many nodes of a time slab; give their "
                  "number to its constructor");
    }
    prepared_nodes_ = t.size();
    can_multiply_ = true;
    return for_each_node(t.size(), [&](std::size_t k) {
      if (result_type ready = prepare({&u[k], &u_dot[k]}, nullptr); !ready) {
        can_multiply_ = false; // on all ranks, as they agree on this failure
        return ready;
      }
      return run(detail::steps_of<detail::JvpSetupList>(physics_, t[k]),
                 storage_->jvp_setup_scratch,
                 std::tuple_cat(std::tuple(name_field<field::State>(u[k]),
                                           name_field<field::TimeDerivative>(u_dot[k])),
                                name_auxiliary_fields<true>(k)));
    });
  }

  /// Does the work of `jvp`.
  ///
  /// @param t The time of each node.
  /// @param u The state at each node.
  /// @param u_dot The time derivative at each node.
  /// @param v The change of each state.
  /// @param v_dot The change of each time derivative.
  /// @param[out] out The product at each node.
  /// @return A success, or the first failure on this rank.
  result_type multiply(std::span<const double> t, std::span<const vector_type> u,
                       std::span<const vector_type> u_dot, std::span<const vector_type> v,
                       std::span<const vector_type> v_dot, std::span<vector_type> out) {
    require_size_of_slab(t.size(), {u.size(), u_dot.size(), v.size(), v_dot.size(), out.size()});
    if constexpr (has_jvp_setup) {
      if (t.size() > prepared_nodes_) {
        core::fatal("a product with a Jacobian needs a setup for its state first, also after a "
                    "change of the size or the physics");
      }
      if (!can_multiply_) {
        return core::recoverable(core::EvaluationError::other,
                                 "the setup for products with a Jacobian failed");
      }
    }
    return for_each_node(t.size(), [&](std::size_t k) {
      if (result_type ready = prepare({&u[k], &u_dot[k], &v[k], &v_dot[k]}, &out[k]); !ready) {
        return ready;
      }
      return run(detail::steps_of<detail::JvpList>(physics_, t[k]), storage_->jvp_scratch,
                 std::tuple_cat(std::tuple(name_field<field::State>(u[k]),
                                           name_field<field::TimeDerivative>(u_dot[k]),
                                           name_field<field::StateChange>(v[k]),
                                           name_field<field::TimeDerivativeChange>(v_dot[k]),
                                           name_field<field::Output>(out[k])),
                                name_auxiliary_fields<true>(k)));
    });
  }

  /// Checks sizes, and runs the setup of the method unless that is done.
  ///
  /// @param inputs The vectors that the call reads. All need the layout of the state.
  /// @param output The one that it writes, which is none of them, or null.
  /// @return A success, or a failure on all ranks.
  /// @throws core::FatalError if a size is wrong.
  result_type prepare(std::initializer_list<const vector_type*> inputs, const vector_type* output) {
    assert(storage_ != nullptr && "a CellResidual was used before MemoryRegistry::connect");
    assert(!std::ranges::contains(inputs, output) && "a vector cannot be both input and output");
    const auto has_layout = [this](const vector_type* x) { return x->layout() == layout_; };
    if (!std::ranges::all_of(inputs, has_layout) || (output != nullptr && !has_layout(output))) {
      core::fatal("a residual was called with a vector that does not have the layout of the state");
    }
    require_size_of_space();
    std::apply([&](const auto&... stored) { (require_size_of_space(stored), ...); },
               storage_->auxiliary);
    return set_up();
  }

  /// Stops unless all spans of a call for a slab have the same size.
  ///
  /// @param nodes The number of times.
  /// @param sizes The numbers of vectors.
  /// @throws core::FatalError otherwise.
  static void require_size_of_slab(std::size_t nodes, std::initializer_list<std::size_t> sizes) {
    if (!std::ranges::all_of(sizes, [&](std::size_t size) { return size == nodes; })) {
      core::fatal("a slab needs one time and one of each vector for every node");
    }
  }

  /// Calls a function for each node of a slab, also after a failure, as other ranks may wait.
  ///
  /// @param nodes The number of nodes.
  /// @param function Called as `function(k)` with the number of the node.
  /// @return The first failure, or a success.
  static result_type for_each_node(std::size_t nodes, const auto& function) {
    result_type result = core::ok();
    for (std::size_t k = 0; k < nodes; ++k) {
      result = std::move(result).and_also([&] { return function(k); });
    }
    return result;
  }

  /// Creates the vectors for an auxiliary field.
  ///
  /// They are scratch memory, so a change of the size does not convert them. That is enough also
  /// for the results of a setup, which runs again then. Ranks share them like the state.
  ///
  /// @param registry Allocates them.
  /// @param field The declaration of the field.
  /// @return One vector, or one for each node of a slab. They have the same layout.
  template <class Name, class FieldSpace>
  [[nodiscard]] std::vector<vector_type>
  create_vectors(core::MemoryRegistry<B, C>& registry,
                 const AuxiliaryField<Name, FieldSpace>& field) const {
    const layout_type layout = [&] {
      if constexpr (std::same_as<FieldSpace, StateSpace>) {
        return layout_;
      } else {
        return layout_type(registry.create_layout(field.space->shape(), layout_.options()),
                           field.space->ghost_neighbors());
      }
    }();
    const int count = belongs_to_products<Name> ? slab_nodes_ : 1;
    std::vector<vector_type> vectors;
    vectors.reserve(static_cast<std::size_t>(count));
    for (int k = 0; k < count; ++k) {
      vectors.push_back(layout.template create_vector<value_type>(core::Lifetime::scratch));
    }
    return vectors;
  }

  /// Gives an auxiliary field the size and the neighbors of its space. Those on the space of the
  /// state share its layout.
  ///
  /// @param stored The field.
  template <class Name, class FieldSpace>
  void resize_vector(
      const detail::StoredField<AuxiliaryField<Name, FieldSpace>, vector_type>& stored) {
    if constexpr (!std::same_as<FieldSpace, StateSpace>) {
      const layout_type& layout = stored.vectors.front().layout();
      // Also if this rank has the right size, as another one may not. There is nothing to convert.
      registry_->resize(layout, stored.field.space->shape(),
                        []<class T>(std::span<const T> /*from*/, std::span<T> /*to*/) {});
      layout.replace_neighbors(stored.field.space->ghost_neighbors());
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
      if (!has_size_of(stored.vectors.front().layout(), space)) {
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
  /// @tparam ForProducts Whether to include those of the setup of products. Other steps could
  ///   otherwise replace what products still need.
  /// @param node The node of a slab, for fields that have values for each.
  /// @return A `std::tuple` of what `name_field` returns.
  template <bool ForProducts = false>
  [[nodiscard]] auto name_auxiliary_fields(std::size_t node = 0) {
    const auto name = [&]<class Field>(detail::StoredField<Field, vector_type>& stored) {
      using Name = Field::name;
      if constexpr (!belongs_to_products<Name>) {
        return std::tuple(name_field<Name>(stored.vectors.front(), map_of(stored.field)));
      } else if constexpr (ForProducts) {
        return std::tuple(name_field<Name>(stored.vectors[node], map_of(stored.field)));
      } else {
        return std::tuple();
      }
    };
    return std::apply([&](auto&... stored) { return std::tuple_cat(name(stored)...); },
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

  /// The same for a vector on the space of the state.
  ///
  /// @tparam Name Type of the name.
  /// @param vector The vector.
  /// @return What `run` takes in its list of fields.
  template <class Name, class Vector> [[nodiscard]] auto name_field(Vector& vector) const {
    return name_field<Name>(vector, space_->index_map());
  }

  /// Runs the setup of the method, unless that is done.
  ///
  /// The ranks agree on the result, so that they also agree on whether it has to run again.
  ///
  /// @return A success, or a failure on all ranks.
  result_type set_up() {
    if constexpr (detail::HasSteps<Physics, detail::SetupList>) {
      if (is_set_up_) return core::ok();
      result_type result = core::agree_on_failure(
          layout_.context(),
          run(detail::steps_of<detail::SetupList>(physics_, 0), storage_->setup_scratch,
              name_auxiliary_fields()));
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
  template <class... Steps, class StepScratches, class Fields>
  result_type run(const std::tuple<Steps...>& steps, StepScratches& scratch, const Fields& fields) {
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

  /// Sets all values of a vector that this rank owns, before the first step that writes it.
  ///
  /// It waits for the loops on the backend first. One of the program, or of an earlier step, may
  /// still use the old values.
  ///
  /// @param vector The vector.
  /// @param value The new value.
  // TODO: a GPU has to do this in its own memory.
  static void replace_values(vector_type& vector, value_type value) {
    vector.layout().context().backend().wait();
    std::ranges::fill(vector.owned_values(), value);
  }

  /// Runs a pass over the cells.
  ///
  /// @tparam IsFirst Whether it is the first of its list to write its result.
  /// @param pass The step.
  /// @param scratch The scratch memory of its kernel, if it needs any.
  /// @param fields All fields that it can use.
  /// @return Whether the kernel succeeded for all cells of this rank.
  template <bool IsFirst, core::Combine combine, class Kernel, class... Names, class Result,
            class StepScratch, class Fields>
  result_type run_step(const CellPass<combine, Kernel, Reads<Names...>, Result>& pass,
                       StepScratch& scratch, const Fields& fields) {
    const auto& result = detail::find_field<Result>(fields);
    if constexpr (IsFirst) {
      replace_values(*result.vector, core::neutral_value<value_type>(combine));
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
  template <bool IsFirst, class Function, class... Names, class Result, class StepScratch,
            class Fields>
  result_type run_step(const FieldOperation<Function, Reads<Names...>, Result>& operation,
                       StepScratch& /*scratch*/, const Fields& fields) {
    if constexpr (IsFirst && std::same_as<Result, field::Output>) {
      replace_values(*detail::find_field<Result>(fields).vector, value_type(0));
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
  int slab_nodes_;         ///< For how many nodes there are vectors for the setup of products.
  std::size_t prepared_nodes_ = 0; ///< The number of nodes in the last setup of products.
  bool can_multiply_ = false;      ///< Whether its steps ran, even if one of them failed.
};

} // namespace ansatz::phys

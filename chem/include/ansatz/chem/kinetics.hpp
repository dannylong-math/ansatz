/// @file
/// How fast reactions produce and consume each species at one point.
#pragma once

#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/concepts.hpp>
#include <ansatz/chem/equation.hpp>
#include <ansatz/chem/mechanism.hpp>
#include <ansatz/core/annotations.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace ansatz::chem {

/// What the rates of reactions are proportional to.
///
/// Both forms are equal for an ideal gas. In a dense gas, they have the same equilibrium, but
/// approach it at different speeds.
namespace mass_action {

/// Type of `concentration`.
struct Concentration {};
/// Type of `activity`.
struct Activity {};

/// Rates are proportional to the concentrations \f$\rho_i\f$ of the reactants.
inline constexpr Concentration concentration;

/// Rates are proportional to \f$\gamma_i \rho_i\f$ of the reactants, where
/// \f$\gamma_i = \exp(\mu_i^\mathrm{res} / (R T))\f$ comes from the interactions of the molecules.
/// This product is the fugacity divided by \f$R T\f$.
inline constexpr Activity activity;

} // namespace mass_action

/// How often each reaction happens, separately for both directions.
/// @tparam Real Type of the numbers. With `Simd`, each lane is a point of its own.
/// @tparam R Number of reactions.
template <core::Number Real, std::size_t R> struct ReactionRates {
  linalg::SmallVector<Real, R> forward; ///< From left to right [mol/(m^3 s)].
  linalg::SmallVector<Real, R> reverse; ///< From right to left [mol/(m^3 s)].
};

namespace detail {

// Calls f(integral_constant<0>), ..., f(integral_constant<Count - 1>).
template <std::size_t Count, class F>
[[clang::always_inline]] ANSATZ_FUNCTION void for_each_index(const F& f) {
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    (f(std::integral_constant<std::size_t, I>{}), ...);
  }(std::make_index_sequence<Count>());
}

// The species of an equation whose number is not 0, so that no code is left for the others.
struct Term {
  std::size_t species;
  int count;
};
template <std::size_t N> consteval std::size_t count_terms(const std::array<int, N>& counts) {
  std::size_t terms = 0;
  for (const int count : counts) terms += count != 0 ? 1 : 0;
  return terms;
}
template <std::size_t Terms, std::size_t N>
consteval std::array<Term, Terms> list_terms(const std::array<int, N>& counts) {
  std::array<Term, Terms> terms{};
  std::size_t next = 0;
  for (std::size_t i = 0; i < N; ++i) {
    if (counts[i] != 0) terms[next++] = {i, counts[i]};
  }
  return terms;
}
template <std::size_t N>
consteval std::array<int, N> net_counts(const Side<N>& reactants, const Side<N>& products) {
  std::array<int, N> net{};
  for (std::size_t i = 0; i < N; ++i) net[i] = products.counts[i] - reactants.counts[i];
  return net;
}

// The numbers of molecules in an equation. Each is a list of Term.
template <Equation equation> struct Terms {
  static constexpr auto net = net_counts(equation.reactants, equation.products);
  static constexpr auto reactants =
      list_terms<count_terms(equation.reactants.counts)>(equation.reactants.counts);
  static constexpr auto products =
      list_terms<count_terms(equation.products.counts)>(equation.products.counts);
  static constexpr auto changes = list_terms<count_terms(net)>(net);
};

// Product of rho_i^count.
template <const auto& terms, core::Number Real, std::size_t N>
[[clang::always_inline]] ANSATZ_FUNCTION Real
product_of_powers(const linalg::SmallVector<Real, N>& rho) {
  Real product = 1;
  for_each_index<terms.size()>([&](auto k) {
    for_each_index<std::size_t(terms[k].count)>([&](auto) { product *= rho[terms[k].species]; });
  });
  return product;
}

// Sum of count x_i.
template <const auto& terms, core::Number Real, std::size_t N>
[[clang::always_inline]] ANSATZ_FUNCTION Real weighted_sum(const linalg::SmallVector<Real, N>& x) {
  Real sum = 0;
  for_each_index<terms.size()>([&](auto k) { sum += Real(terms[k].count) * x[terms[k].species]; });
  return sum;
}

} // namespace detail

/// The rates of the reactions in a mechanism, for any equation of state.
///
/// ```cpp
/// const chem::Kinetics kinetics{mechanism};
/// const linalg::SmallVector<Real, 7> omega = kinetics.production_rates(gas, rho, T);
/// ```
///
/// A reaction \f$r\f$ with \f$\nu'_{ir}\f$ molecules of species \f$i\f$ on the left side of its
/// equation and \f$\nu''_{ir}\f$ on the right has these rates from left to right and back:
///
/// \f[ q_r^f = k_r(T) \prod_i \rho_i^{\nu'_{ir}}, \qquad
///     q_r^b = q_r^f \exp \frac{\sum_i (\nu''_{ir} - \nu'_{ir})\, \mu_i}{R T} \f]
///
/// With `M`, both are multiplied by `Reaction::third_body_concentration`, except after
/// `ChemicallyActivated`. This is so in both forms of `mass_action`: every positive factor of both
/// directions keeps the equilibrium.
///
/// \f$k_r\f$ can also depend on the concentration of `M`, as with `Lindemann` and `Troe`, or on the
/// pressure of the equation of state, as with `Plog`. Whatever it is, it belongs to both
/// directions.
///
/// So the reverse rates come from the chemical potentials \f$\mu_i\f$ of the equation of state, and
/// not from a table of equilibrium constants. Up to rounding, this holds for every one:
///
/// - All net rates vanish where the gas is in chemical equilibrium.
/// - No reaction consumes entropy: \f$-(q_r^f - q_r^b) \sum_i (\nu''_{ir} - \nu'_{ir})\, \mu_i \ge
///   0\f$.
///   For an absent species, \f$\mu_i\f$ stands for minus infinity here. `ansatz::eos` returns a
///   finite number instead, which can be too high at low temperatures.
///
/// **Both are lost with one-way reactions**, written with `>=`, for which \f$q_r^b = 0\f$. They go on
/// in chemical equilibrium and beyond, until a reactant is used up. So a gas can come to rest in
/// another state, and a one-way reaction that runs beyond its equilibrium consumes entropy.
///
/// The enthalpies and entropies of the species have to include their formation from the elements,
/// as those of `ansatz::eos::Nasa7` and `ansatz::eos::Nasa9` do. The data of the equation of state
/// also say to which pressure these entropies belong, usually 1 bar or 1 atm. There is no such
/// pressure in the kinetics itself.
///
/// The logarithm in \f$\mu_i\f$ is not calculated, but cancelled with the concentrations. So rates
/// and their derivatives are finite where species are absent, also for reactions that produce them.
///
/// @tparam ReactionList Type of the `Mechanism`.
/// @tparam Form Type of a constant in `mass_action`.
template <class ReactionList, class Form = mass_action::Concentration> class Kinetics {
public:
  /// Number of species.
  static constexpr std::size_t species_count = ReactionList::species_count;
  /// Number of reactions.
  static constexpr std::size_t reaction_count = ReactionList::reaction_count;

  /// Combines a mechanism with a form of the rates.
  /// @param mechanism The reactions, of which this object keeps a copy.
  /// @param form `mass_action::concentration` or `mass_action::activity`.
  explicit Kinetics(const ReactionList& mechanism, [[maybe_unused]] Form form = Form())
      : mechanism_(mechanism) {}

  /// How much of each species all reactions together produce.
  ///
  /// This cannot fail for a valid state, so there is no error code. Check the state before, with
  /// `ansatz::eos::EquationOfState::is_valid`. That rejects every negative concentration. The rates
  /// of small ones are finite: with one negative reactant, a reaction runs backwards.
  ///
  /// `ansatz::core::jvp` and `ansatz::core::jacobian` can differentiate it.
  ///
  /// @tparam Gas Type of the equation of state.
  /// @tparam Real Type of the numbers. With `Simd`, each lane is a point of its own.
  /// @param gas The equation of state, with the species in the same order, see `check_masses`.
  /// @param rho Molar concentration of each species. Some may be 0 [mol/m^3].
  /// @param T Temperature [K].
  /// @return Production of each species, negative if it is consumed [mol/(m^3 s)].
  /// @pre `T` is positive.
  template <ThermoModel Gas, core::Number Real>
    requires(Gas::component_count == species_count) &&
            (!ReactionList::needs_pressure || detail::HasPressure<Gas, Real>)
  [[nodiscard, clang::always_inline]] ANSATZ_FUNCTION linalg::SmallVector<Real, species_count>
  production_rates(const Gas& gas, const linalg::SmallVector<Real, species_count>& rho,
                   const std::type_identity_t<Real>& T) const {
    // Enzyme has to see that these are numbers, also for species that no reaction changes.
    const Real zero = core::detail::with_unknown_origin(Real(0));
    linalg::SmallVector<Real, species_count> production;
    for (std::size_t i = 0; i < species_count; ++i) production[i] = zero;
    for_each_reaction(gas, rho, T,
                      [&]<class Terms>(std::size_t /*r*/, Terms /*unused*/, const Real& forward,
                                       const Real& reverse) {
                        const Real net = forward - reverse;
                        detail::for_each_index<Terms::changes.size()>([&](auto k) {
                          constexpr detail::Term change = Terms::changes[k];
                          production[change.species] += Real(change.count) * net;
                        });
                      });
    return production;
  }

  /// How often each reaction happens in both directions, for example to find the important ones.
  /// The state is not checked, as in `production_rates`.
  ///
  /// @tparam Gas Type of the equation of state.
  /// @tparam Real Type of the numbers. With `Simd`, each lane is a point of its own.
  /// @param gas The equation of state, with the species in the same order, see `check_masses`.
  /// @param rho Molar concentration of each species. Some may be 0 [mol/m^3].
  /// @param T Temperature [K].
  /// @return Rates of the reactions, in the order of the mechanism.
  /// @pre `T` is positive.
  template <ThermoModel Gas, core::Number Real>
    requires(Gas::component_count == species_count) &&
            (!ReactionList::needs_pressure || detail::HasPressure<Gas, Real>)
  [[nodiscard, clang::always_inline]] ANSATZ_FUNCTION ReactionRates<Real, reaction_count>
  reaction_rates(const Gas& gas, const linalg::SmallVector<Real, species_count>& rho,
                 const std::type_identity_t<Real>& T) const {
    ReactionRates<Real, reaction_count> rates;
    for_each_reaction(gas, rho, T,
                      [&](std::size_t r, auto, const Real& forward, const Real& reverse) {
                        rates.forward[r] = forward;
                        rates.reverse[r] = reverse;
                      });
    return rates;
  }

  /// Derivatives of `production_rates` by the concentrations and the temperature.
  ///
  /// For an implicit step in which the temperature stays constant or is an unknown of its own. If
  /// it follows from the energy, use `jacobian_by_energy`.
  ///
  /// The state is not checked, as in `production_rates`. The derivatives are finite too where
  /// species are absent.
  ///
  /// With many species, it needs a large stack: more than 128 kB, but less than 256 kB, for 50
  /// species and 300 reactions in `double`, which matters for threads with small stacks and GPUs.
  ///
  /// @tparam Gas Type of the equation of state.
  /// @tparam Real Type of the numbers. With `Simd`, each lane is a point of its own.
  /// @param gas The equation of state, with the species in the same order, see `check_masses`.
  /// @param rho Molar concentration of each species. Some may be 0 [mol/m^3].
  /// @param T Temperature [K].
  /// @return One row for each species that is produced. Column `j` holds the derivatives by the
  ///   concentration of species `j` at constant temperature, in 1/s. The last column holds those by
  ///   the temperature at constant concentrations, in mol/(m^3 s K).
  /// @pre `T` is positive.
  // TODO(benchmarks): every column repeats all rates with their exponentials. A version written by
  // hand, with the product rule for the concentrations, was about 10 times as fast for 50 species.
  template <ThermoModel Gas, core::Number Real>
    requires(Gas::component_count == species_count) &&
            (!ReactionList::needs_pressure || detail::HasPressure<Gas, Real>)
  [[nodiscard]] ANSATZ_FUNCTION linalg::SmallMatrix<Real, species_count, species_count + 1>
  jacobian(const Gas& gas, const linalg::SmallVector<Real, species_count>& rho,
           const std::type_identity_t<Real>& T) const {
    linalg::SmallVector<Real, species_count + 1> state;
    for (std::size_t i = 0; i < species_count; ++i) state[i] = rho[i];
    state[species_count] = T;
    const auto rates = [&](const linalg::SmallVector<Real, species_count + 1>& x) {
      linalg::SmallVector<Real, species_count> amounts;
      for (std::size_t i = 0; i < species_count; ++i) amounts[i] = x[i];
      return production_rates(gas, amounts, x[species_count]);
    };
    const auto rows = core::jacobian(rates, state);
    // Number by number, as the constructor from an array does not compile for 45 species or more.
    linalg::SmallMatrix<Real, species_count, species_count + 1> matrix;
    for (std::size_t i = 0; i < species_count; ++i) {
      for (std::size_t j = 0; j <= species_count; ++j) matrix[i, j] = rows[i][j];
    }
    return matrix;
  }

  /// Derivatives of `production_rates` by the concentrations and the internal energy, from which
  /// the temperature follows.
  ///
  /// For an implicit step in which energy and volume stay constant, or with the energy as an
  /// unknown. The energy includes that of the formation of the species, so reactions do not change
  /// it, and the heat that they release is in these derivatives. It does not include the kinetic
  /// energy of a flow.
  ///
  /// This is `jacobian` with
  /// \f$dT = \left(de - \sum_j (\partial U / \partial \rho_j)_T \, d\rho_j\right) / c_v\f$, where
  /// \f$e\f$ is the energy, \f$U\f$ that of the gas as a function of concentrations and
  /// temperature, and \f$c_v\f$ its heat capacity per volume.
  ///
  /// The state is not checked, as in `production_rates`. The derivatives are finite too where
  /// species are absent. It needs as much stack as `jacobian`.
  ///
  /// @tparam Gas Type of the equation of state. It also has the property
  ///   `ansatz::eos::prop::heat_capacity_v`.
  /// @tparam Real Type of the numbers. With `Simd`, each lane is a point of its own.
  /// @param gas The equation of state, with the species in the same order, see `check_masses`.
  /// @param rho Molar concentration of each species. Some may be 0, but not all [mol/m^3].
  /// @param T Temperature, which `ansatz::eos::temperature_from_energy` finds [K].
  /// @return One row for each species that is produced. Column `j` holds the derivatives by the
  ///   concentration of species `j` at constant internal energy, in 1/s. The last column holds
  ///   those by the internal energy per volume at constant concentrations, in mol/(J s).
  /// @pre `T` is positive.
  template <ThermoModel Gas, core::Number Real>
    requires(Gas::component_count == species_count) &&
            (!ReactionList::needs_pressure || detail::HasPressure<Gas, Real>)
  [[nodiscard]] ANSATZ_FUNCTION linalg::SmallMatrix<Real, species_count, species_count + 1>
  jacobian_by_energy(const Gas& gas, const linalg::SmallVector<Real, species_count>& rho,
                     const std::type_identity_t<Real>& T) const {
    // The derivative of the energy by a concentration is mu - T dmu/dT. The logarithm in mu, which
    // is infinite for an absent species, adds nothing to it.
    const auto potentials = [&](const Real& at) {
      return linalg::SmallVector<Real, species_count>(
          gas.evaluate(eos::prop::chemical_potential_without_log, rho, at)
              .chemical_potential_without_log());
    };
    const auto [mu, mu_by_T] = core::jvp(potentials, T, Real(1));
    const Real T_by_energy =
        Real(1) / gas.evaluate(eos::prop::heat_capacity_v, rho, T).heat_capacity_v();

    auto matrix = jacobian(gas, rho, T);
    for (std::size_t i = 0; i < species_count; ++i) {
      const Real by_energy = matrix[i, species_count] * T_by_energy;
      for (std::size_t j = 0; j < species_count; ++j) {
        matrix[i, j] -= by_energy * (mu[j] - T * mu_by_T[j]);
      }
      matrix[i, species_count] = by_energy;
    }
    return matrix;
  }

private:
  static constexpr bool uses_activities = std::is_same_v<Form, mass_action::Activity>;
  static_assert(uses_activities || std::is_same_v<Form, mass_action::Concentration>);

  /// What the rates need from the equation of state.
  /// @return A sum of tags.
  static consteval auto wanted() {
    constexpr auto potentials = [] {
      if constexpr (uses_activities) {
        return eos::prop::chemical_potential_without_log + eos::prop::residual_chemical_potential;
      } else {
        return eos::prop::chemical_potential_without_log;
      }
    }();
    if constexpr (ReactionList::needs_pressure) {
      return potentials + eos::prop::pressure;
    } else {
      return potentials;
    }
  }

  /// What the rate constants depend on.
  /// @param fluid Properties of the fluid.
  /// @param T Temperature [K].
  /// @return `PressureConditions` if one depends on the pressure, else `RateConditions`.
  template <class Fluid, class Real>
  [[clang::always_inline]] ANSATZ_FUNCTION static auto
  conditions([[maybe_unused]] const Fluid& fluid, const Real& T) {
    const RateConditions<Real> at(T);
    if constexpr (ReactionList::needs_pressure) {
      return PressureConditions<Real>(at, fluid.pressure());
    } else {
      return at;
    }
  }

  /// Calculates the rates of each reaction, one after the other.
  /// @param gas The equation of state.
  /// @param rho Molar concentration of each species [mol/m^3].
  /// @param T Temperature [K].
  /// @param use Called as `use(r, detail::Terms<equation>{}, forward, reverse)`, with the place of
  ///   the reaction in the mechanism and its rates in mol/(m^3 s).
  template <class Gas, class Real, class Use>
  [[clang::always_inline]] ANSATZ_FUNCTION void
  for_each_reaction(const Gas& gas, const linalg::SmallVector<Real, species_count>& rho,
                    const Real& T, const Use& use) const {
    const auto fluid = gas.evaluate(wanted(), rho, T);
    const auto at = conditions(fluid, T);
    // Chemical potentials divided by R T: without the logarithms, and of the residual part.
    linalg::SmallVector<Real, species_count> potentials;
    linalg::SmallVector<Real, species_count> residuals;
    for (std::size_t i = 0; i < species_count; ++i) {
      potentials[i] = fluid.chemical_potential_without_log()[i] * at.inverse_RT;
      if constexpr (uses_activities) {
        residuals[i] = fluid.residual_chemical_potential()[i] * at.inverse_RT;
      }
    }

    detail::for_each_index<reaction_count>([&](auto r) {
      const auto& reaction = std::get<r>(mechanism_.reactions());
      constexpr auto equation = std::remove_cvref_t<decltype(reaction)>::equation;
      using Terms = detail::Terms<equation>;

      // Without the concentrations. One exponential for each direction, and none of a single
      // chemical potential, which could overflow.
      const Real colliders = colliders_of(reaction, rho);
      Real log_forward = log_rate_constant(reaction.rate(), at, colliders);
      if constexpr (uses_activities) {
        log_forward += detail::weighted_sum<Terms::reactants>(residuals);
      }

      Real forward = core::exp(log_forward) * detail::product_of_powers<Terms::reactants>(rho);
      Real reverse = 0;
      if constexpr (!equation.is_one_way) {
        const Real log_reverse = log_forward + detail::weighted_sum<Terms::changes>(potentials);
        reverse = core::exp(log_reverse) * detail::product_of_powers<Terms::products>(rho);
      }
      using Rate = std::remove_cvref_t<decltype(reaction.rate())>;
      if constexpr (equation.has_third_body && detail::multiplies_by_colliders<Rate>) {
        forward *= colliders;
        reverse *= colliders;
      }
      use(r, Terms{}, forward, reverse);
    });
  }

  /// The concentration of `M` in a reaction.
  /// @param reaction The reaction.
  /// @param rho Molar concentration of each species [mol/m^3].
  /// @return Its concentration, or 0 if the reaction has no `M` [mol/m^3].
  template <class ReactionType, class Real>
  [[clang::always_inline]] ANSATZ_FUNCTION static Real
  colliders_of(const ReactionType& reaction, const linalg::SmallVector<Real, species_count>& rho) {
    if constexpr (ReactionType::equation.has_third_body) {
      return reaction.third_body_concentration(rho);
    } else {
      return 0;
    }
  }

  /// Gives a rate constant what it depends on.
  /// @param rate The rate constant.
  /// @param at What `conditions` returned.
  /// @param colliders Concentration of `M` [mol/m^3].
  /// @return Its logarithm, in m^3, mol and s [-].
  template <class Rate, class Conditions, class Real>
  [[clang::always_inline]] ANSATZ_FUNCTION static Real
  log_rate_constant(const Rate& rate, const Conditions& at,
                    [[maybe_unused]] const Real& colliders) {
    [[maybe_unused]] const RateConditions<Real>& without_pressure = at;
    if constexpr (detail::NeedsColliders<Rate>) {
      return rate.log_rate_constant(without_pressure, colliders);
    } else if constexpr (detail::NeedsPressure<Rate>) {
      return rate.log_rate_constant(at);
    } else {
      return rate.log_rate_constant(without_pressure);
    }
  }

  ReactionList mechanism_; ///< The reactions.
};

} // namespace ansatz::chem

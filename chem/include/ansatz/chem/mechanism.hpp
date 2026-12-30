/// @file
/// Reactions with their rate constants, and lists of them.
#pragma once

#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/equation.hpp>
#include <ansatz/core/annotations.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <string>
#include <tuple>

namespace ansatz::chem {

/// How well a species counts as `M` in a reaction, written `{H2O, 6}`.
/// @tparam N Number of species.
template <std::size_t N> struct Efficiency {
  std::size_t species; ///< Its place among the concentrations.
  double value;        ///< Its efficiency; 1 is that of most species [-].

  /// The efficiency of one species.
  /// @param efficiency Its efficiency, not negative [-].
  template <std::size_t Index>
  constexpr Efficiency(const Species<Index, N>& /*species*/, double efficiency)
      : species(Index), value(efficiency) {}
};

namespace detail {

// Their names tell what to do, as compilers print them if an equation does not fit to its rate.
template <Equation equation, class Rate>
concept WriteMInParentheses = equation.is_falloff || !NeedsColliders<Rate>;
template <Equation equation, class Rate>
concept WriteMWithoutParentheses = !equation.is_falloff || NeedsColliders<Rate>;
template <Equation equation, class Rate>
concept NotationFits =
    WriteMInParentheses<equation, Rate> && WriteMWithoutParentheses<equation, Rate>;

} // namespace detail

/// An equation together with its rate constant. `reaction` creates it.
/// @tparam equation_ The equation, known at compile time.
/// @tparam Rate Type of the rate constant, such as `Arrhenius`.
template <Equation equation_, RateModel Rate>
  requires detail::NotationFits<equation_, Rate>
class Reaction {
public:
  /// Its equation.
  static constexpr auto equation = equation_;
  /// Number of species.
  static constexpr std::size_t species_count = equation.species_count;
  /// Whether its rate constant depends on the pressure.
  static constexpr bool needs_pressure = detail::NeedsPressure<Rate>;

  /// Combines the parts.
  /// @param rate The rate constant of the reaction from left to right.
  /// @param efficiencies Those that are not 1, if the equation has an `M`.
  /// @throws core::FatalError If an efficiency is negative or not finite, or there is no `M`.
  explicit Reaction(const Rate& rate,
                    std::initializer_list<Efficiency<species_count>> efficiencies = {})
      : rate_(rate) {
    efficiencies_.fill(1);
    for (const auto& [species, value] : efficiencies) {
      if (species >= efficiencies_.size()) core::fatal("only a reaction with M has efficiencies");
      if (!(value >= 0) || !std::isfinite(value)) {
        core::fatal("the efficiency of species " + std::to_string(species) +
                    " has to be 0 or positive");
      }
      efficiencies_[species] = value;
    }
  }

  /// The rate constant of the reaction from left to right.
  /// @return The rate constant.
  [[nodiscard]] ANSATZ_FUNCTION const Rate& rate() const { return rate_; }

  /// The concentration of `M`: that of all species, each multiplied by its efficiency.
  /// @tparam Real Type of the numbers.
  /// @param rho Molar concentration of each species [mol/m^3].
  /// @return Their weighted sum [mol/m^3].
  template <core::Number Real>
    requires(equation_.has_third_body)
  [[nodiscard]] ANSATZ_FUNCTION Real
  third_body_concentration(const linalg::SmallVector<Real, species_count>& rho) const {
    Real sum = 0;
    for (std::size_t i = 0; i < species_count; ++i) sum += Real(efficiencies_[i]) * rho[i];
    return sum;
  }

private:
  Rate rate_; ///< From left to right.
  /// Of each species as `M`. Empty without `M`, as kernels copy this object [-].
  std::array<double, equation_.has_third_body ? species_count : 0> efficiencies_;
};

/// @name Reactions
/// A reaction from its equation and its rate constant.
/// @{

/// A reaction in which all species count equally as `M`, if it has one.
///
/// ```cpp
/// chem::reaction<H + O2 <=> OH + O>(chem::Arrhenius({.A = 2.6e8, .Ea = 70291}))
/// ```
///
/// @tparam equation The equation, made of names from `species`. It has to end with `(+M)` if the
///   rate constant depends on the concentration of `M`, as that of `Lindemann`, and only then.
/// @param rate The rate constant of the reaction from left to right.
/// @return The reaction, for a `Mechanism`.
template <Equation equation, RateModel Rate>
  requires detail::NotationFits<equation, Rate>
auto reaction(const Rate& rate) {
  return Reaction<equation, Rate>(rate);
}

/// A reaction in which some species are better or worse than others as `M`.
///
/// ```cpp
/// chem::reaction<2 * H + M <=> H2 + M>(chem::Arrhenius({.A = 6.4e5, .b = -1}),
///                                      {{H2, 2}, {H2O, 6}})
/// ```
///
/// @tparam equation The equation, which has to contain `M`, in parentheses as above.
/// @param rate The rate constant of the reaction from left to right.
/// @param efficiencies Species and their efficiencies. That of all others is 1.
/// @return The reaction, for a `Mechanism`.
/// @throws core::FatalError If an efficiency is negative or not finite.
template <Equation equation, RateModel Rate>
  requires(equation.has_third_body) && detail::NotationFits<equation, Rate>
auto reaction(const Rate& rate,
              std::initializer_list<Efficiency<equation.species_count>> efficiencies) {
  return Reaction<equation, Rate>(rate, efficiencies);
}

/// @}

/// The reactions between the species of a gas.
///
/// ```cpp
/// const auto [H2, O2, OH, H, O] = chem::species<5>();
///
/// const chem::Mechanism mechanism{
///     chem::reaction<H + O2 <=> OH + O>(chem::Arrhenius({.A = 2.6e8, .Ea = 70291})),
///     chem::reaction<O + H2 <=> OH + H>(chem::Arrhenius({.A = 1.8e4, .b = 1, .Ea = 37238})),
/// };
/// ```
///
/// `Kinetics` calculates their rates. A mechanism does not know what its species are made of, so it
/// does not check whether an equation has the same atoms on both sides.
///
/// @tparam First Type of the first reaction.
/// @tparam Others Types of the others.
template <class First, class... Others>
  requires((First::species_count == Others::species_count) && ...)
class Mechanism {
public:
  /// Number of species.
  static constexpr std::size_t species_count = First::species_count;
  /// Number of reactions.
  static constexpr std::size_t reaction_count = 1 + sizeof...(Others);
  /// Whether a rate constant depends on the pressure.
  static constexpr bool needs_pressure = (First::needs_pressure || ... || Others::needs_pressure);

  /// Takes over the reactions.
  /// @param first The first one.
  /// @param others The others.
  explicit Mechanism(const First& first, const Others&... others) : reactions_(first, others...) {}

  /// All reactions.
  /// @return A tuple of them, in their order.
  [[nodiscard]] ANSATZ_FUNCTION const std::tuple<First, Others...>& reactions() const {
    return reactions_;
  }

private:
  std::tuple<First, Others...> reactions_; ///< In their order.
};

} // namespace ansatz::chem

/// @file
/// Rate constants of reactions that need a collision, but not always the same number of them.
#pragma once

#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/core/annotations.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/gas_constant.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace ansatz::chem {

namespace detail {

// Both limits of a rate constant that depends on the concentration of the colliders.
class FalloffLimits {
public:
  FalloffLimits(const ArrheniusData& low, const ArrheniusData& high) : low_(low), high_(high) {}

  template <core::Number Real> struct Values {
    Real log_low;          // logarithm of k_0, in m^3, mol and s
    Real reduced_pressure; // P_r = k_0 [M] / k_inf, 0 for a negative concentration
  };

  template <core::Number Real>
  ANSATZ_FUNCTION Values<Real> at(const RateConditions<Real>& conditions,
                                  const Real& colliders) const {
    const Real log_low = low_.log_rate_constant(conditions);
    const Real ratio = core::exp(log_low - high_.log_rate_constant(conditions));
    return {log_low, core::select(colliders < 0, Real(0), colliders * ratio)};
  }

private:
  Arrhenius low_;
  Arrhenius high_;
};

} // namespace detail

/// The numbers of `Lindemann`. Both limits have to be set.
struct LindemannData {
  /// Limit of the rate constant at low pressure, divided by the concentration of `M`. The unit of
  /// its `A` counts one molecule more than that of `high`, see `Lindemann`.
  ArrheniusData low;
  ArrheniusData high; ///< Limit of the rate constant at high pressure.
};

/// Rate constant after Lindemann, between a limit at low and one at high pressure.
///
/// ```cpp
/// chem::reaction<H + OH (+M) <=> H2O (+M)>(
///     chem::Lindemann({.low = {.A = 2.2e10, .b = -2}, .high = {.A = 1e8}}), {{H2O, 6}})
/// ```
///
/// Write the equation with `(+M)`, as tables do. If they name a species instead, as in `(+H2O)`,
/// give all others the efficiency 0. The rate constant is
///
/// \f[ k = \frac{k_0 [M]}{1 + P_r}, \qquad P_r = \frac{k_0 [M]}{k_\infty} \f]
///
/// with the limits \f$k_0\f$ and \f$k_\infty\f$ after `Arrhenius`, and the concentration
/// \f$[M]\f$ from `Reaction::third_body_concentration`. So the rate is 0 without any `M`. The
/// pressure itself plays no role, not in a dense gas either: only the concentration does.
///
/// `M` counts as a molecule for the unit of `low`, but not for that of `high`. So the factors of
/// `A` differ if a table uses cm^3, mol and s:
///
/// | Left side | `A` of `low` | `A` of `high` |
/// | --- | --- | --- |
/// | `H2O2 (+M)` | 1e-6 | 1 |
/// | `H + OH (+M)` | 1e-12 | 1e-6 |
///
/// Activation energies have the factors of `Arrhenius` in both.
///
/// The ratio \f$k_0 / k_\infty\f$ in m^3/mol has to fit into the type of number.
class Lindemann {
public:
  /// Prepares the constants.
  /// @param data The numbers of the formula.
  /// @throws core::FatalError If `Arrhenius` does not accept one of the limits.
  explicit Lindemann(const LindemannData& data) : limits_(data.low, data.high) {}

  /// Natural logarithm of the rate constant divided by the concentration of `M`, by which
  /// `Kinetics` multiplies. It is finite without any `M`.
  /// @tparam Real Type of the numbers.
  /// @param at Temperature.
  /// @param colliders Concentration of `M`. A negative one counts as 0 here [mol/m^3].
  /// @return Logarithm of the constant in m^3, mol and s [-].
  template <core::Number Real>
  [[nodiscard]] ANSATZ_FUNCTION Real log_rate_constant(const RateConditions<Real>& at,
                                                       const Real& colliders) const {
    const auto [log_low, reduced_pressure] = limits_.at(at, colliders);
    return log_low - core::log(1 + reduced_pressure);
  }

private:
  detail::FalloffLimits limits_; ///< At low and at high pressure.
};

/// The numbers of `Troe`, in the order of most tables. All but `T2` have to be set.
struct TroeData {
  /// Limit of the rate constant at low pressure, divided by the concentration of `M`. The unit of
  /// its `A` counts one molecule more than that of `high`, see `Lindemann`.
  ArrheniusData low;
  ArrheniusData high; ///< Limit of the rate constant at high pressure.
  /// Weight of the term with `T1`; that with `T3` has the weight `1 - a` [-].
  double a = std::numeric_limits<double>::quiet_NaN();
  /// Temperature \f$T_3\f$, also written \f$T^{***}\f$. 0 leaves out its term [K].
  double T3 = std::numeric_limits<double>::quiet_NaN();
  /// Temperature \f$T_1\f$, also written \f$T^*\f$. 0 leaves out its term [K].
  double T1 = std::numeric_limits<double>::quiet_NaN();
  /// Temperature \f$T_2\f$, also written \f$T^{**}\f$. Without it, its term is left out. 0 is
  /// not accepted, as programs disagree whether the term is then 1 or left out [K].
  std::optional<double> T2 = std::nullopt;
};

/// Rate constant after Troe: that of `Lindemann`, multiplied by a factor that makes it smaller
/// between both limits.
///
/// ```cpp
/// const chem::Troe rate({.low = {.A = 2.3e6, .b = -0.9, .Ea = -7113},
///                        .high = {.A = 7.4e7, .b = -0.37},
///                        .a = 0.7346, .T3 = 94, .T1 = 1756, .T2 = 5182});
/// chem::reaction<2 * OH (+M) <=> H2O2 (+M)>(rate, {{H2, 2}, {H2O, 6}})
/// ```
///
/// With \f$k_0\f$, \f$k_\infty\f$ and \f$P_r\f$ of `Lindemann`, the rate constant is
///
/// \f[ k = \frac{k_0 [M]}{1 + P_r} F, \qquad
///     \log_{10} F = \frac{\log_{10} F_c}{1 + \left(\frac{x}{n - 0.14\, x}\right)^2} \f]
/// \f[ F_c = (1 - a) \exp(-T / T_3) + a \exp(-T / T_1) + \exp(-T_2 / T) \f]
/// \f[ x = \log_{10} P_r - 0.4 - 0.67 \log_{10} F_c, \qquad n = 0.75 - 1.27 \log_{10} F_c \f]
///
/// By this formula, \f$F\f$ is not quite 1 far away from the middle, but \f$F_c^{0.02}\f$: about
/// 0.98 for \f$F_c = 0.3\f$.
///
/// Inside the logarithms, \f$P_r\f$ and \f$F_c\f$ count as at least 1e-30, or 1e-18 in `float`. So
/// the rate and its derivatives are finite without any `M`. The slope of \f$F\f$ by the
/// concentration of `M` is infinite there, but the rate has the factor \f$[M]\f$, and so a finite
/// slope.
class Troe {
public:
  /// Prepares the constants.
  /// @param data The numbers of the formula.
  /// @throws core::FatalError If `Arrhenius` does not accept one of the limits, or another number
  ///   is not finite, or `T2` is 0.
  explicit Troe(const TroeData& data)
      : limits_(data.low, data.high), a_(data.a), rate_3_(reciprocal(data.T3)),
        rate_1_(reciprocal(data.T1)), has_T2_(data.T2.has_value() ? 1 : 0),
        E2_(limited(data.T2.value_or(0)) * eos::gas_constant) {
    if (!std::isfinite(data.a) || !std::isfinite(data.T3) || !std::isfinite(data.T1) ||
        !std::isfinite(data.T2.value_or(0))) {
      core::fatal("the numbers a, T3, T1 and T2 of a rate constant after Troe have to be finite");
    }
    if (data.T2 == 0) {
      core::fatal("T2 = 0 is ambiguous in a rate constant after Troe: leave T2 out for no term "
                  "with it, or write 1e-9 for a term of 1");
    }
  }

  /// Natural logarithm of the rate constant divided by the concentration of `M`, by which
  /// `Kinetics` multiplies. It is finite without any `M`.
  /// @tparam Real Type of the numbers.
  /// @param at Temperature.
  /// @param colliders Concentration of `M`. A negative one counts as 0 here [mol/m^3].
  /// @return Logarithm of the constant in m^3, mol and s [-].
  template <core::Number Real>
  [[nodiscard]] ANSATZ_FUNCTION Real log_rate_constant(const RateConditions<Real>& at,
                                                       const Real& colliders) const {
    const auto [log_low, reduced_pressure] = limits_.at(at, colliders);
    const Real smallest = Real(detail::smallest_in_log<Real>);
    const Real center = Real(1 - a_) * core::exp(-at.T * Real(rate_3_)) +
                        Real(a_) * core::exp(-at.T * Real(rate_1_)) +
                        Real(has_T2_) * core::exp(-Real(E2_) * at.inverse_RT);
    const Real log_center = core::log(core::max(center, smallest));
    // The formula has logarithms to the base 10.
    const Real base_10 = Real(0.43429448190325182765);
    const Real x = base_10 * core::log(core::max(reduced_pressure, smallest)) - Real(0.4) -
                   Real(0.67) * base_10 * log_center;
    const Real n = Real(0.75) - Real(1.27) * base_10 * log_center - Real(0.14) * x;
    // Not divided by n alone, which is 0 at a high pressure.
    const Real weight = n * n / (n * n + x * x);
    return log_low + weight * log_center - core::log(1 + reduced_pressure);
  }

private:
  // To what float can hold, as derivatives are not finite otherwise. Tables have numbers such as
  // 1e-30 and 1e99 to turn a term off or to make it constant.
  static double limited(double x) { return std::clamp(x, -1e30, 1e30); }

  // Of a temperature. A term exp(-T / 0) has to vanish.
  static double reciprocal(double temperature) {
    return temperature == 0 ? 1e30 : limited(1 / temperature);
  }

  detail::FalloffLimits limits_; ///< At low and at high pressure.
  double a_;                     ///< Weight of the term with `rate_1_` [-].
  double rate_3_;                ///< Reciprocal of `T3` [1/K].
  double rate_1_;                ///< Reciprocal of `T1` [1/K].
  double has_T2_;                ///< Weight of the term with `E2_`, 1 or 0 [-].
  double E2_;                    ///< Gas constant times `T2` [J/mol].
};

/// Rate constant of a chemically activated reaction, which collisions slow down.
///
/// Two molecules form an excited one. It either falls apart into the products, or a collision
/// takes its energy away before:
///
/// ```cpp
/// chem::reaction<CH3 + OH (+M) <=> CH2OH + H (+M)>(chem::ChemicallyActivated(chem::Lindemann(
///     {.low = {.A = 1.6e4}, .high = {.A = 2.5e7, .Ea = 5000}})))
/// ```
///
/// The rate constant is that of `Falloff` divided by the concentration of `M`, so
/// \f$k = k_0 F / (1 + P_r)\f$. It is \f$k_0\f$ without any `M`, and falls to
/// \f$k_\infty / [M]\f$ at high pressure. Tables write it with `(+M)`, too, but `M` does not count
/// for the unit of `low` here, and `high` has that with one molecule less. For two molecules on the
/// left side in cm^3, mol and s, multiply `A` of `low` by 1e-6, and that of `high` by 1.
///
/// With `Troe`, the slope of \f$F\f$ by the concentration of `M` is infinite where there is no `M`.
/// Derivatives leave it out there, and so are finite.
///
/// @tparam Falloff Type of the rate constant between both limits, `Lindemann` or `Troe`.
template <class Falloff>
  requires detail::NeedsColliders<Falloff>
class ChemicallyActivated {
public:
  /// `Kinetics` does not multiply by the concentration of `M`.
  static constexpr bool multiply_by_colliders = false;

  /// Takes over the rate constant between both limits.
  /// @param falloff The rate constant.
  explicit ChemicallyActivated(const Falloff& falloff) : falloff_(falloff) {}

  /// Natural logarithm of the rate constant.
  /// @tparam Real Type of the numbers.
  /// @param at Temperature.
  /// @param colliders Concentration of `M`. A negative one counts as 0 here [mol/m^3].
  /// @return Logarithm of the constant in m^3, mol and s [-].
  template <core::Number Real>
  [[nodiscard]] ANSATZ_FUNCTION Real log_rate_constant(const RateConditions<Real>& at,
                                                       const Real& colliders) const {
    return falloff_.log_rate_constant(at, colliders);
  }

private:
  Falloff falloff_; ///< Between both limits.
};

} // namespace ansatz::chem

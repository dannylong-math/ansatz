/// @file
/// Rate constants of reactions that need a collision, but not always the same number of them.
#pragma once

#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/core/annotations.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>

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

} // namespace ansatz::chem

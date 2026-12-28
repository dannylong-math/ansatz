/// @file
/// Rate constants: what the kinetics needs from them, and the formula of Arrhenius.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/gas_constant.hpp>

#include <cmath>
#include <concepts>
#include <limits>

namespace ansatz::chem {

/// What rate constants depend on at one point. It is calculated once for all reactions.
/// @tparam Real Type of the numbers.
template <core::Number Real> struct RateConditions {
  Real T;          ///< Temperature [K].
  Real log_T;      ///< Natural logarithm of the temperature in K [-].
  Real inverse_RT; ///< Reciprocal of gas constant times temperature [mol/J].

  /// Calculates the numbers above.
  /// @param temperature Temperature [K].
  /// @pre `temperature` is positive.
  ANSATZ_FUNCTION explicit RateConditions(const Real& temperature)
      : T(temperature), log_T(core::log(temperature)),
        inverse_RT(1 / (Real(eos::gas_constant) * temperature)) {}
};

namespace detail {

// What is inside a logarithm counts as at least this, so that derivatives are finite at 0.
template <core::Number Real>
inline constexpr double smallest_in_log =
    std::same_as<decltype(core::reduce(Real(0))), float> ? 1e-18 : 1e-30;

} // namespace detail

/// What rate constants that also depend on the pressure need. It is only calculated for mechanisms
/// with such a constant.
/// @tparam Real Type of the numbers.
template <core::Number Real> struct PressureConditions : RateConditions<Real> {
  Real log_p; ///< Natural logarithm of the pressure in Pa, very low if that is not positive [-].

  /// Adds the pressure.
  /// @param at Temperature.
  /// @param p Pressure [Pa].
  ANSATZ_FUNCTION PressureConditions(const RateConditions<Real>& at, const Real& p)
      : RateConditions<Real>(at),
        log_p(core::log(core::max(p, Real(detail::smallest_in_log<Real>)))) {}
};

namespace detail {

template <class Rate, class Real>
concept HasLogRateConstant = requires(const Rate& rate, const RateConditions<Real>& at) {
  { rate.log_rate_constant(at) } -> std::same_as<Real>;
};

template <class Rate, class Real>
concept HasPressureRateConstant = requires(const Rate& rate, const PressureConditions<Real>& at) {
  { rate.log_rate_constant(at) } -> std::same_as<Real>;
};

template <class Rate, class Real>
concept HasCollisionRateConstant =
    requires(const Rate& rate, const RateConditions<Real>& at, const Real& colliders) {
      { rate.log_rate_constant(at, colliders) } -> std::same_as<Real>;
    };

// A rate constant that depends on the concentration of M.
template <class Rate>
concept NeedsColliders =
    HasCollisionRateConstant<Rate, double> && HasCollisionRateConstant<Rate, core::Simd<double>>;

// Whether the rates of a reaction with M are multiplied by its concentration.
template <class Rate> inline constexpr bool multiplies_by_colliders = true;
template <class Rate>
  requires requires { Rate::multiply_by_colliders; }
inline constexpr bool multiplies_by_colliders<Rate> = Rate::multiply_by_colliders;

// A rate constant that depends on the pressure. All others can be called like it, too.
template <class Rate>
concept NeedsPressure =
    HasPressureRateConstant<Rate, double> && HasPressureRateConstant<Rate, core::Simd<double>> &&
    !HasLogRateConstant<Rate, double>;

} // namespace detail

/// How the rate constant of a reaction depends on the conditions.
///
/// `log_rate_constant(at)` is the natural logarithm of the forward rate constant, which is in
/// m^3, mol and s. It is a template over the type of number:
///
/// ```cpp
/// template <core::Number Real>
/// ANSATZ_FUNCTION Real log_rate_constant(const chem::RateConditions<Real>& at) const;
/// ```
///
/// If the constant depends on the concentration of `M`, as after `Lindemann` and `Troe`, the
/// function takes that too, in mol/m^3. It then returns the logarithm of the constant divided by
/// this concentration, as the rates of a reaction with `M` are multiplied by it. A class with
/// `static constexpr bool multiply_by_colliders = false`, such as `ChemicallyActivated`, turns that
/// off:
///
/// ```cpp
/// template <core::Number Real>
/// ANSATZ_FUNCTION Real log_rate_constant(const chem::RateConditions<Real>& at,
///                                        const Real& colliders) const;
/// ```
///
/// If it depends on the pressure, as `Plog` does, the function takes `PressureConditions` instead
/// of `RateConditions`.
///
/// It is a logarithm because the constant of the reverse reaction then costs one sum and one
/// exponential, and cannot overflow on the way, not even in `float`. The constant itself has to fit
/// into the type of number: in `float`, it has to be below 3e38.
///
/// @tparam Rate Type of the rate constant.
template <class Rate>
concept RateModel = (detail::HasLogRateConstant<Rate, double> &&
                     detail::HasLogRateConstant<Rate, core::Simd<double>>) ||
                    detail::NeedsColliders<Rate> || detail::NeedsPressure<Rate>;

/// The three numbers of the formula of Arrhenius, with their usual names. `A` has to be set.
struct ArrheniusData {
  /// Factor in front, in m^3, mol, s and K. See `Arrhenius` for numbers in other units.
  double A = std::numeric_limits<double>::quiet_NaN();
  double b = 0;  ///< Exponent of the temperature in K [-].
  double Ea = 0; ///< Activation energy [J/mol].
};

/// Rate constant after Arrhenius, \f$k = A\, T^b \exp(-E_a / (R T))\f$.
///
/// ```cpp
/// const chem::Arrhenius rate({.A = 2.6e8, .b = 0, .Ea = 70291});
/// ```
///
/// Its unit is 1/s for one molecule on the left side of the equation, m^3/(mol s) for two and
/// m^6/(mol^2 s) for three, where `M` counts as one. Tables often use centimeters and calories.
/// Multiply their numbers by these factors:
///
/// | Number in the table | Factor |
/// | --- | --- |
/// | `A` with cm^3, mol and s, one molecule on the left | 1 |
/// | The same with two molecules, `M` included | 1e-6 |
/// | The same with three | 1e-12 |
/// | `Ea` in cal/mol | 4.184 |
/// | `Ea` in kcal/mol | 4184 |
/// | `Ea / R` in K | 8.314462618 |
class Arrhenius {
public:
  /// Prepares the constants.
  /// @param data The numbers of the formula.
  /// @throws core::FatalError If a number is not finite, or `A` not positive.
  explicit Arrhenius(const ArrheniusData& data)
      : log_A_(std::log(data.A)), b_(data.b), Ea_(data.Ea) {
    if (!(data.A > 0) || !std::isfinite(data.A)) {
      core::fatal("the factor A of a rate constant has to be positive");
    }
    if (!std::isfinite(b_) || !std::isfinite(Ea_)) {
      core::fatal("the exponent b and the activation energy Ea have to be finite");
    }
  }

  /// Natural logarithm of the rate constant.
  /// @tparam Real Type of the numbers.
  /// @param at Temperature.
  /// @return Logarithm of the constant in m^3, mol and s [-].
  template <core::Number Real>
  [[nodiscard]] ANSATZ_FUNCTION Real log_rate_constant(const RateConditions<Real>& at) const {
    return Real(log_A_) + Real(b_) * at.log_T - Real(Ea_) * at.inverse_RT;
  }

private:
  double log_A_; ///< Logarithm of the factor in front, in m^3, mol, s and K [-].
  double b_;     ///< Exponent of the temperature [-].
  double Ea_;    ///< Activation energy [J/mol].
};

} // namespace ansatz::chem

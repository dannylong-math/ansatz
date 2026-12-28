/// @file
/// Rate constants from tables with one row for each pressure.
#pragma once

#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/core/annotations.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace ansatz::chem {

/// One row in the table of a `Plog`, with its numbers in the usual order. `p` and `A` have to be
/// set.
struct PlogRow {
  /// Pressure. Tables often use atm, which is 101325 Pa [Pa].
  double p = std::numeric_limits<double>::quiet_NaN();
  /// Factor in front, in m^3, mol, s and K. See `Arrhenius` for numbers in other units.
  double A = std::numeric_limits<double>::quiet_NaN();
  double b = 0;  ///< Exponent of the temperature in K [-].
  double Ea = 0; ///< Activation energy [J/mol].
};

/// Rate constant from a table of constants after `Arrhenius` at several pressures, known as PLOG.
///
/// ```cpp
/// chem::reaction<O + H2 <=> OH + H>(chem::Plog({
///     {.p = 1e4, .A = 1.8e3, .b = 1.0, .Ea = 30000},
///     {.p = 1e5, .A = 1.8e4, .b = 1.0, .Ea = 37000},
///     {.p = 1e6, .A = 2.5e5, .b = 0.8, .Ea = 42000},
/// }))
/// ```
///
/// Write the equation without `M`, as the constants contain the effect of collisions.
///
/// Between two pressures, the logarithm of the constant is linear in the logarithm of the pressure:
///
/// \f[ \ln k = \ln k_j + (\ln k_{j+1} - \ln k_j) \frac{\ln p - \ln p_j}{\ln p_{j+1} - \ln p_j} \f]
///
/// - Below the lowest pressure and above the highest one, the constant is that of the nearest row.
///   So it does not depend on the pressure there.
/// - The constants of rows with the same pressure are added.
/// - At a pressure of the table, the slope of the constant jumps. Its derivative is that towards
///   higher pressures.
///
/// `Kinetics` takes the pressure from the equation of state. In a dense gas, this is the pressure
/// of the real gas, not that of an ideal gas with the same concentrations. A real fluid can also
/// have a negative pressure, for which the first row counts.
///
/// @tparam N Number of rows.
template <std::size_t N> class Plog {
public:
  /// Prepares the constants.
  /// @param rows The table, with rising pressures. Several rows may have the same one.
  /// @throws core::FatalError If a pressure is not positive and finite, or lower than the one
  ///   before, or if `Arrhenius` does not accept a row.
  explicit Plog(const PlogRow (&rows)[N]) : Plog(rows, std::make_index_sequence<N>()) {
    for (std::size_t row = 0; row < N; ++row) {
      const double p = rows[row].p;
      if (!(p > 0) || !std::isfinite(p)) {
        core::fatal("the pressures of a rate constant have to be positive and finite");
      }
      if (row == 0 || p > rows[row - 1].p) {
        first_row_[levels_] = row;
        log_p_[levels_] = std::log(p);
        ++levels_;
      } else if (p < rows[row - 1].p) {
        core::fatal("the pressures of a rate constant have to be in rising order");
      }
    }
    first_row_[levels_] = N;
  }

  /// Natural logarithm of the rate constant.
  /// @tparam Real Type of the numbers.
  /// @param at Temperature and pressure.
  /// @return Logarithm of the constant in m^3, mol and s [-].
  template <core::Number Real>
  [[nodiscard]] ANSATZ_FUNCTION Real log_rate_constant(const PressureConditions<Real>& at) const {
    // Adds up what each interval between two pressures contributes, as lanes can be in different
    // ones.
    Real below = at_level(0, at);
    Real log_k = below;
    for (std::size_t level = 1; level < levels_; ++level) {
      const Real start = Real(log_p_[level - 1]);
      const Real end = Real(log_p_[level]);
      const Real inside =
          core::select(at.log_p < start, Real(0), (at.log_p - start) / (end - start));
      const Real passed = core::select(at.log_p >= end, Real(1), inside);
      const Real above = at_level(level, at);
      log_k += passed * (above - below);
      below = above;
    }
    return log_k;
  }

private:
  template <std::size_t... Row>
  Plog(const PlogRow (&rows)[N], std::index_sequence<Row...> /*rows*/)
      : rates_{Arrhenius({.A = rows[Row].A, .b = rows[Row].b, .Ea = rows[Row].Ea})...} {}

  /// The constant at one of the pressures.
  /// @param level Which one, counted without repetitions.
  /// @param at Temperature.
  /// @return Logarithm of the sum of its constants in m^3, mol and s [-].
  template <class Real>
  ANSATZ_FUNCTION Real at_level(std::size_t level, const RateConditions<Real>& at) const {
    const std::size_t first = first_row_[level];
    const std::size_t end = first_row_[level + 1];
    Real log_sum = rates_[first].log_rate_constant(at);
    for (std::size_t row = first + 1; row < end; ++row) {
      // Relative to the larger one, as the constants themselves may be too small for float.
      const Real log_k = rates_[row].log_rate_constant(at);
      const Real larger = core::select(log_k > log_sum, log_k, log_sum);
      const Real smaller = core::select(log_k > log_sum, log_sum, log_k);
      log_sum = larger + core::log(1 + core::exp(smaller - larger));
    }
    return log_sum;
  }

  std::array<Arrhenius, N> rates_;             ///< Of each row.
  std::array<double, N> log_p_{};              ///< Logarithm of each different pressure in Pa [-].
  std::array<std::size_t, N + 1> first_row_{}; ///< Of each different pressure, and then `N`.
  std::size_t levels_ = 0;                     ///< Number of different pressures.
};

} // namespace ansatz::chem

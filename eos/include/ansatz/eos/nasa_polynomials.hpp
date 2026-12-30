/// @file
/// What the ideal gases with NASA polynomials have in common.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/eos/mixing.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>

namespace ansatz::eos::detail {

// Data of one species. The coefficients of each range are those of the class Nasa9.
template <std::size_t Ranges> struct NasaSpecies {
  double molar_mass;
  double reference_pressure;
  std::array<double, Ranges + 1> temperatures;
  std::array<std::array<double, 9>, Ranges> coefficients;
};

// Ideal gas whose heat capacities are polynomials, others in each range of temperatures. The terms
// 1 / T^2 and 1 / T of a heat capacity only count if HasInverse is set.
template <std::size_t N, std::size_t Ranges, bool HasInverse> class NasaPolynomials {
public:
  explicit NasaPolynomials(const std::array<NasaSpecies<Ranges>, N>& species) {
    for (std::size_t i = 0; i < N; ++i) {
      const NasaSpecies<Ranges>& s = species[i];
      check(i, s);
      molar_masses_[i] = s.molar_mass;
      lower_ = std::max(lower_, s.temperatures.front());
      upper_ = std::min(upper_, s.temperatures.back());
      for (std::size_t range = 0; range < Ranges; ++range) {
        if (range > 0) boundaries_[range - 1][i] = s.temperatures[range];
        const auto factors = energy_factors(s.coefficients[range], s.reference_pressure);
        for (std::size_t k = 0; k < terms; ++k) factors_[range][i][k] = factors[k];
      }
    }
    if (!(lower_ < upper_)) core::fatal("the ranges of all species have to overlap");
  }

  ANSATZ_FUNCTION const linalg::SmallVector<double, N>& molar_masses() const {
    return molar_masses_;
  }

  template <core::Number Real>
  ANSATZ_FUNCTION Real helmholtz_density(const linalg::SmallVector<Real, N>& rho, Real T) const {
    // TODO(benchmarks): if the ranges of all species meet at the same temperatures, one choice for
    // each term is enough, instead of one for each species.
    linalg::SmallVector<Real, terms> sums;
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t k = 0; k < terms; ++k) {
        Real factor = Real(factors_[0][i][k]);
        for (std::size_t range = 1; range < Ranges; ++range) {
          factor = core::select(T > Real(boundaries_[range - 1][i]), Real(factors_[range][i][k]),
                                factor);
        }
        sums[k] += rho[i] * factor;
      }
    }
    const Real log_T = core::log(T);
    const Real powers = sums[3] + T * (sums[4] + T * (sums[5] + T * sums[6]));
    Real energy = sums[0] + T * (sums[1] * (1 - log_T) + sums[2] + T * powers +
                                 Real(gas_constant) * mixing(rho));
    if constexpr (HasInverse) energy += sums[7] * log_T + sums[8] / T;
    return energy;
  }

  template <core::Number Real> ANSATZ_FUNCTION auto is_valid(const Real& T) const {
    return T >= Real(lower_) && T <= Real(upper_);
  }

private:
  // The energy per mole is the sum of these terms, each with a factor:
  // 1, T (1 - ln T), T, T^2, T^3, T^4, T^5, ln T, 1 / T.
  static constexpr std::size_t terms = HasInverse ? 9 : 7;
  using Factors = std::array<double, terms>;

  // From h - T s - R T, where the entropy is that at a concentration of 1 mol/m^3.
  static std::array<double, 9> energy_factors(const std::array<double, 9>& a,
                                              double reference_pressure) {
    std::array<double, 9> factors{a[1] + a[7],
                                  a[2] - 1,
                                  -a[8] - std::log(reference_pressure / gas_constant),
                                  -a[3] / 2,
                                  -a[4] / 6,
                                  -a[5] / 12,
                                  -a[6] / 20,
                                  a[1],
                                  -a[0] / 2};
    for (double& factor : factors) factor *= gas_constant;
    return factors;
  }

  static double reduced_heat_capacity(const std::array<double, 9>& a, double T) {
    return (a[0] / T + a[1]) / T + a[2] + T * (a[3] + T * (a[4] + T * (a[5] + T * a[6])));
  }

  static void check(std::size_t i, const NasaSpecies<Ranges>& s) {
    const auto require = [i](bool condition, const char* message) {
      if (!condition) core::fatal("species " + std::to_string(i) + ": " + message);
    };
    const auto positive = [](double x) { return std::isfinite(x) && x > 0; };
    require(positive(s.molar_mass), "the molar mass has to be positive");
    require(positive(s.reference_pressure), "the reference pressure has to be positive");
    require(positive(s.temperatures[0]), "the temperatures have to be positive");
    for (std::size_t range = 0; range < Ranges; ++range) {
      const double lower = s.temperatures[range];
      const double upper = s.temperatures[range + 1];
      require(std::isfinite(upper) && lower < upper, "each temperature has to be above the last");
      const auto& a = s.coefficients[range];
      require(std::ranges::all_of(a, [](double x) { return std::isfinite(x); }),
              "the coefficients have to be finite");
      require(reduced_heat_capacity(a, lower) > 1 && reduced_heat_capacity(a, upper) > 1,
              "the heat capacity at constant pressure has to be larger than the gas constant");
    }
  }

  linalg::SmallVector<double, N> molar_masses_; // [kg/mol]
  // Where all species have data [K].
  double lower_ = 0;
  double upper_ = std::numeric_limits<double>::infinity();
  // Where the ranges of each species meet [K]. The boundary belongs to the lower one.
  std::array<std::array<double, N>, Ranges - 1> boundaries_{};
  std::array<std::array<Factors, N>, Ranges> factors_{}; // [J/mol], over powers of K
};

} // namespace ansatz::eos::detail

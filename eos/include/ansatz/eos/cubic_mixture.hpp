/// @file
/// What the cubic equations of state have in common: how molecules in a mixture take up room and
/// attract each other.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <cmath>
#include <cstddef>
#include <string>

namespace ansatz::eos::detail {

inline void check_critical_point(std::size_t species, double temperature, double pressure) {
  const auto require = [species](double x, const char* name) {
    if (std::isfinite(x) && x > 0) return;
    core::fatal("species " + std::to_string(species) + ": the critical " + name +
                " has to be positive");
  };
  require(temperature, "temperature");
  require(pressure, "pressure");
}

// Covolumes b_i and attractions a_ij = (1 - k_ij) sqrt(a_i a_j), where k_ij stands for the mean of
// k_ij and k_ji.
template <std::size_t N> class CubicMixture {
public:
  CubicMixture(const linalg::SmallVector<double, N>& covolumes, // [m^3/mol]
               const linalg::SmallVector<double, N>& attractions, // a_i [J m^3/mol^2]
               const linalg::SmallMatrix<double, N, N>& corrections) // k_ij
      : covolumes_(covolumes) {
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t j = 0; j < N; ++j) {
        if (!std::isfinite(corrections[i, j])) {
          core::fatal("the correction for species " + std::to_string(i) + " and " +
                      std::to_string(j) + " has to be finite");
        }
      }
      for (std::size_t j = 0; j <= i; ++j) {
        const double both = 2 - corrections[i, j] - corrections[j, i];
        const double terms = i == j ? 0.5 : 1; // how often the pair is in the sum
        attractions_[i, j] = terms * both * std::sqrt(attractions[i] * attractions[j]);
      }
    }
  }

  // Sum of b_i rho_i, the share of the volume that the molecules take up.
  template <core::Number Real>
  ANSATZ_FUNCTION Real filled(const linalg::SmallVector<Real, N>& rho) const {
    Real sum = 0;
    for (std::size_t i = 0; i < N; ++i) sum += Real(covolumes_[i]) * rho[i];
    return sum;
  }

  // Sum of a_ij x_i x_j over all i and j.
  template <core::Number Real>
  ANSATZ_FUNCTION Real attraction(const linalg::SmallVector<Real, N>& x) const {
    Real sum = 0;
    for (std::size_t i = 0; i < N; ++i) {
      Real row = 0;
      for (std::size_t j = 0; j <= i; ++j) row += Real(attractions_[i, j]) * x[j];
      sum += x[i] * row;
    }
    return sum;
  }

private:
  linalg::SmallVector<double, N> covolumes_;
  linalg::SmallMatrix<double, N, N> attractions_; // a_ii, a_ij + a_ji below them, and 0 above
};

} // namespace ansatz::eos::detail

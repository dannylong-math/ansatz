/// @file
/// The part of an ideal gas's energy that comes from the amounts of its species.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <concepts>
#include <cstddef>

namespace ansatz::eos::detail {

// Concentrations count as at least this inside a logarithm, so that an absent species has finite
// derivatives. Its square is not 0, as second derivatives of the logarithm divide by it.
template <core::Number Real>
inline constexpr double smallest_concentration =
    std::same_as<decltype(core::reduce(Real(0))), float> ? 1e-18 : 1e-30;

// Sum of rho_i ln(rho_i), which times R T is a part of the energy of every ideal gas.
template <core::Number Real, std::size_t N>
ANSATZ_FUNCTION Real mixing(const linalg::SmallVector<Real, N>& rho) {
  Real sum = 0;
  for (std::size_t i = 0; i < N; ++i) {
    sum += rho[i] * core::log(core::max(rho[i], Real(smallest_concentration<Real>)));
  }
  return sum;
}

} // namespace ansatz::eos::detail

// A residual part for tests, with interactions between molecules.
#pragma once

#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cstddef>

namespace property_checks {

namespace core = ansatz::core;
namespace eos = ansatz::eos;
using ansatz::linalg::SmallVector;

// Molecules that take up room, and attract each other less when it is warmer. The energy is
// -c R T ln(1 - B) - A g(T), with c the sum of all rho_i, B that of b_i rho_i, A the square of that
// of a_i rho_i, and g = 1 - T / 1000 + (T / 2000)^2.
struct Interactions {
  static constexpr std::size_t component_count = 3;
  static constexpr std::array a{1.0, 0.8, 1.5};
  static constexpr std::array b{4e-4, 5e-4, 1e-3};

  template <core::Number Real>
  Real helmholtz_density(const SmallVector<Real, 3>& rho, Real T) const {
    Real c = 0;
    Real filled = 0;
    Real attraction = 0;
    for (std::size_t i = 0; i < 3; ++i) {
      c += rho[i];
      filled += Real(b[i]) * rho[i];
      attraction += Real(a[i]) * rho[i];
    }
    const Real g = 1 - T / 1000 + T * T / 4000000;
    return -c * Real(eos::gas_constant) * T * core::log(1 - filled) - attraction * attraction * g;
  }
};

}  // namespace property_checks

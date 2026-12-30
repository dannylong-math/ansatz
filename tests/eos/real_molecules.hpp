// Data of molecules that attract each other, for tests of cubic equations of state.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cmath>
#include <cstddef>

#include "property_checks.hpp"

namespace real_molecules {

using ansatz::linalg::SmallMatrix;
using ansatz::linalg::SmallVector;

struct Molecule {
  double critical_temperature;  // [K]
  double critical_pressure;     // [Pa]
  double acentric_factor;       // [-]
};
inline constexpr Molecule methane{190.564, 4.5992e6, 0.011};
inline constexpr Molecule nitrogen{126.192, 3.3958e6, 0.0372};
inline constexpr Molecule oxygen{154.581, 5.043e6, 0.0222};
inline constexpr Molecule carbon_dioxide{304.1282, 7.3773e6, 0.22394};
inline constexpr Molecule heavy{650, 1.5e6, 0.6};  // made up, as a long chain

// The species of fugacity_reference.hpp as real molecules, and corrections for their pairs. Not
// symmetric, as only the mean of both numbers of a pair counts.
inline constexpr std::array mixture{nitrogen, oxygen, carbon_dioxide};
inline constexpr SmallMatrix<double, 3, 3> pairs(
    {{0, 0.05, -0.02}, {0.01, 0, 0.12}, {0.04, 0.1, 0}});

// The residual Helmholtz energy at a state, as a fraction of c R T.
template <std::size_t N>
struct ReducedEnergy {
  double T;                   // [K]
  std::array<double, N> rho;  // [mol/m^3]
  double energy;              // [-]
};

// Compares the energy of a model with known ones, for one type of number.
template <class Real, class Model, std::size_t N, std::size_t States>
void expect_energies(const Model& model, const std::array<ReducedEnergy<N>, States>& states) {
  using namespace boost::ut;
  for (const auto& state : states) {
    SmallVector<Real, N> rho;
    double c = 0;
    for (std::size_t i = 0; i < N; ++i) {
      rho[i] = Real(state.rho[i]);
      c += state.rho[i];
    }
    const Real energy = model.helmholtz_density(rho, Real(state.T));
    // That of a thin gas is a logarithm of a number near 1.
    const double rounding = property_checks::is_single<Real> ? 5e-7 : 1e-15;
    const double tolerance = rounding * (1 + 10 * std::abs(state.energy));
    for (int lane = 0; lane < property_checks::lanes<Real>; ++lane) {
      const double got =
          property_checks::lane_of(energy, lane) / (c * ansatz::eos::gas_constant * state.T);
      expect(approx(got, state.energy, tolerance)) << "T=" << state.T << "c=" << c;
    }
  }
}

}  // namespace real_molecules

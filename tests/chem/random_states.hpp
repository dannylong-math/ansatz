// Random states of the gases in hydrogen.hpp, also in chemical equilibrium.
#pragma once

#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>

#include "hydrogen.hpp"

namespace random_states {

using ansatz::linalg::SmallVector;
using hydrogen::H;
using hydrogen::H2;
using hydrogen::H2O;
using hydrogen::N2;
using hydrogen::O;
using hydrogen::O2;
using hydrogen::OH;

struct State {
  SmallVector<double, 7> rho;  // [mol/m^3]
  double T;                    // [K]
};

class Generator {
 public:
  // Any state from 300 to 5000 K. Amounts differ by many powers of ten, and some species are absent
  // if that is allowed. The densest states fill three quarters of the space of a gas after van der
  // Waals.
  State any(bool absent = true) {
    State state{.rho = {}, .T = between(300, 5000)};
    double total = 0;
    for (std::size_t i = 0; i < 7; ++i) {
      state.rho[i] = std::pow(10.0, between(-9, 0));
      if (absent && between(0, 1) < 0.2) { state.rho[i] = 0; }
      total += state.rho[i];
    }
    const double wanted = std::pow(10.0, between(0, 4.3));  // all covolumes are below 3.9e-5
    for (std::size_t i = 0; i < 7; ++i) { state.rho[i] *= wanted / (total + 1e-9); }
    return state;
  }

  // A state in equilibrium. It has given amounts of O2, H2O and N2. All others follow from the
  // condition that the chemical potentials of a molecule are those of its atoms, added up. It
  // knows neither reactions nor rates, and uses only the whole chemical potentials.
  template <class Gas>
  State in_equilibrium(const Gas& gas) {
    State state{.rho = {}, .T = between(1200, 3500)};
    const double scale = std::pow(10.0, between(0, 3.5));
    for (std::size_t i = 0; i < 7; ++i) { state.rho[i] = 1e-3; }
    state.rho[O2.index] = scale * between(0.1, 1);
    state.rho[H2O.index] = scale * between(0.1, 1);
    state.rho[N2.index] = scale * between(0.1, 2);
    const double RT = ansatz::eos::gas_constant * state.T;
    for (int iteration = 0; iteration < 200; ++iteration) {
      const auto mu = gas.evaluate(ansatz::eos::prop::chemical_potential, state.rho, state.T)
                          .chemical_potential();
      const double atom_O = mu[O2.index] / 2;
      const double atom_H = (mu[H2O.index] - atom_O) / 2;
      double change = 0;
      const auto update = [&](std::size_t i, double wanted) {
        const double step = (wanted - mu[i]) / RT;
        state.rho[i] *= std::exp(step);
        change += std::abs(step);
      };
      update(H2.index, 2 * atom_H);
      update(OH.index, atom_O + atom_H);
      update(H.index, atom_H);
      update(O.index, atom_O);
      if (change < 1e-13) { break; }
    }
    return state;
  }

 private:
  double between(double lower, double upper) {
    return lower + (upper - lower) * static_cast<double>(random_()) / 4294967296.0;
  }

  std::mt19937 random_;  // the same numbers in every run
};

}  // namespace random_states

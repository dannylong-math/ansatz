// Fluids for tests that hold for every equation of state. A test takes them as types:
//
//   "..."_test = []<class Fluid>() { ... } | fluids::all{};
//
// To test another equation of state, describe a fluid like those below and add it to `all`:
//
//   gas()             its equation of state
//   concentrations    some states, of which all have a positive heat capacity in the range
//   range             where to look for temperatures, the upper one over 11 times the lower one, as
//                     tests take differences close to the bounds
#pragma once

#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/eos/nasa_7.hpp>
#include <ansatz/eos/nasa_9.hpp>
#include <ansatz/eos/temperature_from_energy.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cstddef>
#include <tuple>

#include "cubic_fluids.hpp"
#include "fugacity_reference.hpp"
#include "interactions.hpp"
#include "nasa_7_reference.hpp"
#include "nasa_9_reference.hpp"
#include "real_molecules.hpp"

namespace fluids {

namespace core = ansatz::core;
namespace eos = ansatz::eos;
using ansatz::linalg::SmallVector;

// A gas of molecules that vibrate when it is hot, so that its heat capacity rises with the
// temperature: that of a harmonic oscillator comes on top of a constant one.
struct Vibrating {
  static constexpr std::size_t component_count = 2;
  static constexpr std::array vibration_temperatures{3390.0, 2270.0};  // [K]

  eos::ConstantHeatCapacity<2> rigid{std::array{fugacity_reference::species[0],
                                                fugacity_reference::species[1]}};

  SmallVector<double, 2> molar_masses() const { return rigid.molar_masses(); }

  template <core::Number Real>
  Real helmholtz_density(const SmallVector<Real, 2>& rho, Real T) const {
    Real energy = rigid.helmholtz_density(rho, T);
    for (std::size_t i = 0; i < 2; ++i) {
      const Real oscillator = core::log(1 - core::exp(-Real(vibration_temperatures[i]) / T));
      energy += rho[i] * Real(eos::gas_constant) * T * oscillator;
    }
    return energy;
  }
};

inline constexpr eos::TemperatureRange wide_range{.lower = 100, .upper = 5000};

// One species with a constant heat capacity.
struct OneSpecies {
  static constexpr eos::TemperatureRange range = wide_range;
  static auto gas() {
    return eos::EquationOfState{eos::ConstantHeatCapacity{std::array{
        eos::ConstantHeatCapacitySpecies{.molar_mass = 0.029, .heat_capacity = 29.1}}}};
  }
  static constexpr std::array<SmallVector<double, 1>, 2> concentrations{
      SmallVector<double, 1>{40}, SmallVector<double, 1>{0.3}};
};

// Several species with constant heat capacities. Some are absent.
struct Mixture {
  static constexpr eos::TemperatureRange range = wide_range;
  static auto gas() {
    return eos::EquationOfState{eos::ConstantHeatCapacity{fugacity_reference::species}};
  }
  static constexpr std::array<SmallVector<double, 3>, 4> concentrations{
      {{30, 8, 2}, {0, 5, 0}, {1, 0, 700}, {1e-25, 40, 1e-3}}};
};

// The same species with a residual part.
struct RealMixture {
  static constexpr eos::TemperatureRange range = wide_range;
  static auto gas() {
    return eos::EquationOfState{eos::ConstantHeatCapacity{fugacity_reference::species},
                                property_checks::Interactions{}};
  }
  static constexpr auto concentrations = Mixture::concentrations;
};

// A heat capacity that depends on the temperature.
struct VibratingMixture {
  static constexpr eos::TemperatureRange range = wide_range;
  static auto gas() { return eos::EquationOfState{Vibrating{}}; }
  static constexpr std::array<SmallVector<double, 2>, 3> concentrations{
      {{30, 8}, {0, 5}, {600, 1e-3}}};
};

// Mixtures of real molecules, above the temperatures where they could become liquid.
struct VanDerWaalsMixture {
  static constexpr eos::TemperatureRange range{.lower = 300, .upper = 4500};
  static auto gas() {
    return cubic_fluids::van_der_waals(real_molecules::mixture, real_molecules::pairs);
  }
  static constexpr std::array<SmallVector<double, 3>, 4> concentrations{
      {{3000, 1500, 2500}, {0, 500, 0}, {7000, 0, 100}, {1e-25, 40, 1e-3}}};
};

struct PengRobinsonMixture {
  static constexpr eos::TemperatureRange range = VanDerWaalsMixture::range;
  static auto gas() {
    return cubic_fluids::peng_robinson(real_molecules::mixture, real_molecules::pairs);
  }
  static constexpr auto concentrations = VanDerWaalsMixture::concentrations;
};

// Heat capacities from tables, with another formula above 1000 K, or 1478 K for the last species.
struct Nasa7Mixture {
  static constexpr eos::TemperatureRange range{.lower = 300, .upper = 3500};
  static auto gas() { return eos::EquationOfState{eos::Nasa7{nasa_7_reference::species}}; }
  static constexpr auto concentrations = Mixture::concentrations;
};

// The same up to 20000 K, with other formulas above 1000 and 6000 K.
struct Nasa9Mixture {
  static constexpr eos::TemperatureRange range{.lower = 200, .upper = 20000};
  static auto gas() { return eos::EquationOfState{eos::Nasa9{nasa_9_reference::species}}; }
  static constexpr auto concentrations = Mixture::concentrations;
};

using all = std::tuple<OneSpecies, Mixture, RealMixture, VibratingMixture, VanDerWaalsMixture,
                       PengRobinsonMixture, Nasa7Mixture, Nasa9Mixture>;

}  // namespace fluids

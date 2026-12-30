// Fluids of one species with different equations of state, for tests of flows. A test takes them as
// types from `all`.
#pragma once

#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/nasa_7.hpp>
#include <ansatz/eos/temperature_from_energy.hpp>
#include <ansatz/phys/pure_fluid.hpp>

#include <array>
#include <tuple>

#include "../eos/cubic_fluids.hpp"
#include "../eos/nasa_7_reference.hpp"
#include "../eos/real_molecules.hpp"

namespace pure_fluids {

namespace eos = ansatz::eos;

inline constexpr eos::TemperatureRange range{.lower = 220, .upper = 3000};

struct IdealGas {
  static constexpr double concentration = 40;  // [mol/m^3]
  static auto gas() {
    return eos::EquationOfState{eos::ConstantHeatCapacity{std::array{
        eos::ConstantHeatCapacitySpecies{.molar_mass = 0.029, .heat_capacity = 29.1}}}};
  }
};

// Its heat capacity rises with the temperature.
struct Nitrogen {
  static constexpr double concentration = 40;
  static auto gas() {
    return eos::EquationOfState{eos::Nasa7{std::array{nasa_7_reference::species[0]}}};
  }
};

// So dense that the attraction between the molecules lowers the pressure by a third.
struct VanDerWaals {
  static constexpr double concentration = 3000;
  static auto gas() { return cubic_fluids::van_der_waals(real_molecules::carbon_dioxide); }
};
struct PengRobinson {
  static constexpr double concentration = 3000;
  static auto gas() { return cubic_fluids::peng_robinson(real_molecules::carbon_dioxide); }
};

using all = std::tuple<IdealGas, Nitrogen, VanDerWaals, PengRobinson>;

}  // namespace pure_fluids

// Rate constants and rates of the reactions in pressure_dependent.hpp, calculated with other
// programs.
//
// A program that writes out the formulas in 50 digits with mpmath gave the numbers. Cantera 3.2.0
// gives the same ones for an ideal gas to 1e-13.
#pragma once

#include <array>

namespace pressure_dependent_reference {

// The rate constant k, which includes the concentration of M, from the low to the high limit.
struct Falloff {
  double T;          // [K]
  double colliders;  // [mol/m^3]
  double lindemann;  // m^3/(mol s)
};
inline constexpr std::array falloff{
    Falloff{300, 1e-6, 0.24444444040284987},    Falloff{300, 0.1, 24404.095210663537},
    Falloff{300, 10, 2097627.0602737675},       Falloff{300, 1000, 13941330.27433941},
    Falloff{300, 1e5, 14775595.685095811},      Falloff{300, 1e10, 14784532.197690324},
    Falloff{1000, 1e-6, 0.021999999959171618},  Falloff{1000, 0.1, 2199.5917919346125},
    Falloff{1000, 10, 215991.55198259294},      Falloff{1000, 1000, 7703524.792166548},
    Falloff{1000, 1e5, 11790964.075850077},     Falloff{1000, 1e10, 11854497.967629148},
    Falloff{3000, 1e-6, 2.4444444437711542e-3}, Falloff{3000, 0.1, 244.43771172743338},
    Falloff{3000, 10, 24377.300359493565},      Falloff{3000, 1000, 1916554.5616363557},
    Falloff{3000, 1e5, 8563869.2301426053},     Falloff{3000, 1e10, 8874785.4473823386},
};

struct State {
  double T;                   // [K]
  std::array<double, 7> rho;  // [mol/m^3]
  // Rates of each reaction [mol/(m^3 s)].
  std::array<double, 1> forward;
  std::array<double, 1> reverse;
};

// An ideal gas at different pressures. There is no H2O in the second state.
inline constexpr std::array ideal{
    State{.T = 300,
          .rho = {5, 3, 2, 0.1, 0.05, 0.02, 20},
          .forward = {29502.32555813069},
          .reverse = {7.0809218969629064e-73}},
    State{.T = 1100,
          .rho = {0.8, 0.4, 0, 0.01, 0.003, 0.002, 1.5},
          .forward = {1.4746249043594695},
          .reverse = {0}},
    State{.T = 1500,
          .rho = {90, 40, 60, 2, 0.5, 0.3, 300},
          .forward = {4496834.7691677752},
          .reverse = {0.022608578645038832}},
    State{.T = 2800,
          .rho = {0.01, 0.02, 0.1, 0.03, 0.01, 0.02, 0.5},
          .forward = {1.0014161048986346},
          .reverse = {2.9500360199014895}},
};

// A dense gas after van der Waals, in the form of concentrations. Its pressure is 8.15057e+7 Pa,
// and that of an ideal gas with the same concentrations 7.02032e+7 Pa.
inline constexpr State dense{.T = 1500,
                             .rho = {900, 500, 1200, 20, 5, 4, 3000},
                             .forward = {978748039.00780031},
                             .reverse = {0.70698996221985221}};

}  // namespace pressure_dependent_reference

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
  double lindemann;  // m^3/(mol s), of the first reaction
  double troe_3;     // of the second, with three parameters
  double troe_4;     // of the third, with four
};
inline constexpr std::array falloff{
    Falloff{300, 1e-6, 0.24444444040284987, 2.0599464956048779e-3, 5.7299413081767405e-4},
    Falloff{300, 0.1, 24404.095210663537, 197.01375736070588, 55.752219713575159},
    Falloff{300, 10, 2097627.0602737675, 17586.624833955075, 5272.218505630287},
    Falloff{300, 1000, 13941330.27433941, 435927.44450640753, 258922.89033924398},
    Falloff{300, 1e5, 14775595.685095811, 1100663.3652035543, 928461.34213167358},
    Falloff{300, 1e10, 14784532.197690324, 1190007.6865094364, 1047701.3813518726},
    Falloff{1000, 1e-6, 0.021999999959171618, 5.9612132327851921e-4, 6.2558847638658225e-4},
    Falloff{1000, 0.1, 2199.5917919346125, 55.018386418258976, 58.594324944480055},
    Falloff{1000, 10, 215991.55198259294, 4793.9618511315373, 5205.8094362118596},
    Falloff{1000, 1000, 7703524.792166548, 221445.63896777732, 233572.0335051907},
    Falloff{1000, 1e5, 11790964.075850077, 1491501.9428262859, 1280020.5607314862},
    Falloff{1000, 1e10, 11854497.967629148, 2342577.9468969544, 1761035.5132641604},
    Falloff{3000, 1e-6, 2.4444444437711542e-3, 1.7578800754862695e-4, 4.0011984875713577e-4},
    Falloff{3000, 0.1, 244.43771172743338, 14.019165963040074, 36.329584913771108},
    Falloff{3000, 10, 24377.300359493565, 1014.831868424149, 3104.0192597875754},
    Falloff{3000, 1000, 1916554.5616363557, 39350.891652117802, 148029.74004610653},
    Falloff{3000, 1e5, 8563869.2301426053, 612156.31032625874, 1245410.4210649635},
    Falloff{3000, 1e10, 8874785.4473823386, 2916459.0146505902, 2362435.8535736026},
};

struct State {
  double T;                   // [K]
  std::array<double, 7> rho;  // [mol/m^3]
  // Rates of each reaction [mol/(m^3 s)].
  std::array<double, 3> forward;
  std::array<double, 3> reverse;
};

// An ideal gas at different pressures. There is no H2O in the second state.
inline constexpr std::array ideal{
    State{.T = 300,
          .rho = {5, 3, 2, 0.1, 0.05, 0.02, 20},
          .forward = {29502.32555813069, 171.40669956865144, 1.0865555902484011},
          .reverse = {7.0809218969629064e-73, 2.423155476409985e-64, 3.9537159756106398e-67}},
    State{.T = 1100,
          .rho = {0.8, 0.4, 0, 0.01, 0.003, 0.002, 1.5},
          .forward = {1.4746249043594695, 0.014263155633641456, 0},
          .reverse = {0, 9.280097961584102e-12, 0}},
    State{.T = 1500,
          .rho = {90, 40, 60, 2, 0.5, 0.3, 300},
          .forward = {4496834.7691677752, 31627.975289200254, 3283.329611679401},
          .reverse = {0.022608578645038832, 0.028353582346723041, 7.9904037423390186e-5}},
    State{.T = 2800,
          .rho = {0.01, 0.02, 0.1, 0.03, 0.01, 0.02, 0.5},
          .forward = {1.0014161048986346, 0.01646036506651773, 7.4730056037100159e-3},
          .reverse = {2.9500360199014895, 0.047491839145437904, 0.018554575393706547}},
};

// A dense gas after van der Waals, in the form of concentrations. Its pressure is 8.15057e+7 Pa,
// and that of an ideal gas with the same concentrations 7.02032e+7 Pa.
inline constexpr State dense{
    .T = 1500,
    .rho = {900, 500, 1200, 20, 5, 4, 3000},
    .forward = {978748039.00780031, 13148603.837400555, 4105255.4058372428},
    .reverse = {0.70698996221985221, 0.94638924974407768, 5.363691247802257e-3}};

}  // namespace pressure_dependent_reference

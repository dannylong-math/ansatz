// The code shown in website/src/content/docs/guides/eos.mdx, between the markers //! [tag].

#include <boost/ut.hpp>
#include <ansatz/core/math.hpp>

#include <cmath>
#include <tuple>
//! [air]
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>

#include <array>

namespace core = ansatz::core;
namespace eos = ansatz::eos;
namespace linalg = ansatz::linalg;

// Nitrogen and oxygen near room temperature.
auto cold_air() {
  return eos::EquationOfState{eos::ConstantHeatCapacity{std::array{
      eos::ConstantHeatCapacitySpecies{.molar_mass = 0.0280134, .heat_capacity = 29.124},
      eos::ConstantHeatCapacitySpecies{.molar_mass = 0.0319988, .heat_capacity = 29.378}}}};
}
//! [air]

//! [properties]
namespace prop = eos::prop;

// What flows through a surface each second, per area: momentum and energy of a gas with the
// velocity v [m/s] across it.
template <class Gas, class Real>
std::array<Real, 2> flux(const Gas& gas, const linalg::SmallVector<Real, 2>& rho, Real T, Real v) {
  const auto fluid = gas.evaluate(prop::pressure + prop::enthalpy, rho, T);
  Real density = 0;  // [kg/m^3]
  for (std::size_t i = 0; i < 2; ++i) density += rho[i] * Real(gas.molar_masses()[i]);
  return {density * v * v + fluid.pressure(), v * (fluid.enthalpy() + density * v * v / 2)};
}
//! [properties]

//! [nasa]
#include <ansatz/eos/nasa_9.hpp>

auto hot_nitrogen() {
  return eos::EquationOfState{eos::Nasa9{std::array{eos::Nasa9Species<2>{
      .molar_mass = 0.0280134,
      .temperatures = {200, 1000, 6000},
      .coefficients = {{{2.210371497e4, -3.81846182e2, 6.08273836, -8.53091441e-3, 1.384646189e-5,
                         -9.62579362e-9, 2.519705809e-12, 7.10846086e2, -1.076003744e1},
                        {5.87712406e5, -2.239249073e3, 6.06694922, -6.1396855e-4, 1.491806679e-7,
                         -1.923105485e-11, 1.061954386e-15, 1.283210415e4, -1.586640027e1}}}}}}};
}
//! [nasa]

//! [real]
#include <ansatz/eos/peng_robinson.hpp>

auto dense_carbon_dioxide() {
  const eos::ConstantHeatCapacity ideal{std::array{
      eos::ConstantHeatCapacitySpecies{.molar_mass = 0.0440095, .heat_capacity = 37.135}}};
  const eos::PengRobinson residual{
      std::array{eos::PengRobinsonSpecies{.critical_temperature = 304.1282,
                                          .critical_pressure = 7.3773e6,
                                          .acentric_factor = 0.22394}}};
  return eos::EquationOfState{ideal, residual};
}
//! [real]

//! [valid]
#include <ansatz/core/error.hpp>
#include <ansatz/core/simd.hpp>

// The fastest wave in a gas with the velocity v, for the limit of a time step.
template <class Gas, class Real, std::size_t N>
core::EvaluationError wave_speed(const Gas& gas, const linalg::SmallVector<Real, N>& rho, Real T,
                                 Real v, Real& speed) {
  if (!core::all_of(gas.is_valid(rho, T))) return core::EvaluationError::invalid_state;
  speed = core::abs(v) + gas.evaluate(prop::sound_speed, rho, T).sound_speed();
  return core::EvaluationError::none;
}
//! [valid]

//! [temperature]
#include <ansatz/eos/temperature_from_energy.hpp>

// The pressure of a gas with a known internal energy [J/m^3]. T is a guess, and then the result.
template <class Gas, class Real, std::size_t N>
core::EvaluationError pressure_from_energy(const Gas& gas, const linalg::SmallVector<Real, N>& rho,
                                           Real energy, Real& T, Real& pressure) {
  constexpr eos::TemperatureRange range{.lower = 200, .upper = 6000};
  const auto error = eos::temperature_from_energy(gas, rho, energy, range, T);
  if (error != ansatz::nonlin::PointSolveError::none) {
    return core::EvaluationError::inner_solve_failed;
  }
  pressure = gas.evaluate(prop::pressure, rho, T).pressure();
  return core::EvaluationError::none;
}
//! [temperature]

//! [derivative]
#include <ansatz/core/derivatives.hpp>

// How fast the pressure rises with the energy, at constant concentrations.
template <class Gas, class Real, std::size_t N>
Real pressure_by_energy(const Gas& gas, const linalg::SmallVector<Real, N>& rho, Real energy,
                        Real guess) {
  const auto pressure = [&](const Real& e) {
    Real T = guess;
    Real p = 0;
    const auto error = pressure_from_energy(gas, rho, e, T, p);
    return error == core::EvaluationError::none ? p : Real(0);
  };
  return core::jvp(pressure, energy, Real(1)).derivative;
}
//! [derivative]

namespace {
using namespace boost::ut;

using number_types = std::tuple<double, core::Simd<double, 4>>;
constexpr double R = 8.31446261815324;

template <class Real>
bool close(const Real& got, double want, double relative) {
  return core::all_of(core::abs(got - Real(want)) <= Real(relative * std::abs(want)));
}

const suite<"eos guide"> eos_guide_suite = [] {
  tag("fn:ansatz::eos::EquationOfState::evaluate") / "a flux of air"_test = []<class Real>() {
    const auto [momentum, energy] =
        flux(cold_air(), linalg::SmallVector<Real, 2>{30, 10}, Real(300), Real(20));
    const double density = 30 * 0.0280134 + 10 * 0.0319988;
    const double enthalpy = (30 * 29.124 + 10 * 29.378) * (300 - 298.15);
    expect(close(momentum, density * 400 + 40 * R * 300, 1e-13));
    expect(close(energy, 20 * (enthalpy + density * 200), 1e-10));
  } | number_types{};

  // NASA/TP-2002-211556 and the ideal gas give the numbers for nitrogen.
  tag("fn:ansatz::eos::EquationOfState::is_valid") / "waves, and states without any"_test =
      []<class Real>() {
        using core::EvaluationError;
        using One = linalg::SmallVector<Real, 1>;
        Real speed = 0;
        expect(wave_speed(hot_nitrogen(), One{40}, Real(298.15), Real(-100), speed) ==
               EvaluationError::none);
        const double cp = 29.124;
        expect(close(speed, 100 + std::sqrt(cp / (cp - R) * R * 298.15 / 0.0280134), 1e-5));
        for (const double T : {150.0, 6500.0}) {
          expect(wave_speed(hot_nitrogen(), One{40}, Real(T), Real(0), speed) ==
                 EvaluationError::invalid_state);
        }
        expect(wave_speed(dense_carbon_dioxide(), One{9000}, Real(320), Real(0), speed) ==
               EvaluationError::none);
        expect(wave_speed(dense_carbon_dioxide(), One{40000}, Real(320), Real(0), speed) ==
               EvaluationError::invalid_state)
            << "too dense";
      } | number_types{};

  tag("fn:ansatz::eos::temperature_from_energy") / "the pressure from the energy"_test =
      []<class Real>() {
        using core::EvaluationError;
        const linalg::SmallVector<Real, 1> rho{40};
        const auto gas = hot_nitrogen();
        const auto fluid =
            gas.evaluate(prop::internal_energy + prop::heat_capacity_v, rho, Real(1500));
        Real T = 300;
        Real pressure = 0;
        expect(pressure_from_energy(gas, rho, fluid.internal_energy(), T, pressure) ==
               EvaluationError::none);
        expect(close(pressure, 40 * R * 1500, 1e-9));
        expect(close(T, 1500, 1e-9));
        expect(pressure_from_energy(gas, rho, Real(1e9), T, pressure) ==
               EvaluationError::inner_solve_failed);

        const Real slope = pressure_by_energy(gas, rho, fluid.internal_energy(), Real(1400));
        expect(core::all_of(core::abs(slope * fluid.heat_capacity_v() / Real(40 * R) - 1) <
                            Real(1e-9)));
      } | number_types{};
};
}  // namespace

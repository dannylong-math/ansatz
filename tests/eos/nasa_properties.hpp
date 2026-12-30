// Properties of ideal gases with NASA polynomials, with derivatives from Enzyme.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/eos/nasa_7.hpp>
#include <ansatz/eos/nasa_9.hpp>

#include <array>
#include <cmath>
#include <cstddef>

#include "nasa_7_reference.hpp"
#include "nasa_9_reference.hpp"
#include "property_checks.hpp"

namespace {
using namespace boost::ut;
using namespace property_checks;

// Expects these heat capacities c_v / R and slopes by the temperature [1/K], in each lane at
// another temperature.
struct HeatCapacity {
  double T;
  double value;
  double slope;
};
template <class Real, class Gas, std::size_t N, std::size_t Cases>
void expect_heat_capacities(const Gas& gas, const SmallVector<double, N>& amounts,
                            const std::array<HeatCapacity, Cases>& cases) {
  const SmallVector<Real, N> rho(amounts);
  const auto heat_capacity = [&](const Real& T) {
    return gas.evaluate(prop::heat_capacity_v, rho, T).heat_capacity_v() / Real(eos::gas_constant);
  };
  for (std::size_t first = 0; first < Cases; ++first) {
    const auto of = [&](int lane) {
      return cases[(first + static_cast<std::size_t>(lane)) % Cases];
    };
    const auto got =
        core::jvp(heat_capacity, per_lane<Real>([&](int lane) { return of(lane).T; }), Real(1));
    for (int lane = 0; lane < lanes<Real>; ++lane) {
      const auto& [T, value, slope] = of(lane);
      const double relative = is_single<Real> ? 1e-5 : 1e-13;
      expect(approx(lane_of(got.value, lane), value, relative * value)) << "T=" << T;
      expect(approx(lane_of(got.derivative, lane), slope, relative * value / T)) << "T=" << T;
    }
  }
}

const suite<"NASA polynomials"> nasa_properties_suite = [] {
  tag("fn:ansatz::eos::Nasa7") / tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "NASA-7: all properties match Fugacity on both sides of each boundary"_test =
      []<class Real>() {
        check_properties<Real>(eos::EquationOfState{eos::Nasa7{nasa_7_reference::species}},
                               nasa_7_reference::states<Real>);
      } | all_types{};

  // In real data, both ranges almost agree where they meet. Here c_p / R is 3 + T / 1000 and then
  // 6 for one species, and 4 and then 9 - T / 1000 for the other.
  tag("fn:ansatz::eos::Nasa7") / tag("fn:ansatz::core::jvp") /
      "NASA-7: each species changes its range at its own temperature"_test = []<class Real>() {
    const eos::EquationOfState gas{eos::Nasa7{std::array{
        eos::Nasa7Species{.molar_mass = 0.03,
                          .reference_pressure = 1e5,
                          .temperatures = {200, 1000, 3000},
                          .coefficients = {{{3, 1e-3}, {6}}}},
        eos::Nasa7Species{.molar_mass = 0.04,
                          .reference_pressure = 1e5,
                          .temperatures = {200, 1500, 3000},
                          .coefficients = {{{4}, {9, -1e-3}}}}}}};
    constexpr double step = 0x1p-13;  // the numbers of `float` around 1500 are this far apart
    expect_heat_capacities<Real>(gas, SmallVector<double, 2>{1, 10},
                                 std::array<HeatCapacity, 7>{{
                                     {500, 2.5 + 30, 1e-3},
                                     {1000 - step, 3 + 30 - 1e-3 * step, 1e-3},
                                     {1000, 3 + 30, 1e-3},
                                     {1000 + step, 5 + 30, 0},
                                     {1500, 5 + 30, 0},
                                     {1500 + step, 5 + 65 - 1e-2 * step, -1e-2},
                                     {2000, 5 + 60, -1e-2},
                                 }});
  } | all_types{};

  // The report that the coefficients are fitted to, NASA/TP-2002-211556, gives an enthalpy of
  // -393.510 kJ/mol, an entropy of 213.787 J/(mol K) at 1 bar and a heat capacity of
  // 37.135 J/(mol K).
  tag("fn:ansatz::eos::Nasa7") / "NASA-7: carbon dioxide agrees with a table"_test = [] {
    const eos::EquationOfState gas{eos::Nasa7{std::array{nasa_7_reference::species[1]}}};
    constexpr double T = 298.15;
    const double c = 1e5 / (eos::gas_constant * T);
    const auto fluid = gas.evaluate(everything, SmallVector<double, 1>{c}, T);
    expect(approx(fluid.enthalpy() / c, -393510, 10));
    expect(approx(fluid.entropy() / c, 213.787, 0.001));
    expect(approx(fluid.heat_capacity_p() / c, 37.135, 0.15));
  };

  tag("fn:ansatz::eos::Nasa9") / tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "NASA-9: all properties match Fugacity on both sides of each boundary"_test =
      []<class Real>() {
        check_properties<Real>(eos::EquationOfState{eos::Nasa9{nasa_9_reference::species}},
                               nasa_9_reference::states<Real>);
      } | all_types{};

  // Heat capacities c_p / R of 10 - 1000 / T, 5 + 1e6 / T^2 and 12.
  tag("fn:ansatz::eos::Nasa9") / tag("fn:ansatz::core::jvp") /
      "NASA-9: every range holds up to its upper end"_test = []<class Real>() {
    const eos::EquationOfState gas{eos::Nasa9{std::array{eos::Nasa9Species<3>{
        .molar_mass = 0.03,
        .temperatures = {200, 1000, 2000, 3000},
        .coefficients = {{{0, -1000, 10}, {1e6, 0, 5}, {0, 0, 12}}}}}}};
    constexpr double step = 0x1p-13;
    const auto first = [](double T) { return HeatCapacity{T, 9 - 1e3 / T, 1e3 / (T * T)}; };
    const auto second = [](double T) {
      return HeatCapacity{T, 4 + 1e6 / (T * T), -2e6 / (T * T * T)};
    };
    expect_heat_capacities<Real>(gas, SmallVector<double, 1>{1},
                                 std::array{first(200), first(1000 - step), first(1000),
                                            second(1000 + step), second(1500), second(2000),
                                            HeatCapacity{2000 + step, 11, 0},
                                            HeatCapacity{3000, 11, 0}});
  } | all_types{};

  // Appendix B of the report that the coefficients come from. It uses another gas constant.
  tag("fn:ansatz::eos::Nasa9") / "NASA-9: agrees with a table at 298.15 K"_test = [] {
    struct Row {
      double enthalpy, entropy, heat_capacity;
    };
    constexpr std::array<Row, 3> table{
        {{0, 191.610, 29.124}, {0, 205.149, 29.378}, {-393510, 213.787, 37.135}}};
    constexpr double T = 298.15;
    const double c = 1e5 / (eos::gas_constant * T);
    const double per_mole = 8.314510 / eos::gas_constant / c;
    for (std::size_t i = 0; i < 3; ++i) {
      const eos::EquationOfState gas{eos::Nasa9{std::array{nasa_9_reference::species[i]}}};
      const auto fluid = gas.evaluate(everything, SmallVector<double, 1>{c}, T);
      expect(approx(fluid.enthalpy() * per_mole, table[i].enthalpy, 0.1)) << "species" << i;
      expect(approx(fluid.entropy() * per_mole, table[i].entropy, 0.0006)) << "species" << i;
      expect(approx(fluid.heat_capacity_p() * per_mole, table[i].heat_capacity, 0.0006))
          << "species" << i;
    }
  };

  // Both references have the same species in another order. The NASA-7 ones are fits to the others.
  tag("fn:ansatz::eos::Nasa7") / tag("fn:ansatz::eos::Nasa9") /
      "NASA-7: the fits are as accurate as they say"_test = [] {
    constexpr std::array<std::size_t, 3> other{0, 2, 1};
    for (std::size_t i = 0; i < 3; ++i) {
      const auto& fit = nasa_7_reference::species[i];
      const eos::EquationOfState gas{eos::Nasa7{std::array{fit}}};
      const eos::EquationOfState exact{
          eos::Nasa9{std::array{nasa_9_reference::species[other[i]]}}};
      for (double T = fit.temperatures[0]; T <= fit.temperatures[2]; T += 50) {
        const SmallVector<double, 1> rho{1};
        const auto got = gas.evaluate(everything, rho, T);
        const auto want = exact.evaluate(everything, rho, T);
        const double cp = want.heat_capacity_p();
        expect(approx(got.heat_capacity_p(), cp, 5e-3 * cp)) << "species" << i << "T=" << T;
        expect(approx(got.enthalpy(), want.enthalpy(), 1e-3 * cp * T))
            << "species" << i << "T=" << T;
        expect(approx(got.entropy(), want.entropy(), 0.03)) << "species" << i << "T=" << T;
      }
    }
  };
};
}  // namespace

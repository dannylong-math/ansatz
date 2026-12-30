// Which states an equation of state can describe. It needs no derivatives, in every build.
#include <boost/ut.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cstddef>
#include <limits>
#include <tuple>
#include <type_traits>

#include "fluids.hpp"
#include "property_checks.hpp"

namespace {
using namespace boost::ut;
using namespace property_checks;

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

// Calls check.operator()<Real>() for every type of number.
template <class Check>
void for_all_types(const Check& check) {
  [&]<class... Real>(std::type_identity<std::tuple<Real...>>) {
    (check.template operator()<Real>(), ...);
  }(std::type_identity<all_types>{});
}

template <class Mask>
bool answer(const Mask& mask, int lane) {
  if constexpr (requires { mask[lane]; }) {
    return mask[lane];
  } else {
    return mask;
  }
}

// Puts the state into each lane in turn, next to a good one, and expects this answer there.
template <class Real, class Gas, std::size_t N>
void expect_answer(bool want, const Gas& gas, const SmallVector<double, N>& good,
                   const SmallVector<double, N>& rho, double T, const char* name) {
  for (int place = 0; place < lanes<Real>; ++place) {
    SmallVector<Real, N> mixed;
    for (std::size_t i = 0; i < N; ++i) {
      mixed[i] = per_lane<Real>([&](int lane) { return lane == place ? rho[i] : good[i]; });
    }
    const Real temperature = per_lane<Real>([&](int lane) { return lane == place ? T : 500; });
    const auto valid = gas.is_valid(mixed, temperature);
    for (int lane = 0; lane < lanes<Real>; ++lane) {
      expect(that % answer(valid, lane) == (lane == place ? want : true))
          << name << "lane=" << lane << "place=" << place;
    }
  }
}

// An ideal gas whose data is known up to 2000 K only, and molecules that cannot be packed densely.
struct Tabulated : eos::ConstantHeatCapacity<2> {
  Tabulated()
      : eos::ConstantHeatCapacity<2>(std::array{fugacity_reference::species[0],
                                                fugacity_reference::species[1]}) {}

  template <core::Number Real>
  auto is_valid(const SmallVector<Real, 2>& /*rho*/, const Real& T) const {
    return T <= 2000;
  }
};
struct Crowded {
  static constexpr std::size_t component_count = 2;

  template <core::Number Real>
  Real helmholtz_density(const SmallVector<Real, 2>& /*rho*/, Real /*T*/) const {
    return 0;
  }
  template <core::Number Real>
  auto is_valid(const SmallVector<Real, 2>& rho, const Real& /*T*/) const {
    return rho[0] + rho[1] < 100;
  }
};

const suite<"valid states"> valid_states_suite = [] {
  tag("fn:ansatz::eos::EquationOfState::is_valid") / "accepts the states of a fluid"_test =
      []<class Fluid>() {
        const auto gas = Fluid::gas();
        const auto& good = Fluid::concentrations;
        for_all_types([&]<class Real>() {
          for (const auto& rho : good) {
            expect_answer<Real>(true, gas, good[0], rho, Fluid::range.lower, "coldest");
            expect_answer<Real>(true, gas, good[0], rho, Fluid::range.upper, "hottest");
          }
        });
      } | fluids::all{};

  tag("fn:ansatz::eos::EquationOfState::is_valid") / "rejects impossible states"_test =
      []<class Fluid>() {
        const auto gas = Fluid::gas();
        const auto& states = Fluid::concentrations;
        const auto good = states.front();
        for_all_types([&]<class Real>() {
          for (const double T : {0.0, -300.0, nan, infinity}) {
            expect_answer<Real>(false, gas, good, good, T, "temperature");
          }
          expect_answer<Real>(false, gas, good, {}, 500, "nothing there");
          for (std::size_t i = 0; i < good.size(); ++i) {
            for (const double wrong : {-1e-3, nan, infinity, -infinity}) {
              auto rho = good;
              rho[i] = wrong;
              expect_answer<Real>(false, gas, good, rho, 500, "concentration");
            }
          }
        });
      } | fluids::all{};

  // At 299 K, only the nitrogen that is missing in the second state has no data.
  tag("fn:ansatz::eos::EquationOfState::is_valid") / tag("fn:ansatz::eos::Nasa7::is_valid") /
      tag("fn:ansatz::eos::Nasa9::is_valid") /
      "rejects temperatures outside of the tables"_test = []<class Real>() {
    const auto gas = fluids::Nasa7Mixture::gas();
    const SmallVector<double, 3> good{30, 8, 2};
    expect_answer<Real>(false, gas, good, good, 299.999, "too cold");
    expect_answer<Real>(false, gas, good, {0, 8, 2}, 299.999, "too cold for a missing species");
    expect_answer<Real>(false, gas, good, good, 3500.001, "too hot");
    const auto hot = fluids::Nasa9Mixture::gas();
    expect_answer<Real>(false, hot, good, good, 199.999, "too cold");
    expect_answer<Real>(false, hot, good, good, 20000.01, "too hot");
  } | all_types{};

  tag("fn:ansatz::eos::EquationOfState::is_valid") / "asks both parts of the fluid"_test =
      []<class Real>() {
        const SmallVector<double, 2> good{30, 8};
        const eos::EquationOfState gas{Tabulated{}, Crowded{}};
        expect_answer<Real>(true, gas, good, good, 1999, "both agree");
        expect_answer<Real>(false, gas, good, good, 2001, "too hot for the ideal part");
        expect_answer<Real>(false, gas, good, {60, 50}, 500, "too dense for the residual part");
        expect_answer<Real>(false, gas, good, {60, -50}, 500, "impossible for every fluid");
      } | all_types{};
};
}  // namespace

// States that contain a derivative from Enzyme, which the compiler takes to be finite.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <cstddef>

#include "fluids.hpp"
#include "property_checks.hpp"

namespace {
using namespace boost::ut;
using namespace property_checks;

// The slope of a logarithm, which is infinite in one lane and 400 in the others.
template <class Real>
Real infinite_slope(int place) {
  const Real x = per_lane<Real>([&](int lane) { return lane == place ? 0 : 0.0025; });
  return core::jvp([](const Real& at) { return core::log(at); }, x, Real(1)).derivative;
}

template <class Real, class Mask>
void expect_only_one_is_wrong(const Mask& valid, int place, const char* name) {
  for (int lane = 0; lane < lanes<Real>; ++lane) {
    bool answer = false;
    if constexpr (requires { valid[lane]; }) {
      answer = valid[lane];
    } else {
      answer = valid;
    }
    expect(that % answer == (lane != place)) << name << "lane=" << lane << "place=" << place;
  }
}

const suite<"valid states and derivatives"> valid_states_derivatives_suite = [] {
  tag("fn:ansatz::eos::EquationOfState::is_valid") / "rejects an infinite slope"_test =
      []<class Real>() {
        const auto gas = fluids::Mixture::gas();
        const auto good = fluids::Mixture::concentrations[0];
        constexpr std::size_t n = 3;
        for (int place = 0; place < lanes<Real>; ++place) {
          SmallVector<Real, n> rho;
          for (std::size_t i = 0; i < n; ++i) rho[i] = Real(good[i]);
          const Real T = core::max(infinite_slope<Real>(place), Real(200));
          expect_only_one_is_wrong<Real>(gas.is_valid(rho, T), place, "temperature");
          for (std::size_t i = 0; i < n; ++i) {
            auto dense = rho;
            dense[i] = infinite_slope<Real>(place);
            expect_only_one_is_wrong<Real>(gas.is_valid(dense, Real(500)), place, "concentration");
          }
        }
      } | all_types{};
};
}  // namespace

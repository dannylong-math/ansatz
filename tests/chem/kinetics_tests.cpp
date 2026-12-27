#include <algorithm>
#include <ansatz/chem/kinetics.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <array>
#include <boost/ut.hpp>
#include <cmath>
#include <cstddef>
#include <tuple>

#include "../eos/property_checks.hpp"
#include "hydrogen.hpp"
#include "hydrogen_reference.hpp"

namespace {
using namespace boost::ut;
namespace chem = ansatz::chem;
namespace core = ansatz::core;
namespace mass_action = ansatz::chem::mass_action;
namespace reference = hydrogen_reference;
using ansatz::linalg::SmallVector;
using property_checks::is_single;
using property_checks::lane_of;
using property_checks::lanes;
using property_checks::per_lane;

using number_types = std::tuple<double, float, core::Simd<double, 4>, core::Simd<float, 8>>;

template <class Real>
void expect_rates(const Real& got, double want, double scale, int lane, const char* name,
                  std::size_t i) {
  // Errors in the exponents, which are up to 200, grow by exp. The smallest rates are 0 in float.
  const double tolerance = is_single<Real> ? 1e-3 * scale + 1e-30 : 1e-12 * scale;
  if (tolerance == 0) {
    expect(that % lane_of(got, lane) == want) << name << i << "lane" << lane;
  } else {
    expect(approx(lane_of(got, lane), want, tolerance)) << name << i << "lane" << lane;
  }
}

// Compares all rates with known ones. Each lane holds another state, where there are several.
template <class Real, class Gas, class Kinetics, std::size_t States>
void expect_reference(const Gas& gas, const Kinetics& kinetics,
                      const std::array<reference::State, States>& states) {
  for (std::size_t first = 0; first < States; ++first) {
    const auto state = [&](int lane) -> const reference::State& {
      return states[(first + static_cast<std::size_t>(lane)) % States];
    };
    SmallVector<Real, 7> rho;
    for (std::size_t i = 0; i < 7; ++i) {
      rho[i] = per_lane<Real>([&](int lane) { return state(lane).rho[i]; });
    }
    const Real T = per_lane<Real>([&](int lane) { return state(lane).T; });
    const auto rates = kinetics.reaction_rates(gas, rho, T);
    const auto production = kinetics.production_rates(gas, rho, T);
    for (int lane = 0; lane < lanes<Real>; ++lane) {
      const reference::State& want = state(lane);
      for (std::size_t r = 0; r < 8; ++r) {
        expect_rates(rates.forward[r], want.forward[r], want.forward[r], lane, "forward", r);
        expect_rates(rates.reverse[r], want.reverse[r], want.reverse[r], lane, "reverse", r);
      }
      const double largest =
          std::max(std::ranges::max(want.forward), std::ranges::max(want.reverse));
      for (std::size_t i = 0; i < 7; ++i) {
        expect_rates(production[i], want.production[i], largest, lane, "species", i);
      }
    }
  }
}

const suite<"kinetics"> kinetics_suite = [] {
  tag("fn:ansatz::chem::Kinetics::production_rates") /
      "rates of an ideal gas match Cantera in both forms"_test = []<class Real>() {
    const auto gas = hydrogen::ideal_gas();
    const auto mechanism = hydrogen::mechanism();
    expect_reference<Real>(gas, chem::Kinetics{mechanism}, reference::ideal);
    expect_reference<Real>(gas, chem::Kinetics{mechanism, mass_action::activity}, reference::ideal);
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::production_rates") /
      "rates of a dense gas match their formulas in both forms"_test = []<class Real>() {
    const auto gas = hydrogen::real_gas();
    const auto mechanism = hydrogen::mechanism();
    expect_reference<Real>(gas, chem::Kinetics{mechanism, mass_action::concentration},
                           std::array{reference::dense_concentration});
    expect_reference<Real>(gas, chem::Kinetics{mechanism, mass_action::activity},
                           std::array{reference::dense_activity});
  } | number_types{};
};
}  // namespace

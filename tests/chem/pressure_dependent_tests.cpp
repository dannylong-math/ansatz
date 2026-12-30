// Rates of whole mechanisms with rate constants that depend on the pressure.

#include <ansatz/chem/kinetics.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <array>
#include <boost/ut.hpp>
#include <concepts>
#include <cstddef>
#include <tuple>

#include "../eos/property_checks.hpp"
#include "hydrogen.hpp"
#include "pressure_dependent.hpp"
#include "pressure_dependent_reference.hpp"

namespace {
using namespace boost::ut;
namespace chem = ansatz::chem;
namespace core = ansatz::core;
namespace eos = ansatz::eos;
namespace reference = pressure_dependent_reference;
using ansatz::linalg::SmallVector;
using property_checks::is_single;
using property_checks::lane_of;
using property_checks::lanes;
using property_checks::per_lane;

using number_types = std::tuple<double, float, core::Simd<double, 4>, core::Simd<float, 8>>;

template <class Real>
void expect_rate(const Real& got, double want, int lane, const char* name, std::size_t r) {
  // Errors in the exponents grow by exp. The smallest rates are 0 in float.
  const double tolerance = is_single<Real> ? 1e-3 * want + 1e-30 : 1e-12 * want;
  if (tolerance == 0) {
    expect(that % lane_of(got, lane) == want) << name << r << "lane" << lane;
  } else {
    expect(approx(lane_of(got, lane), want, tolerance)) << name << r << "lane" << lane;
  }
}

// Each lane holds another state, where there are several.
template <class Real, class Gas, std::size_t States>
void expect_reference(const Gas& gas, const std::array<reference::State, States>& states) {
  const chem::Kinetics kinetics{pressure_dependent::mechanism()};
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
    for (int lane = 0; lane < lanes<Real>; ++lane) {
      for (std::size_t r = 0; r < kinetics.reaction_count; ++r) {
        expect_rate(rates.forward[r], state(lane).forward[r], lane, "forward", r);
        expect_rate(rates.reverse[r], state(lane).reverse[r], lane, "reverse", r);
      }
    }
  }
}

// A gas that cannot calculate its pressure.
struct WithoutPressure {
  static constexpr std::size_t component_count = 7;

  template <class Wanted, class Real>
    requires(std::same_as<const Wanted, decltype(eos::prop::chemical_potential_without_log)> or
             std::same_as<const Wanted, decltype(eos::prop::residual_chemical_potential)>)
  auto evaluate(Wanted wanted, const SmallVector<Real, 7>& rho, const Real& T) const {
    return hydrogen::ideal_gas().evaluate(wanted, rho, T);
  }
};
template <class Mechanism>
constexpr bool can_calculate =
    requires(chem::Kinetics<Mechanism> kinetics, WithoutPressure gas, SmallVector<double, 7> rho) {
      kinetics.production_rates(gas, rho, 1000.0);
      kinetics.reaction_rates(gas, rho, 1000.0);
    };

const suite<"pressure-dependent rates"> pressure_dependent_suite = [] {
  tag("fn:ansatz::chem::Kinetics::reaction_rates") /
      "rates of an ideal gas match Cantera, also without any colliders"_test = []<class Real>() {
    expect_reference<Real>(hydrogen::ideal_gas(), reference::ideal);
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::reaction_rates") /
      "rates of a dense gas match their formulas"_test = []<class Real>() {
    expect_reference<Real>(hydrogen::real_gas(), std::array{reference::dense});
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::production_rates") /
      "only rate constants with a pressure need one from the gas"_test = [] {
    static_assert(can_calculate<decltype(hydrogen::mechanism())>);
    static_assert(not can_calculate<decltype(pressure_dependent::mechanism())>);
    const chem::Kinetics kinetics{hydrogen::mechanism()};
    const SmallVector<double, 7> rho{5, 3, 2, 0.1, 0.05, 0.02, 20};
    const auto got = kinetics.production_rates(WithoutPressure(), rho, 1500);
    const auto want = kinetics.production_rates(hydrogen::ideal_gas(), rho, 1500);
    for (std::size_t i = 0; i < 7; ++i) { expect(that % got[i] == want[i]) << i; }
  };
};
}  // namespace

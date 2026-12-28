// Headers that tools/mechanism wrote, compared with what Cantera calculates from the same files.

#include <algorithm>
#include <ansatz/chem/check_masses.hpp>
#include <ansatz/chem/kinetics.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <array>
#include <boost/ut.hpp>
#include <cstddef>
#include <string_view>
#include <tuple>

#include "../eos/property_checks.hpp"
#include "mechanism_files/all_kinds.hpp"
#include "mechanism_files/all_kinds_reference.hpp"
#include "mechanism_files/h2o2.hpp"
#include "mechanism_files/h2o2_reference.hpp"

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace chem = ansatz::chem;
namespace core = ansatz::core;
using ansatz::linalg::SmallVector;
using property_checks::lane_of;
using property_checks::lanes;
using property_checks::per_lane;

using number_types = std::tuple<double, core::Simd<double, 4>>;

void expect_rate(double got, double want, double scale, const char* name, std::size_t i,
                 std::size_t state) {
  // Errors in the exponents grow by exp.
  const double tolerance = 1e-12 * scale;
  if (tolerance == 0) {
    expect(that % got == want) << name << i << "state" << state;
  } else {
    expect(approx(got, want, tolerance)) << name << i << "state" << state;
  }
}

// Each lane holds another state.
template <class Real, class Gas, class Mechanism, class State, std::size_t States>
void expect_reference(const Gas& gas, const Mechanism& mechanism,
                      const std::array<State, States>& states) {
  constexpr std::size_t species = Mechanism::species_count;
  chem::check_masses(mechanism, gas);
  const chem::Kinetics kinetics{mechanism};
  for (std::size_t first = 0; first < States; first += lanes<Real>) {
    const auto place = [&](int lane) { return (first + static_cast<std::size_t>(lane)) % States; };
    SmallVector<Real, species> rho;
    for (std::size_t i = 0; i < species; ++i) {
      rho[i] = per_lane<Real>([&](int lane) { return states[place(lane)].rho[i]; });
    }
    const Real T = per_lane<Real>([&](int lane) { return states[place(lane)].T; });
    const auto rates = kinetics.reaction_rates(gas, rho, T);
    const auto production = kinetics.production_rates(gas, rho, T);
    for (int lane = 0; lane < lanes<Real>; ++lane) {
      const State& want = states[place(lane)];
      for (std::size_t r = 0; r < Mechanism::reaction_count; ++r) {
        expect_rate(lane_of(rates.forward[r], lane), want.forward[r], want.forward[r], "forward", r,
                    place(lane));
        expect_rate(lane_of(rates.reverse[r], lane), want.reverse[r], want.reverse[r], "reverse", r,
                    place(lane));
      }
      const double largest =
          std::max(std::ranges::max(want.forward), std::ranges::max(want.reverse));
      for (std::size_t i = 0; i < species; ++i) {
        expect_rate(lane_of(production[i], lane), want.production[i], largest, "species", i,
                    place(lane));
      }
    }
  }
}

const suite<"mechanism files"> mechanism_files_suite = [] {
  tag("fn:ansatz::chem::Kinetics::production_rates") /
      "hydrogen and oxygen of GRI-Mech 3.0 match Cantera"_test = []<class Real>() {
    expect_reference<Real>(h2o2::ideal_gas(), h2o2::mechanism(), h2o2_reference::states);
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::production_rates") /
      "all other kinds of reactions and data match Cantera"_test = []<class Real>() {
    expect_reference<Real>(all_kinds::ideal_gas(), all_kinds::mechanism(),
                           all_kinds_reference::states);
  } | number_types{};

  tag("fn:ansatz::chem::Species") / "names of species belong to their places"_test = [] {
    expect(that % h2o2::species_names[h2o2::H2O2.index] == "H2O2"sv);
    expect(that % all_kinds::species_names[all_kinds::NO.index] == "NO"sv);
    expect(that % all_kinds::species_names[all_kinds::CH2_S.index] == "CH2(S)"sv);
  };
};
}  // namespace

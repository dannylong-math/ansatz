// Reactions that only run from left to right.

#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/falloff.hpp>
#include <ansatz/chem/kinetics.hpp>
#include <ansatz/chem/mechanism.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <boost/ut.hpp>
#include <cmath>
#include <cstddef>
#include <tuple>

#include "../eos/property_checks.hpp"
#include "hydrogen.hpp"

namespace {
using namespace boost::ut;
namespace chem = ansatz::chem;
namespace core = ansatz::core;
using ansatz::linalg::SmallVector;
using chem::M;
using hydrogen::H;
using hydrogen::H2;
using hydrogen::H2O;
using hydrogen::O;
using hydrogen::O2;
using hydrogen::OH;
using property_checks::lane_of;
using property_checks::lanes;

using number_types = std::tuple<double, core::Simd<double, 4>>;

const chem::Arrhenius shuffle({.A = 2.6e8, .Ea = 70291});
const chem::Arrhenius recombination({.A = 2.2e10, .b = -2});
const chem::Lindemann falloff({.low = {.A = 2.2e10, .b = -2}, .high = {.A = 1e8}});

auto one_way() {
  return chem::Mechanism{chem::reaction<H + O2 >= OH + O>(shuffle),
                         chem::reaction<H + OH + M >= H2O + M>(recombination, {{H2O, 6}}),
                         chem::reaction<H + OH (+M) >= H2O (+M)>(falloff)};
}
auto both_ways() {
  return chem::Mechanism{chem::reaction<H + O2 <=> OH + O>(shuffle),
                         chem::reaction<H + OH + M <=> H2O + M>(recombination, {{H2O, 6}}),
                         chem::reaction<H + OH (+M) <=> H2O (+M)>(falloff)};
}

const SmallVector<double, 7> rho{5, 3, 2, 0.1, 0.05, 0.02, 20};

const suite<"one-way reactions"> one_way_suite = [] {
  tag("fn:ansatz::chem::Kinetics::reaction_rates") /
      "they have the same rate from left to right, and none back"_test = []<class Real>() {
    const SmallVector<Real, 7> amounts(rho);
    for (const auto& [gas_name, T] : {std::tuple{"cold", 600.0}, std::tuple{"hot", 3000.0}}) {
      const auto got =
          chem::Kinetics{one_way()}.reaction_rates(hydrogen::ideal_gas(), amounts, Real(T));
      const auto want =
          chem::Kinetics{both_ways()}.reaction_rates(hydrogen::ideal_gas(), amounts, Real(T));
      for (int lane = 0; lane < lanes<Real>; ++lane) {
        for (std::size_t r = 0; r < 3; ++r) {
          expect(that % lane_of(got.forward[r], lane) == lane_of(want.forward[r], lane)) << gas_name;
          expect(that % lane_of(got.forward[r], lane) > 0.0) << gas_name;
          expect(that % lane_of(got.reverse[r], lane) == 0.0) << gas_name;
        }
      }
    }
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::production_rates") /
      "they consume reactants even if there are far more products than in equilibrium"_test = [] {
    const SmallVector<double, 7> products{0, 1e-6, 0, 10, 1e-6, 10, 0};
    const chem::Mechanism forward{chem::reaction<H + O2 >= OH + O>(shuffle)};
    const chem::Mechanism both{chem::reaction<H + O2 <=> OH + O>(shuffle)};
    const auto gas = hydrogen::ideal_gas();
    expect(that % chem::Kinetics{forward}.production_rates(gas, products, 1500)[H.index] < 0.0);
    expect(that % chem::Kinetics{both}.production_rates(gas, products, 1500)[H.index] > 0.0);
  };

  tag("fn:ansatz::chem::Kinetics::jacobian") /
      "their Jacobian matches differences, also far beyond equilibrium"_test = []<class Real>() {
    const auto gas = hydrogen::ideal_gas();
    const chem::Kinetics kinetics{one_way()};
    const SmallVector<double, 7> products{1, 1e-3, 0, 10, 1, 10, 20};
    for (const auto& [name, state] : {std::tuple{"usual", rho}, std::tuple{"beyond", products}}) {
      const auto matrix = kinetics.jacobian(gas, SmallVector<Real, 7>(state), Real(1500));
      for (std::size_t j = 0; j < 8; ++j) {
        const double step = j < 7 ? 1e-4 : 1e-2;
        const auto rates = [&](double shift) {
          SmallVector<double, 7> amounts(state);
          if (j < 7) amounts[j] += shift;
          return kinetics.production_rates(gas, amounts, j < 7 ? 1500 : 1500 + shift);
        };
        const auto above = rates(step);
        const auto below = rates(-step);
        const auto largest = std::abs(above[H.index]) + std::abs(above[OH.index]);
        for (std::size_t i = 0; i < 7; ++i) {
          const double want = (above[i] - below[i]) / (2 * step);
          const double tolerance = 1e-6 * std::abs(want) + 1e-14 * largest / step;
          for (int lane = 0; lane < lanes<Real>; ++lane) {
            expect(approx(lane_of(matrix[i, j], lane), want, tolerance)) << name << i << j;
          }
        }
      }
    }
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::production_rates") /
      "their derivatives match differences"_test = []<class Real>() {
    const auto gas = hydrogen::ideal_gas();
    const chem::Kinetics kinetics{one_way()};
    const auto rates = [&](const Real& T) {
      return kinetics.production_rates(gas, SmallVector<Real, 7>(rho), T);
    };
    const auto [value, slope] = core::jvp(rates, Real(1500), Real(1));
    const auto above = rates(Real(1500.01));
    const auto below = rates(Real(1499.99));
    for (int lane = 0; lane < lanes<Real>; ++lane) {
      for (std::size_t i = 0; i < 7; ++i) {
        const double want = (lane_of(above[i], lane) - lane_of(below[i], lane)) / 0.02;
        expect(approx(lane_of(slope[i], lane), want, 1e-6 * std::abs(want) + 1e-12)) << i;
      }
    }
  } | number_types{};
};
}  // namespace

// What the second law and the conservation of atoms demand of rates, at random states.

#include <algorithm>
#include <ansatz/chem/kinetics.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <array>
#include <boost/ut.hpp>
#include <cmath>
#include <cstddef>
#include <tuple>

#include "../eos/property_checks.hpp"
#include "hydrogen.hpp"
#include "pressure_dependent.hpp"
#include "random_states.hpp"

namespace {
using namespace boost::ut;
namespace chem = ansatz::chem;
namespace core = ansatz::core;
namespace eos = ansatz::eos;
namespace mass_action = ansatz::chem::mass_action;
using ansatz::linalg::SmallVector;
using property_checks::is_single;
using property_checks::lane_of;
using property_checks::lanes;
using property_checks::per_lane;
using random_states::Generator;
using random_states::State;

constexpr double R = eos::gas_constant;

// All combinations of a gas, a mechanism and a form of the rates.
template <class Check>
void for_all_kinetics(const Check& check) {
  const auto both_forms = [&](const auto& gas, const auto& mechanism) {
    check(gas, mechanism, chem::Kinetics{mechanism, mass_action::concentration});
    check(gas, mechanism, chem::Kinetics{mechanism, mass_action::activity});
  };
  const auto both_mechanisms = [&](const auto& gas) {
    both_forms(gas, hydrogen::mechanism());
    both_forms(gas, pressure_dependent::mechanism());
  };
  both_mechanisms(hydrogen::ideal_gas());
  both_mechanisms(hydrogen::real_gas());
}

// The sum of (products - reactants) x_i for each reaction.
auto changes(const auto& mechanism, const SmallVector<double, 7>& x) {
  const auto change = [&](const auto& reaction) {
    double sum = 0;
    for (std::size_t i = 0; i < 7; ++i) {
      sum += (reaction.equation.products.counts[i] - reaction.equation.reactants.counts[i]) * x[i];
    }
    return sum;
  };
  return std::apply([&](const auto&... all) { return std::array{change(all)...}; },
                    mechanism.reactions());
}

// One state in each lane.
template <class Real>
struct Lanes {
  std::array<State, lanes<Real>> states;
  const State& operator[](int lane) const { return states[static_cast<std::size_t>(lane)]; }
  SmallVector<Real, 7> rho() const {
    SmallVector<Real, 7> all;
    for (std::size_t i = 0; i < 7; ++i) {
      all[i] = per_lane<Real>([&](int lane) { return (*this)[lane].rho[i]; });
    }
    return all;
  }
  Real T() const {
    return per_lane<Real>([&](int lane) { return (*this)[lane].T; });
  }
};

using number_types = std::tuple<double, core::Simd<double, 4>, core::Simd<float, 8>>;

const suite<"equilibrium"> equilibrium_suite = [] {
  tag("fn:ansatz::chem::Kinetics::reaction_rates") /
      "every reaction stands still in chemical equilibrium"_test = []<class Real>() {
    const double relative = is_single<Real> ? 1e-3 : 1e-11;
    for_all_kinetics([&](const auto& gas, const auto& /*mechanism*/, const auto& kinetics) {
      Generator random;
      double largest = 0;
      for (int repetition = 0; repetition < 200; ++repetition) {
        Lanes<Real> at;
        for (State& state : at.states) { state = random.in_equilibrium(gas); }
        const auto rates = kinetics.reaction_rates(gas, at.rho(), at.T());
        for (int lane = 0; lane < lanes<Real>; ++lane) {
          for (std::size_t r = 0; r < kinetics.reaction_count; ++r) {
            const double forward = lane_of(rates.forward[r], lane);
            expect(that % forward > 0.0);
            largest = std::max(largest, std::abs(lane_of(rates.reverse[r], lane) / forward - 1));
          }
        }
      }
      expect(that % largest < relative);
    });
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::reaction_rates") /
      "no reaction consumes entropy"_test = []<class Real>() {
    const double relative = is_single<Real> ? 1e-3 : 1e-11;
    for_all_kinetics([&](const auto& gas, const auto& mechanism, const auto& kinetics) {
      Generator random;
      double lowest = 0;
      bool possible = true;
      for (int repetition = 0; repetition < 1000; ++repetition) {
        Lanes<Real> at;
        for (State& state : at.states) { state = random.any(); }
        const auto rates = kinetics.reaction_rates(gas, at.rho(), at.T());
        for (int lane = 0; lane < lanes<Real>; ++lane) {
          const auto& [rho, T] = at[lane];
          auto mu = gas.evaluate(eos::prop::chemical_potential, rho, T).chemical_potential();
          for (std::size_t i = 0; i < 7; ++i) {
            if (rho[i] == 0) { mu[i] = -1e30; }  // minus infinity, which eos limits
          }
          const auto drive = changes(mechanism, mu);
          for (std::size_t r = 0; r < kinetics.reaction_count; ++r) {
            const double forward = lane_of(rates.forward[r], lane);
            const double reverse = lane_of(rates.reverse[r], lane);
            possible = possible && std::isfinite(forward) && std::isfinite(reverse) &&
                       forward >= 0 && reverse >= 0;
            // Compared with what both directions exchange, up to rounding.
            const double entropy = -(forward - reverse) * drive[r] / (R * T);
            if (forward + reverse > 0) { lowest = std::min(lowest, entropy / (forward + reverse)); }
          }
        }
      }
      expect(possible) << "no rate is negative or infinite";
      expect(that % lowest >= -relative);
    });
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::reaction_rates") /
      "the ratio of both directions follows from the chemical potentials"_test = [] {
    for_all_kinetics([&](const auto& gas, const auto& mechanism, const auto& kinetics) {
      Generator random;
      double largest = 0;
      for (int repetition = 0; repetition < 1000; ++repetition) {
        const auto [rho, T] = random.any(false);
        const auto rates = kinetics.reaction_rates(gas, rho, T);
        const auto mu = gas.evaluate(eos::prop::chemical_potential, rho, T).chemical_potential();
        const auto drive = changes(mechanism, mu);
        for (std::size_t r = 0; r < kinetics.reaction_count; ++r) {
          const double want = drive[r] / (R * T);
          largest = std::max(
              largest, std::abs(std::log(rates.reverse[r]) - std::log(rates.forward[r]) - want));
        }
      }
      expect(that % largest < 1e-10);
    });
  };

  tag("fn:ansatz::chem::Kinetics::production_rates") /
      "both forms agree for an ideal gas and differ in a dense one"_test = [] {
    const auto mechanism = hydrogen::mechanism();
    const chem::Kinetics concentration{mechanism, mass_action::concentration};
    const chem::Kinetics activity{mechanism, mass_action::activity};
    const auto difference = [&](const auto& gas, const State& at) {
      const auto a = concentration.reaction_rates(gas, at.rho, at.T);
      const auto b = activity.reaction_rates(gas, at.rho, at.T);
      double largest = 0;
      for (std::size_t r = 0; r < 8; ++r) {
        largest = std::max(largest, std::abs(b.forward[r] / a.forward[r] - 1));
        largest = std::max(largest, std::abs(b.reverse[r] / a.reverse[r] - 1));
      }
      return largest;
    };
    Generator random;
    for (int repetition = 0; repetition < 1000; ++repetition) {
      const State state = random.any(false);
      expect(that % difference(hydrogen::ideal_gas(), state) <= 1e-14);
    }
    const State dense{.rho = {900, 500, 1200, 20, 5, 4, 3000}, .T = 1500};
    expect(that % difference(hydrogen::real_gas(), dense) > 0.1);
  };

  tag("fn:ansatz::chem::Kinetics::production_rates") /
      "atoms and mass are conserved"_test = []<class Real>() {
    const double relative = is_single<Real> ? 1e-6 : 1e-14;
    for_all_kinetics([&](const auto& gas, const auto& /*mechanism*/, const auto& kinetics) {
      Generator random;
      for (int repetition = 0; repetition < 200; ++repetition) {
        Lanes<Real> at;
        for (State& state : at.states) { state = random.any(); }
        const auto rates = kinetics.reaction_rates(gas, at.rho(), at.T());
        const auto production = kinetics.production_rates(gas, at.rho(), at.T());
        for (int lane = 0; lane < lanes<Real>; ++lane) {
          double all = 0;  // what rounding errors are relative to
          for (std::size_t r = 0; r < kinetics.reaction_count; ++r) {
            all += lane_of(rates.forward[r], lane) + lane_of(rates.reverse[r], lane);
          }
          for (const auto& atoms : hydrogen::atoms) {
            double sum = 0;
            for (std::size_t i = 0; i < 7; ++i) { sum += atoms[i] * lane_of(production[i], lane); }
            expect(that % std::abs(sum) <= 4 * relative * all);
          }
          double mass = 0;  // [kg/(m^3 s)]
          for (std::size_t i = 0; i < 7; ++i) {
            mass += gas.molar_masses()[i] * lane_of(production[i], lane);
          }
          expect(that % std::abs(mass) <= 4 * relative * 0.03 * all);
        }
      }
    });
  } | number_types{};
};
}  // namespace

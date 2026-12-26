// Relations between the properties, which hold for every fluid whatever its energy. Most follow
// from the same derivatives taken in two ways.
//
// The library Fugacity (commit 5d25e4d) tests its models with these relations, too.
#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>

#include "fluids.hpp"
#include "property_checks.hpp"
#include "temperature_points.hpp"

namespace {
using namespace boost::ut;
using namespace property_checks;
using temperature_points::for_points;

// Below this [mol/m^3], the logarithm of a concentration can be limited, so that derivatives by it
// are different ones.
constexpr double trace = 1e-17;

// Calls check.operator()<Real>() for some types of numbers. Not for `float` alone: with the counters
// for coverage, Enzyme fails on it here.
template <class Check>
void for_some_types(const Check& check) {
  check.template operator()<double>();
  check.template operator()<Simd<double, 4>>();
  check.template operator()<Simd<float, 8>>();
}

// Expects `got` to be the sum of these terms, up to rounding errors of the largest.
template <class Real>
void expect_sum(double got, std::initializer_list<double> terms, const char* name,
                double extra = 0) {
  double sum = 0;
  double size = std::abs(got) + extra;
  for (const double term : terms) {
    sum += term;
    size += std::abs(term);
  }
  expect(approx(got, sum, (is_single<Real> ? 5e-5 : 1e-11) * size)) << name;
}

// Properties at a point in one vector: pressure, entropy, energy, enthalpy, chemical potentials.
constexpr std::size_t pressure = 0;
constexpr std::size_t entropy = 1;
constexpr std::size_t energy = 2;
constexpr std::size_t enthalpy = 3;
constexpr std::size_t potentials = 4;

template <class Gas>
struct AllAt {
  Gas gas;

  // From the concentrations, and then the temperature.
  template <class Real, std::size_t M>
  SmallVector<Real, M + 3> operator()(const SmallVector<Real, M>& x) const {
    SmallVector<Real, M - 1> rho;
    for (std::size_t i = 0; i + 1 < M; ++i) { rho[i] = x[i]; }
    const auto fluid = gas.evaluate(prop::pressure + prop::entropy + prop::internal_energy +
                                        prop::enthalpy + prop::chemical_potential,
                                    rho, x[M - 1]);
    SmallVector<Real, M + 3> all;
    all[pressure] = fluid.pressure();
    all[entropy] = fluid.entropy();
    all[energy] = fluid.internal_energy();
    all[enthalpy] = fluid.enthalpy();
    for (std::size_t i = 0; i + 1 < M; ++i) { all[potentials + i] = fluid.chemical_potential()[i]; }
    return all;
  }
};

template <class Real, std::size_t N>
SmallVector<Real, N + 1> joined(const SmallVector<Real, N>& rho, const Real& T) {
  SmallVector<Real, N + 1> x;
  for (std::size_t i = 0; i < N; ++i) { x[i] = rho[i]; }
  x[N] = T;
  return x;
}

const suite<"thermodynamic consistency"> consistency_suite = [] {
  tag("fn:ansatz::eos::EquationOfState::evaluate") / "energies and potentials fit together"_test =
      []<class Fluid>() {
        for_some_types([]<class Real>() {
          for_points<Real, Fluid>(
              []<std::size_t N>(const temperature_points::Point<Real, N>& point) {
                const auto fluid = Fluid::gas().evaluate(everything, point.rho, point.T);
                for (int lane = 0; lane < lanes<Real>; ++lane) {
                  const auto at = [&](const Real& x) { return lane_of(x, lane); };
                  const double heat = at(point.T) * at(fluid.entropy());
                  const double free = at(fluid.helmholtz_energy());
                  expect_sum<Real>(at(fluid.internal_energy()), {free, heat}, "energy");
                  expect_sum<Real>(at(fluid.enthalpy()), {free, heat, at(fluid.pressure())},
                                   "enthalpy");
                  double gibbs = 0;
                  double size = 0;
                  for (std::size_t i = 0; i < N; ++i) {
                    const double part = at(point.rho[i]) * at(fluid.chemical_potential()[i]);
                    gibbs += part;
                    size += std::abs(part);
                  }
                  expect_sum<Real>(at(fluid.pressure()), {gibbs, -free}, "pressure", size);
                }
              });
        });
      } | fluids::all{};

  tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "first derivatives agree with differences of the energy"_test = []<class Fluid>() {
    for_points<double, Fluid>([]<std::size_t N>(
                                  const temperature_points::Point<double, N>& point) {
      const auto gas = Fluid::gas();
      const auto fluid = gas.evaluate(everything, point.rho, point.T);
      // Along a direction, with steps of a thousandth of it.
      const auto slope = [&](const SmallVector<double, N>& change, double change_of_T) {
        const auto at = [&](double step) {
          SmallVector<double, N> rho = point.rho;
          for (std::size_t i = 0; i < N; ++i) { rho[i] += 1e-3 * step * change[i]; }
          return gas
              .evaluate(prop::helmholtz_energy, rho, point.T + 1e-3 * step * change_of_T)
              .helmholtz_energy();
        };
        return (8 * (at(1) - at(-1)) - (at(2) - at(-2))) / 12e-3;
      };
      const double size = std::abs(fluid.helmholtz_energy()) + point.T * std::abs(fluid.entropy());
      const double allowed = 1e-10 * size;
      expect(approx(slope({}, point.T), -point.T * fluid.entropy(), allowed)) << "entropy";
      expect(approx(slope(point.rho, 0), fluid.helmholtz_energy() + fluid.pressure(), allowed))
          << "pressure";
      for (std::size_t i = 0; i < N; ++i) {
        SmallVector<double, N> change{};
        change[i] = point.rho[i];
        expect(approx(slope(change, 0), point.rho[i] * fluid.chemical_potential()[i], allowed))
            << "chemical potential" << i;
      }
    });
  } | fluids::all{};

  tag("fn:ansatz::eos::EquationOfState::evaluate") / tag("fn:ansatz::core::jvp") /
      "second derivatives fit together"_test = []<class Fluid>() {
    for_some_types([]<class Real>() {
      for_points<Real, Fluid>([]<std::size_t N>(const temperature_points::Point<Real, N>& point) {
        const AllAt<decltype(Fluid::gas())> all_at{Fluid::gas()};
        const auto x = joined(point.rho, point.T);
        std::array<SmallVector<Real, N + 4>, N + 1> slopes;  // by each concentration and T
        for (std::size_t j = 0; j <= N; ++j) {
          SmallVector<Real, N + 1> direction;
          direction[j] = 1;
          slopes[j] = core::jvp(all_at, x, direction).derivative;
        }
        const auto values = all_at(x);
        const auto heat_capacity =
            all_at.gas.evaluate(prop::heat_capacity_v, point.rho, point.T).heat_capacity_v();
        for (int lane = 0; lane < lanes<Real>; ++lane) {
          const double T = lane_of(point.T, lane);
          const double cv = lane_of(heat_capacity, lane);
          const auto slope = [&](std::size_t property, std::size_t by) {
            return lane_of(slopes[by][property], lane);
          };
          // Energies cancel in the derivative of the entropy, so this is how exact it can be.
          const double size = std::abs(lane_of(values[energy], lane)) / T;
          expect_sum<Real>(slope(energy, N), {cv}, "energy by T", size);
          expect_sum<Real>(T * slope(entropy, N), {cv}, "entropy by T", size);

          // Gibbs-Duhem: dp = S dT + sum of rho_i dmu_i.
          for (std::size_t j = 0; j <= N; ++j) {
            if (j < N && lane_of(point.rho[j], lane) < trace) { continue; }
            double sum = 0;
            double sizes = 0;
            for (std::size_t i = 0; i < N; ++i) {
              const double part = lane_of(point.rho[i], lane) * slope(potentials + i, j);
              sum += part;
              sizes += std::abs(part);
            }
            const double heating = j == N ? lane_of(values[entropy], lane) : 0;
            expect_sum<Real>(slope(pressure, j), {heating, sum}, "Gibbs-Duhem", sizes);
          }

          // The order of two derivatives of the energy does not matter.
          for (std::size_t j = 0; j < N; ++j) {
            const double potential = std::abs(lane_of(values[potentials + j], lane)) / T;
            expect_sum<Real>(slope(entropy, j), {-slope(potentials + j, N)}, "T and a species",
                             potential);
            for (std::size_t i = 0; i < j; ++i) {
              expect_sum<Real>(slope(potentials + i, j), {slope(potentials + j, i)}, "two species",
                               eos::gas_constant * T * 1e-3);
            }
          }
        }
      });
    });
  } | fluids::all{};

  // From what they mean: how fast the enthalpy rises if the gas expands at constant pressure, and
  // how fast the pressure rises with the density at constant entropy per mole.
  tag("fn:ansatz::eos::EquationOfState::evaluate") / tag("fn:ansatz::core::jvp") /
      "heating at constant pressure, and sound"_test = []<class Fluid>() {
    for_some_types([]<class Real>() {
      for_points<Real, Fluid>([]<std::size_t N>(const temperature_points::Point<Real, N>& point) {
        const AllAt<decltype(Fluid::gas())> all_at{Fluid::gas()};
        const auto x = joined(point.rho, point.T);
        const auto values = all_at(x);
        const auto by_T = core::jvp(all_at, x, joined(SmallVector<Real, N>{}, point.T)).derivative;
        const auto by_scale = core::jvp(all_at, x, joined(point.rho, Real(0))).derivative;
        const auto fluid =
            all_at.gas.evaluate(prop::heat_capacity_p + prop::sound_speed, point.rho, point.T);
        for (int lane = 0; lane < lanes<Real>; ++lane) {
          const auto at = [&](const Real& number) { return lane_of(number, lane); };
          // Derivative of a property along both, less what comes from the larger amount.
          const auto along = [&](std::size_t property, double heating, double compression) {
            return at(by_T[property]) * heating +
                   (at(by_scale[property]) - at(values[property])) * compression;
          };
          const double T = at(point.T);
          const double size = std::abs(at(values[enthalpy]) / T);
          const double expansion = -at(by_T[pressure]) / at(by_scale[pressure]);
          const double at_constant_pressure = along(enthalpy, 1, expansion) / T;
          expect_sum<Real>(at(fluid.heat_capacity_p()), {at_constant_pressure}, "c_p", size);

          const double heating =
              (at(values[entropy]) - at(by_scale[entropy])) / at(by_T[entropy]);
          double density = 0;
          for (std::size_t i = 0; i < N; ++i) {
            density += at(point.rho[i]) * all_at.gas.molar_masses()[i];
          }
          const double stiffness = at(by_scale[pressure]) + heating * at(by_T[pressure]);
          expect_sum<Real>(density * std::pow(at(fluid.sound_speed()), 2), {stiffness}, "sound");
        }
      });
    });
  } | fluids::all{};

  tag("fn:ansatz::eos::EquationOfState::evaluate") / "every dilute fluid is an ideal gas"_test =
      []<class Fluid>() {
        for_points<double, Fluid>([]<std::size_t N>(
                                      const temperature_points::Point<double, N>& point) {
          const SmallVector<double, N> thin = 1e-9 * point.rho;
          double c = 0;
          for (std::size_t i = 0; i < N; ++i) { c += thin[i]; }
          const auto fluid = Fluid::gas().evaluate(prop::pressure, thin, point.T);
          expect(approx(fluid.pressure() / (c * eos::gas_constant * point.T), 1, 1e-8));
        });
      } | fluids::all{};
};
}  // namespace

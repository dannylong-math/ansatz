// The Jacobian of the rates, compared with differences, and the linear systems made from it.

#include <algorithm>
#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/equation.hpp>
#include <ansatz/chem/kinetics.hpp>
#include <ansatz/chem/mechanism.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/eos/temperature_from_energy.hpp>
#include <ansatz/linalg/small_lu.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/nonlin/point_solve.hpp>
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
using ansatz::linalg::SmallMatrix;
using ansatz::linalg::SmallVector;
using property_checks::is_single;
using property_checks::lane_of;
using property_checks::lanes;
using property_checks::per_lane;
using random_states::Generator;
using random_states::State;

using number_types = std::tuple<double, float, core::Simd<double, 4>, core::Simd<float, 8>>;

double sum(const SmallVector<double, 7>& x) { return x.dot({1, 1, 1, 1, 1, 1, 1}); }

// Calls check(gas, kinetics) for each gas and each form of the rates.
template <class Check>
void for_all_kinetics(const Check& check) {
  const auto mechanism = hydrogen::mechanism();
  const auto both_forms = [&](const auto& gas) {
    check(gas, chem::Kinetics{mechanism, mass_action::concentration});
    check(gas, chem::Kinetics{mechanism, mass_action::activity});
  };
  both_forms(hydrogen::ideal_gas());
  both_forms(hydrogen::real_gas());
}

// For rate constants that depend on the pressure. They are not smooth where M is absent, and at the
// pressures of tables, so these are elsewhere.
const std::array pressure_states{
    State{.rho = {5, 3, 2, 0.1, 0.05, 0.02, 20}, .T = 1500},
    State{.rho = {0.05, 0.03, 0.02, 0.01, 0.01, 0.02, 0.2}, .T = 800},
    State{.rho = {900, 500, 1200, 20, 5, 0, 3000}, .T = 2500},
    State{.rho = {0, 0, 40, 0, 0, 0, 0}, .T = 3000},
};

// One state in each lane.
template <class Real>
struct Lanes {
  std::array<State, lanes<Real>> states;

  // In turn in equilibrium, with a slightly negative concentration as on the way to the solution of
  // an implicit step, and anywhere, also with absent species.
  template <class Gas>
  Lanes(const Gas& gas, Generator& random, int repetition) {
    for (State& state : states) {
      state = repetition % 3 == 0 ? random.in_equilibrium(gas) : random.any();
      if (repetition % 3 == 1) {
        const auto negative = static_cast<std::size_t>(repetition / 3) % 7;
        state.rho[negative] = 0;
        state.rho[negative] = -0.01 * sum(state.rho);
      }
    }
  }
  // Those above, beginning with one of them.
  explicit Lanes(std::size_t first) {
    for (State& state : states) { state = pressure_states[first++ % pressure_states.size()]; }
  }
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

// Compares column j with the difference of fourth order of rates(shift), in double.
template <class Real, class Rates>
void expect_column(const SmallMatrix<Real, 7, 8>& matrix, std::size_t j, int lane,
                   const Rates& rates, double step, double rounding) {
  const auto far_up = rates(2 * step);
  const auto up = rates(step);
  const auto down = rates(-step);
  const auto far_down = rates(-2 * step);
  std::array<double, 7> want{};
  double largest = 0;
  for (std::size_t i = 0; i < 7; ++i) {
    want[i] = (8 * (up[i] - down[i]) - (far_up[i] - far_down[i])) / (12 * step);
    largest = std::max(largest, std::abs(want[i]));
  }
  const double tolerance = (is_single<Real> ? 2e-3 : 1e-6) * largest + rounding / step + 1e-30;
  for (std::size_t i = 0; i < 7; ++i) {
    expect(core::is_finite(lane_of(matrix[i, j], lane)));
    expect(approx(lane_of(matrix[i, j], lane), want[i], tolerance))
        << "species" << i << "by" << j << "lane" << lane;
  }
}

// That of the largest rate, before both directions cancel. Errors of the Jacobian are smaller than
// what this makes of a difference with a step of 1/1000.
template <class Real, class Gas, class Kinetics>
double rounding_error(const Gas& gas, const Kinetics& kinetics, const State& at) {
  const auto rates = kinetics.reaction_rates(gas, at.rho, at.T);
  double largest = 0;
  for (std::size_t r = 0; r < rates.forward.size(); ++r) {
    largest = std::max({largest, std::abs(rates.forward[r]), std::abs(rates.reverse[r])});
  }
  return (is_single<Real> ? 1e-7 : 1e-13) * largest;
}

// These compare the Jacobians with differences. Not inlined, as Clang can crash at -O1 if one
// function holds many Jacobians.
template <class Real, class Gas, class Kinetics>
[[gnu::noinline]] void expect_jacobian(const Gas& gas, const Kinetics& kinetics,
                                       const Lanes<Real>& states) {
  const SmallMatrix<Real, 7, 8> matrix = kinetics.jacobian(gas, states.rho(), states.T());
  for (int lane = 0; lane < lanes<Real>; ++lane) {
    const State& at = states[lane];
    const double rounding = rounding_error<Real>(gas, kinetics, at);
    for (std::size_t j = 0; j < 7; ++j) {
      // The formulas also hold for negative concentrations.
      const auto rates = [&](double shift) {
        auto rho = at.rho;
        rho[j] += shift;
        return kinetics.production_rates(gas, rho, at.T);
      };
      expect_column(matrix, j, lane, rates, 1e-3 * sum(at.rho), rounding);
    }
    const auto rates = [&](double shift) {
      return kinetics.production_rates(gas, at.rho, at.T + shift);
    };
    expect_column(matrix, 7, lane, rates, 1e-3 * at.T, rounding);
  }
}

template <class Real, class Gas, class Kinetics>
[[gnu::noinline]] void expect_jacobian_by_energy(const Gas& gas, const Kinetics& kinetics,
                                                 const Lanes<Real>& states) {
  const SmallMatrix<Real, 7, 8> matrix =
      kinetics.jacobian_by_energy(gas, states.rho(), states.T());
  for (int lane = 0; lane < lanes<Real>; ++lane) {
    const State& at = states[lane];
    const auto fluid =
        gas.evaluate(eos::prop::internal_energy + eos::prop::heat_capacity_v, at.rho, at.T);
    const double energy = fluid.internal_energy();
    const double rounding = rounding_error<Real>(gas, kinetics, at);
    const auto rates_at = [&](const SmallVector<double, 7>& rho, double e) {
      double T = at.T;
      const eos::TemperatureRange range{.lower = 200, .upper = 6000};
      expect(eos::temperature_from_energy(gas, rho, e, range, T) ==
             ansatz::nonlin::PointSolveError::none);
      return kinetics.production_rates(gas, rho, T);
    };
    // Small steps, as the energy of a radical changes the temperature by much.
    for (std::size_t j = 0; j < 7; ++j) {
      const auto rates = [&](double shift) {
        auto rho = at.rho;
        rho[j] += shift;
        return rates_at(rho, energy);
      };
      expect_column(matrix, j, lane, rates, 3e-5 * sum(at.rho), rounding);
    }
    const auto rates = [&](double shift) { return rates_at(at.rho, energy + shift); };
    expect_column(matrix, 7, lane, rates, 1e-3 * at.T * fluid.heat_capacity_v(), rounding);
  }
}

// A gas that does not know its pressure.
struct GasWithoutPressure {
  static constexpr std::size_t component_count = 7;
  template <unsigned Mask, class Real>
    requires(!eos::Properties<Mask>::contains(eos::prop::pressure))
  auto evaluate(eos::Properties<Mask> wanted, const SmallVector<Real, 7>& rho,
                const Real& T) const {
    return hydrogen::ideal_gas().evaluate(wanted, rho, T);
  }
};
template <class Kinetics>
concept HasJacobiansWithoutPressure =
    requires(const Kinetics& kinetics, const SmallVector<double, 7>& rho) {
      kinetics.jacobian(GasWithoutPressure(), rho, 1500.0);
      kinetics.jacobian_by_energy(GasWithoutPressure(), rho, 1500.0);
    };
template <class Kinetics>
concept HasAnyJacobianWithoutPressure =
    requires(const Kinetics& kinetics, const SmallVector<double, 7>& rho) {
      kinetics.jacobian(GasWithoutPressure(), rho, 1500.0);
    } || requires(const Kinetics& kinetics, const SmallVector<double, 7>& rho) {
      kinetics.jacobian_by_energy(GasWithoutPressure(), rho, 1500.0);
    };

const suite<"rate Jacobian"> rate_jacobian_suite = [] {
  tag("fn:ansatz::chem::Kinetics::jacobian") /
      "it matches differences by concentrations and temperature"_test = []<class Real>() {
    for_all_kinetics([](const auto& gas, const auto& kinetics) {
      Generator random;
      for (int repetition = 0; repetition < 30; ++repetition) {
        expect_jacobian(gas, kinetics, Lanes<Real>(gas, random, repetition));
      }
    });
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::jacobian_by_energy") /
      "it matches differences by concentrations and energy"_test = []<class Real>() {
    for_all_kinetics([](const auto& gas, const auto& kinetics) {
      Generator random;
      for (int repetition = 0; repetition < 30; ++repetition) {
        expect_jacobian_by_energy(gas, kinetics, Lanes<Real>(gas, random, repetition));
      }
    });
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::jacobian") /
      tag("fn:ansatz::chem::Kinetics::jacobian_by_energy") /
      "both match differences for rates that depend on the pressure"_test = []<class Real>() {
    const auto check = [](const auto& gas, const auto& kinetics) {
      for (std::size_t first = 0; first < pressure_states.size(); ++first) {
        expect_jacobian(gas, kinetics, Lanes<Real>(first));
        expect_jacobian_by_energy(gas, kinetics, Lanes<Real>(first));
      }
    };
    // Not all combinations, as these take long to compile.
    const auto mechanism = pressure_dependent::mechanism();
    check(hydrogen::ideal_gas(), chem::Kinetics{mechanism});
    check(hydrogen::real_gas(), chem::Kinetics{mechanism, mass_action::activity});
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::jacobian") /
      tag("fn:ansatz::chem::Kinetics::jacobian_by_energy") /
      "both are finite and right without any colliders"_test = []<class Real>() {
    // All rates are 0 here, so that the temperature does not matter. Only a little H2O would let
    // the reaction happen. The reverse reaction is slower by 1e-20.
    const auto check = [](const auto& gas, const auto& kinetics) {
      const SmallVector<Real, 7> rho(SmallVector<double, 7>{8, 4, 0, 0.1, 0.05, 0.02, 15});
      // By the formula, see rate_derivatives.hpp.
      const double want = is_single<Real> ? 0.62269689096002152 : 0.62838159539798442;
      const double tolerance = (is_single<Real> ? 1e-4 : 1e-10) * want;
      for (const auto& matrix : {kinetics.jacobian(gas, rho, Real(1100)),
                                 kinetics.jacobian_by_energy(gas, rho, Real(1100))}) {
        for (std::size_t j = 0; j < 8; ++j) {
          const double slope = j == hydrogen::H2O.index ? want : 0;
          expect(approx(lane_of(matrix[hydrogen::OH.index, j], 0), slope, tolerance)) << j;
          for (std::size_t i = 0; i < 7; ++i) {
            expect(core::all_of(core::is_finite(matrix[i, j]))) << i << "by" << j;
          }
        }
      }
    };
    const chem::Kinetics kinetics{chem::Mechanism{
        chem::reaction<hydrogen::H + hydrogen::O (+chem::M) <=> hydrogen::OH (+chem::M)>(
            pressure_dependent::troe_4, pressure_dependent::only_H2O)}};
    check(hydrogen::ideal_gas(), kinetics);
    check(hydrogen::real_gas(), kinetics);
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::jacobian") /
      tag("fn:ansatz::chem::Kinetics::jacobian_by_energy") /
      "only mechanisms with tables of pressures need the pressure of the gas"_test = [] {
    const chem::Kinetics with_table{pressure_dependent::mechanism()};
    const chem::Kinetics without{hydrogen::mechanism()};
    expect(HasJacobiansWithoutPressure<decltype(without)>);
    expect(not HasAnyJacobianWithoutPressure<decltype(with_table)>);
  };

  tag("fn:ansatz::chem::Kinetics::jacobian") /
      tag("fn:ansatz::chem::Kinetics::jacobian_by_energy") /
      "a mechanism may have many species"_test = [] {
    // The compiler limits the length of some expressions, here for matrices of 2048 numbers.
    constexpr std::size_t N = 50;
    constexpr auto names = chem::species<N>();
    const chem::Kinetics kinetics{chem::Mechanism{
        chem::reaction<std::get<0>(names) <=> std::get<N - 1>(names)>(chem::Arrhenius({.A = 7}))}};
    // Without a difference between the species, both directions are equally fast.
    std::array<eos::ConstantHeatCapacitySpecies, N> species;
    species.fill({.molar_mass = 0.02, .heat_capacity = 30});
    const eos::EquationOfState gas{eos::ConstantHeatCapacity{species}};
    SmallVector<double, N> rho;
    for (std::size_t i = 0; i < N; ++i) { rho[i] = 3; }
    for (const auto& matrix :
         {kinetics.jacobian(gas, rho, 500), kinetics.jacobian_by_energy(gas, rho, 500)}) {
      for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j <= N; ++j) {
          double want = 0;
          if (i % (N - 1) == 0 && j % (N - 1) == 0) { want = i == j ? -7 : 7; }
          expect(approx(matrix[i, j], want, 1e-12)) << i << j;
        }
      }
    }
  };

  tag("fn:ansatz::chem::Kinetics::jacobian") /
      tag("fn:ansatz::chem::Kinetics::jacobian_by_energy") /
      "implicit steps of any size give linear systems that can be solved"_test = []<class Real>() {
    constexpr double epsilon = is_single<Real> ? 1.2e-7 : 2.3e-16;
    for_all_kinetics([](const auto& gas, const auto& kinetics) {
      Generator random;
      for (int repetition = 0; repetition < 30; ++repetition) {
        const Lanes<Real> states(gas, random, repetition);
        for (const auto& slopes : {kinetics.jacobian(gas, states.rho(), states.T()),
                                   kinetics.jacobian_by_energy(gas, states.rho(), states.T())}) {
          Real fastest = 0;  // [1/s]
          for (std::size_t i = 0; i < 7; ++i) {
            for (std::size_t j = 0; j < 7; ++j) {
              fastest = core::max(fastest, core::abs(slopes[i, j]));
            }
          }
          // From far below the shortest time of the reactions to where rounding errors take over.
          for (const double size : {1e-6, 1e-2, 1.0, 1e2, 1e4, 1e12}) {
            if (is_single<Real> && size > 1e4) { continue; }
            const Real dt = Real(size) / fastest;
            SmallMatrix<Real, 7, 7> a;
            for (std::size_t i = 0; i < 7; ++i) {
              for (std::size_t j = 0; j < 7; ++j) {
                a[i, j] = Real(i == j ? 1 : 0) - dt * slopes[i, j];
              }
            }
            const SmallVector<Real, 7> b = states.rho();
            SmallVector<Real, 7> x;
            ansatz::linalg::SmallLU<Real, 7> lu;
            expect(not core::any_of(lu.factorize(a))) << "size" << size << fatal;
            lu.solve(b, x);
            for (int lane = 0; lane < lanes<Real>; ++lane) {
              double largest = 0;
              for (std::size_t i = 0; i < 7; ++i) {
                largest = std::max(
                    {largest, std::abs(lane_of(x[i], lane)), std::abs(lane_of(b[i], lane))});
              }
              const double tolerance = 100 * epsilon * (1 + size) * largest;
              SmallVector<double, 7> change;  // from b to x
              for (std::size_t i = 0; i < 7; ++i) {
                double product = 0;
                for (std::size_t j = 0; j < 7; ++j) {
                  product += lane_of(a[i, j], lane) * lane_of(x[j], lane);
                }
                expect(approx(product, lane_of(b[i], lane), tolerance)) << "size" << size;
                change[i] = lane_of(x[i], lane) - lane_of(b[i], lane);
              }
              // Reactions keep the atoms, and so does a step made of their derivatives.
              for (const auto& atoms : hydrogen::atoms) {
                double sum = 0;
                for (std::size_t i = 0; i < 7; ++i) { sum += atoms[i] * change[i]; }
                expect(approx(sum, 0.0, tolerance)) << "size" << size;
              }
            }
          }
        }
      }
    });
  } | number_types{};
};
}  // namespace

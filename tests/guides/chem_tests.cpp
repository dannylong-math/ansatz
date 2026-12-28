// The code shown in website/src/content/docs/guides/chem.mdx, between the markers //! [tag].

#include <boost/ut.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>

#include "../chem/hydrogen.hpp"
#include "../chem/hydrogen_reference.hpp"

//! [mechanism]
#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/equation.hpp>
#include <ansatz/chem/mechanism.hpp>

namespace chem = ansatz::chem;
using chem::Arrhenius;
using chem::M;
using chem::reaction;

const auto [H2, O2, H2O, OH, H, O, N2] = chem::species<7>();

// Some reactions of hydrogen with oxygen, from NASA TP-2791.
auto burning_hydrogen() {
  return chem::Mechanism{
      reaction<H + O2 <=> OH + O>(Arrhenius({.A = 2.6e8, .b = 0, .Ea = 70291})),
      reaction<O + H2 <=> OH + H>(Arrhenius({.A = 1.8e4, .b = 1, .Ea = 37238})),
      reaction<OH + H2 <=> H2O + H>(Arrhenius({.A = 2.2e7, .b = 0, .Ea = 21548})),
      reaction<2 * H + M <=> H2 + M>(Arrhenius({.A = 6.4e5, .b = -1, .Ea = 0}),
                                     {{H2, 2}, {H2O, 6}}),
  };
}
//! [mechanism]

//! [rates]
#include <ansatz/chem/check_masses.hpp>
#include <ansatz/chem/kinetics.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/linalg/small_vector.hpp>

namespace core = ansatz::core;
namespace linalg = ansatz::linalg;

// Create it once, outside of kernels.
template <class Gas>
auto kinetics_of_hydrogen(const Gas& gas) {
  const auto mechanism = burning_hydrogen();
  chem::check_masses(mechanism, gas);  // stops if something is wrong
  return chem::Kinetics{mechanism};
}

// What the reactions add to the mass of each species [kg/(m^3 s)].
template <class Kinetics, class Gas, class Real>
core::EvaluationError mass_sources(const Kinetics& kinetics, const Gas& gas,
                                   const linalg::SmallVector<Real, 7>& rho, Real T,
                                   linalg::SmallVector<Real, 7>& sources) {
  if (!core::all_of(gas.is_valid(rho, T))) return core::EvaluationError::invalid_state;
  sources = kinetics.production_rates(gas, rho, T);  // [mol/(m^3 s)]
  for (std::size_t i = 0; i < 7; ++i) sources[i] *= Real(gas.molar_masses()[i]);
  return core::EvaluationError::none;
}
//! [rates]

//! [pressure]
#include <ansatz/chem/falloff.hpp>
#include <ansatz/chem/plog.hpp>

// Reactions whose rate constants depend on the pressure. These numbers are only examples.
auto pressure_dependent() {
  return chem::Mechanism{
      reaction<H + OH (+M) <=> H2O (+M)>(chem::Troe({
                                             .low = {.A = 2.2e10, .b = -2, .Ea = 0},
                                             .high = {.A = 1e8, .b = 0, .Ea = 500},
                                             .a = 0.7,
                                             .T3 = 100,
                                             .T1 = 1800,
                                             .T2 = 5000,
                                         }),
                                         {{H2, 2}, {H2O, 6}}),
      reaction<O + H2 <=> OH + H>(chem::Plog({
          {.p = 1e4, .A = 1.8e3, .b = 1, .Ea = 30000},
          {.p = 1e5, .A = 1.8e4, .b = 1, .Ea = 37000},
          {.p = 1e6, .A = 2.5e5, .b = 0.8, .Ea = 42000},
      })),
  };
}
//! [pressure]

//! [dense]
auto dense_kinetics() {
  return chem::Kinetics{burning_hydrogen(), chem::mass_action::activity};
}
//! [dense]

//! [jacobian]
#include <ansatz/core/derivatives.hpp>

// Derivatives of the production rates of 7 species by their concentrations and the temperature.
template <class Kinetics, class Gas, class Real>
auto rate_jacobian(const Kinetics& kinetics, const Gas& gas,
                   const linalg::SmallVector<Real, 8>& state) {
  const auto rates = [&](const linalg::SmallVector<Real, 8>& x) {
    linalg::SmallVector<Real, 7> rho;
    for (std::size_t i = 0; i < 7; ++i) rho[i] = x[i];
    return kinetics.production_rates(gas, rho, x[7]);
  };
  return core::jacobian(rates, state);  // [i][j] is that of species i by variable j
}
//! [jacobian]

namespace {
using namespace boost::ut;

using number_types = std::tuple<double, core::Simd<double, 4>>;
using Vector = linalg::SmallVector<double, 7>;

const Vector rho{5, 3, 2, 0.1, 0.05, 0.02, 20};

const suite<"chem guide"> chem_guide_suite = [] {
  tag("fn:ansatz::chem::Kinetics::production_rates") / "sources of mass"_test = []<class Real>() {
    const auto gas = hydrogen::ideal_gas();
    const auto kinetics = kinetics_of_hydrogen(gas);
    const linalg::SmallVector<Real, 7> amounts(rho);
    linalg::SmallVector<Real, 7> sources;
    expect(mass_sources(kinetics, gas, amounts, Real(1500), sources) ==
           core::EvaluationError::none);
    // Water comes from the third reaction, the fourth in the reference, whose numbers have more
    // digits.
    const auto& reference = hydrogen_reference::ideal[0];
    const double want = (reference.forward[3] - reference.reverse[3]) * 0.01801528;
    expect(core::all_of(core::abs(sources[H2O.index] - Real(want)) < Real(1e-4 * want)));
    expect(core::all_of(sources[N2.index] == Real(0)));

    expect(mass_sources(kinetics, gas, amounts, Real(100), sources) ==
           core::EvaluationError::invalid_state);
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::reaction_rates") /
      "rate constants that depend on the pressure"_test = []<class Real>() {
    const auto gas = hydrogen::ideal_gas();
    const auto mechanism = pressure_dependent();
    chem::check_masses(mechanism, gas);
    // The rate constant of each reaction in a gas compressed by a factor.
    const auto constants = [&](double factor) {
      const Vector amounts(factor * rho);
      const auto rates =
          chem::Kinetics{mechanism}.reaction_rates(gas, linalg::SmallVector<Real, 7>(amounts), 1500);
      const Real by_falloff = rates.forward[0] / Real(amounts[H.index] * amounts[OH.index]);
      const Real by_table = rates.forward[1] / Real(amounts[O.index] * amounts[H2.index]);
      return std::array{by_falloff, by_table};
    };
    const auto is = [](const Real& got, double want, double relative = 1e-6) {
      return core::all_of(core::abs(got / Real(want) - 1) < Real(relative));
    };
    // At both limits, by the formula of Arrhenius. The factor after Troe is not quite 1 there. The
    // concentration of M is 45.17 mol/m^3, before the gas is compressed.
    const auto thin = constants(1e-9);
    expect(is(thin[0], 2.2e10 / (1500.0 * 1500.0) * 45.17e-9, 0.1));
    expect(is(thin[1], 1.8e3 * 1500 * std::exp(-30000 / (8.314462618 * 1500))));
    const auto dense = constants(1e9);
    expect(is(dense[0], 1e8 * std::exp(-500 / (8.314462618 * 1500)), 0.1));
    expect(is(dense[1], 2.5e5 * std::pow(1500, 0.8) * std::exp(-42000 / (8.314462618 * 1500))));
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::production_rates") /
      "the Jacobian in a dense gas"_test = []<class Real>() {
    const auto gas = hydrogen::real_gas();
    const auto kinetics = dense_kinetics();
    linalg::SmallVector<double, 8> state;
    for (std::size_t i = 0; i < 7; ++i) { state[i] = 100 * rho[i]; }
    state[7] = 1500;
    const auto matrix = rate_jacobian(kinetics, gas, linalg::SmallVector<Real, 8>(state));
    const auto at = [&](double T) {
      return kinetics.production_rates(gas, Vector(100 * rho), T)[H2O.index];
    };
    const double slope = (at(1500.1) - at(1499.9)) / 0.2;
    expect(
        core::all_of(core::abs(matrix[H2O.index][7] - Real(slope)) < Real(1e-6 * std::abs(slope))));
  } | number_types{};
};
}  // namespace

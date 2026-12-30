#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/equation.hpp>
#include <ansatz/chem/falloff.hpp>
#include <ansatz/chem/mechanism.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <boost/ut.hpp>
#include <cmath>
#include <limits>
#include <tuple>

#include "pressure_dependent.hpp"
#include "pressure_dependent_reference.hpp"

namespace {
using namespace boost::ut;
namespace chem = ansatz::chem;
namespace core = ansatz::core;
namespace reference = pressure_dependent_reference;
using chem::M;

using number_types = std::tuple<double, float, core::Simd<double, 4>, core::Simd<float, 8>>;

template <class Real>
constexpr double relative = sizeof(core::reduce(Real(0))) == sizeof(float) ? 1e-5 : 1e-13;

const auto [A2, A, B] = chem::species<3>();

// The equation has (+M) exactly if the rate constant has limits, as in tables.
template <chem::Equation equation, class Rate>
constexpr bool can_react = requires(const Rate& rate) { chem::reaction<equation>(rate); };
static_assert(can_react<A2 (+M) <=> 2 * A (+M), chem::Lindemann>);
static_assert(can_react<A2 (+M) <=> 2 * A (+M), chem::Troe>);
static_assert(not can_react<A2 + M <=> 2 * A + M, chem::Lindemann>);
static_assert(not can_react<A2 + M <=> 2 * A + M, chem::Troe>);
static_assert(not can_react<A2 <=> 2 * A, chem::Lindemann>);
static_assert(not can_react<A2 <=> 2 * A, chem::Troe>);
static_assert(can_react<A2 (+M) <=> 2 * A (+M), chem::ChemicallyActivated<chem::Troe>>);
static_assert(not can_react<A2 <=> 2 * A, chem::ChemicallyActivated<chem::Troe>>);

// The same with efficiencies.
template <chem::Equation equation, class Rate>
constexpr bool takes_efficiencies =
    requires(const Rate& rate) { chem::reaction<equation>(rate, {{B, 2}}); };
static_assert(takes_efficiencies<A2 (+M) <=> 2 * A (+M), chem::Lindemann>);
static_assert(not takes_efficiencies<A2 + M <=> 2 * A + M, chem::Lindemann>);

// The rate constant with the concentration of the colliders, as tables of k(T, p) have it.
template <class Real, class Rate>
Real rate_constant(const Rate& rate, double T, double colliders) {
  const chem::RateConditions<Real> at{Real(T)};
  return Real(colliders) * core::exp(rate.log_rate_constant(at, Real(colliders)));
}

template <class Real>
void expect_close(const Real& got, double want, double T, double colliders) {
  expect(core::all_of(core::abs(got / Real(want) - 1) <= Real(relative<Real>)))
      << "k=" << want << "T=" << T << "M=" << colliders << "got" << core::reduce(got);
}

const suite<"falloff"> falloff_suite = [] {
  tag("fn:ansatz::chem::Lindemann") /
      "rate constants after Lindemann match known ones between both limits"_test =
      []<class Real>() {
        for (const auto& at : reference::falloff) {
          expect_close(rate_constant<Real>(pressure_dependent::lindemann, at.T, at.colliders),
                       at.lindemann, at.T, at.colliders);
        }
      } |
      number_types{};

  tag("fn:ansatz::chem::Troe") /
      "rate constants after Troe match known ones between both limits"_test = []<class Real>() {
    for (const auto& at : reference::falloff) {
      expect_close(rate_constant<Real>(pressure_dependent::troe_3, at.T, at.colliders), at.troe_3,
                   at.T, at.colliders);
      expect_close(rate_constant<Real>(pressure_dependent::troe_4, at.T, at.colliders), at.troe_4,
                   at.T, at.colliders);
    }
  } | number_types{};

  tag("fn:ansatz::chem::Troe") / "is finite without any colliders"_test = []<class Real>() {
    // A negative concentration counts as none.
    for (const double colliders : {0.0, -1e4}) {
      const chem::RateConditions<Real> at{Real(1000)};
      const auto finite = [&](const auto& rate) {
        return core::all_of(core::is_finite(rate.log_rate_constant(at, Real(colliders))));
      };
      expect(finite(pressure_dependent::lindemann)) << colliders;
      expect(finite(pressure_dependent::troe_3)) << colliders;
      expect(finite(pressure_dependent::troe_4)) << colliders;
    }
  } | number_types{};

  tag("fn:ansatz::chem::ChemicallyActivated") /
      "is the limit at low pressure without any colliders"_test = []<class Real>() {
    const chem::ChemicallyActivated rate(
        chem::Lindemann({.low = {.A = 3}, .high = {.A = 5, .Ea = 1000}}));
    const chem::RateConditions<Real> at{Real(1000)};
    expect_close(core::exp(rate.log_rate_constant(at, Real(0))), 3, 1000, 0);
  } | number_types{};

  tag("fn:ansatz::chem::Troe") / "0 for T3 or T1 leaves out their terms"_test = []<class Real>() {
    // Fcent is then a exp(-T / T1), or (1 - a) exp(-T / T3): both 0.3 here. At a reduced pressure
    // of 1, k is k0 [M] F / 2, and F is 0.3004411054890774.
    const double T = 1000;
    const double decay = -T / std::log(0.6);
    const chem::Troe without_T3(
        {.low = {.A = 1}, .high = {.A = 1}, .a = 0.5, .T3 = 0, .T1 = decay});
    const chem::Troe without_T1(
        {.low = {.A = 1}, .high = {.A = 1}, .a = 0.5, .T3 = decay, .T1 = 0});
    expect_close(rate_constant<Real>(without_T3, T, 1), 0.1502205527445387, T, 1);
    expect_close(rate_constant<Real>(without_T1, T, 1), 0.1502205527445387, T, 1);
  } | number_types{};

  tag("fn:ansatz::chem::Troe") /
      "takes the extreme temperatures of tables"_test = []<class Real>() {
    for (const auto& [data, k, by_T, by_M] : pressure_dependent::extreme_troe) {
      // The terms of the second one nearly cancel.
      const double tolerance = relative<Real> * (data.a < 0 ? 100 : 1);
      const Real got = rate_constant<Real>(chem::Troe(data), 1000, 2);
      expect(core::all_of(core::abs(got / Real(k) - 1) <= Real(tolerance)))
          << "a=" << data.a << "T3=" << data.T3 << "T1=" << data.T1;
    }
  } | number_types{};

  tag("fn:ansatz::chem::Troe") / "rejects numbers that make no sense"_test = [] {
    const auto rejects = [](const auto& create) { return throws<core::FatalError>(create); };
    constexpr chem::ArrheniusData k{.A = 1};
    constexpr double infinity = std::numeric_limits<double>::infinity();
    expect(rejects([&] { chem::Lindemann({.low = k, .high = {}}); }))
        << "no limit at high pressure";
    expect(rejects([&] { chem::Lindemann({.low = {}, .high = k}); })) << "no limit at low pressure";
    expect(rejects([&] { chem::Troe({.low = k, .high = k, .T3 = 1, .T1 = 1}); })) << "no a";
    expect(rejects([&] { chem::Troe({.low = k, .high = k, .a = 1, .T1 = 1}); })) << "no T3";
    expect(rejects([&] { chem::Troe({.low = k, .high = k, .a = 1, .T3 = 1}); })) << "no T1";
    expect(rejects(
        [&] { chem::Troe({.low = k, .high = k, .a = 1, .T3 = 1, .T1 = 1, .T2 = infinity}); }));
    expect(rejects([&] { chem::Troe({.low = k, .high = k, .a = 1, .T3 = 1, .T1 = 1, .T2 = 0}); }))
        << "with or without the last term";
    expect(not rejects([&] { chem::Troe({.low = k, .high = k, .a = 1, .T3 = 1, .T1 = 1}); }));
  };
};
}  // namespace

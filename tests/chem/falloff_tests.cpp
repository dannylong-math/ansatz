#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/equation.hpp>
#include <ansatz/chem/falloff.hpp>
#include <ansatz/chem/mechanism.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <boost/ut.hpp>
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
static_assert(not can_react<A2 + M <=> 2 * A + M, chem::Lindemann>);
static_assert(not can_react<A2 <=> 2 * A, chem::Lindemann>);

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

  tag("fn:ansatz::chem::Lindemann") / "is finite without any colliders"_test = []<class Real>() {
    // A negative concentration counts as none.
    for (const double colliders : {0.0, -1e4}) {
      const chem::RateConditions<Real> at{Real(1000)};
      const Real log_k = pressure_dependent::lindemann.log_rate_constant(at, Real(colliders));
      expect(core::all_of(core::is_finite(log_k))) << colliders;
    }
  } | number_types{};

  tag("fn:ansatz::chem::Lindemann") / "rejects numbers that make no sense"_test = [] {
    const auto rejects = [](const auto& create) { return throws<core::FatalError>(create); };
    constexpr chem::ArrheniusData k{.A = 1};
    expect(rejects([&] { chem::Lindemann({.low = k, .high = {}}); }))
        << "no limit at high pressure";
    expect(rejects([&] { chem::Lindemann({.low = {}, .high = k}); })) << "no limit at low pressure";
    expect(not rejects([&] { chem::Lindemann({.low = k, .high = k}); }));
  };
};
}  // namespace

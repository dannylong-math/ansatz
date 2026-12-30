#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/plog.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <boost/ut.hpp>
#include <cstddef>
#include <limits>
#include <tuple>

#include "pressure_dependent.hpp"
#include "pressure_dependent_reference.hpp"

namespace {
using namespace boost::ut;
namespace chem = ansatz::chem;
namespace core = ansatz::core;
namespace reference = pressure_dependent_reference;

using number_types = std::tuple<double, float, core::Simd<double, 4>, core::Simd<float, 8>>;

template <class Real, class Rate>
Real rate_constant(const Rate& rate, double T, double p) {
  const chem::RateConditions<Real> at{Real(T)};
  return core::exp(rate.log_rate_constant(chem::PressureConditions<Real>(at, Real(p))));
}

template <class Real>
void expect_close(const Real& got, double want, double T, double p) {
  const double relative = sizeof(core::reduce(Real(0))) == sizeof(float) ? 1e-5 : 1e-13;
  expect(core::all_of(core::abs(got / Real(want) - 1) <= Real(relative)))
      << "k=" << want << "T=" << T << "p=" << p << "got" << core::reduce(got);
}

const suite<"plog"> plog_suite = [] {
  tag("fn:ansatz::chem::Plog") /
      "rate constants match known ones below, at, between and above the pressures"_test =
      []<class Real>() {
        for (const auto& at : reference::plog) {
          expect_close(rate_constant<Real>(pressure_dependent::plog_four, at.T, at.p), at.four,
                       at.T, at.p);
          expect_close(rate_constant<Real>(pressure_dependent::plog_sums, at.T, at.p), at.sums,
                       at.T, at.p);
        }
      } |
      number_types{};

  tag("fn:ansatz::chem::Plog") / "each lane has a pressure of its own"_test = [] {
    using Real = core::Simd<double, 4>;
    // The first four pressures at 300 K: below, at, and twice above the lowest one.
    const Real p([](int lane) { return reference::plog[static_cast<std::size_t>(lane)].p; });
    const Real want([](int lane) { return reference::plog[static_cast<std::size_t>(lane)].four; });
    const chem::PressureConditions<Real> at(chem::RateConditions<Real>(Real(300)), p);
    const Real got = core::exp(pressure_dependent::plog_four.log_rate_constant(at));
    expect(core::all_of(core::abs(got / want - 1) <= Real(1e-13)));
  };

  tag("fn:ansatz::chem::Plog") /
      "without a positive pressure, the lowest one of the table counts"_test = []<class Real>() {
    // A real fluid can have a negative pressure.
    const auto& lowest = reference::plog[0];
    for (const double p : {0.0, -1e5}) {
      expect_close(rate_constant<Real>(pressure_dependent::plog_four, 300, p), lowest.four, 300, p);
      expect_close(rate_constant<Real>(pressure_dependent::plog_sums, 300, p), lowest.sums, 300, p);
    }
  } | number_types{};

  tag("fn:ansatz::chem::Plog") / "sums neither overflow nor vanish"_test = [] {
    // Both constants are exp(-200), which float does not have, and their sum is twice that.
    const double Ea = 200 * ansatz::eos::gas_constant * 300;
    const chem::Plog rate({{.p = 1e5, .A = 1, .Ea = Ea}, {.p = 1e5, .A = 1, .Ea = Ea}});
    const chem::PressureConditions<float> at(chem::RateConditions<float>(300.0F), 1e5F);
    expect(approx(rate.log_rate_constant(at), -199.30685F, 1e-4F));
  };

  tag("fn:ansatz::chem::Plog") / "rejects numbers that make no sense"_test = [] {
    const auto rejects = [](const auto& create) { return throws<core::FatalError>(create); };
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    expect(rejects([] { chem::Plog({{.A = 1}}); })) << "no pressure";
    expect(rejects([] { chem::Plog({{.p = 0, .A = 1}}); }));
    expect(rejects([] { chem::Plog({{.p = nan, .A = 1}}); }));
    expect(rejects([] { chem::Plog({{.p = 1e5}}); })) << "no A";
    expect(rejects([] { chem::Plog({{.p = 1e5, .A = -1}}); }));
    expect(rejects([] { chem::Plog({{.p = 1e5, .A = 1}, {.p = 1e4, .A = 1}}); })) << "order";
    expect(not rejects([] { chem::Plog({{.p = 1e5, .A = 1}}); }));
  };
};
}  // namespace

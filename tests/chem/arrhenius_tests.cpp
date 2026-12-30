#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <array>
#include <boost/ut.hpp>
#include <limits>
#include <tuple>

namespace {
using namespace boost::ut;
namespace chem = ansatz::chem;
namespace core = ansatz::core;

using number_types = std::tuple<double, float, core::Simd<double, 4>, core::Simd<float, 8>>;

// Calculated with mpmath from A T^b exp(-Ea / (R T)).
struct Case {
  chem::ArrheniusData data;
  double T;
  double rate_constant;
};
constexpr std::array cases{
    Case{{.A = 2.6e8, .Ea = 70291.2}, 300, 0.00015011608143070968},
    Case{{.A = 2.6e8, .Ea = 70291.2}, 1500, 927393.65925259471},
    Case{{.A = 1.8e4, .b = 1, .Ea = 37237.6}, 1500, 1363517.331024351},
    Case{{.A = 2.2e10, .b = -2}, 3000, 2444.4444444444444},
    Case{{.A = 6e5, .Ea = -7531.2}, 300, 12286383.015691217},
};

const suite<"arrhenius"> arrhenius_suite = [] {
  tag("fn:ansatz::chem::Arrhenius") / "rate constants match the formula"_test = []<class Real>() {
    const double relative = sizeof(core::reduce(Real(0))) == sizeof(float) ? 5e-6 : 1e-14;
    for (const auto& [data, T, want] : cases) {
      const chem::Arrhenius rate(data);
      const Real got = core::exp(rate.log_rate_constant(chem::RateConditions<Real>(Real(T))));
      expect(core::all_of(core::abs(got / Real(want) - 1) <= Real(relative))) << "k=" << want;
    }
  } | number_types{};

  tag("fn:ansatz::chem::Arrhenius") / "rejects numbers that make no sense"_test = [] {
    const auto rejects = [](const chem::ArrheniusData& data) {
      return throws<core::FatalError>([&] { chem::Arrhenius{data}; });
    };
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double infinity = std::numeric_limits<double>::infinity();
    expect(rejects({})) << "A was not set";
    expect(rejects({.A = 0}));
    expect(rejects({.A = -1}));
    expect(rejects({.A = infinity}));
    expect(rejects({.A = 1, .b = nan}));
    expect(rejects({.A = 1, .Ea = infinity}));
    expect(not rejects({.A = 1}));
  };
};
}  // namespace

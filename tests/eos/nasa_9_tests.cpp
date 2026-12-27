// What needs no derivatives, in every build.
#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/eos/nasa_9.hpp>

#include <array>
#include <cstddef>
#include <limits>

#include "nasa_9_reference.hpp"
#include "property_checks.hpp"

namespace {
using namespace boost::ut;
using namespace property_checks;
namespace reference = nasa_9_reference;

const suite<"NASA-9"> nasa_9_suite = [] {
  tag("fn:ansatz::eos::Nasa9::helmholtz_density") /
      "matches Fugacity on both sides of each boundary"_test = []<class Real>() {
    const eos::Nasa9 gas{reference::species};
    for_states<Real>(reference::states<Real>,
                     [&](const SmallVector<Real, 3>& rho, const Real& T, const auto& state) {
                       expect_close(
                           gas.helmholtz_density(rho, T), state,
                           [](const auto& values) { return values.helmholtz_energy; },
                           [](const auto& s) { return s.values.helmholtz_energy; }, "energy");
                     });
  } | all_types{};

  tag("fn:ansatz::eos::Nasa9::molar_masses") / "tells the molar masses"_test = [] {
    const eos::Nasa9 gas{reference::species};
    expect(that % gas.component_count == 3_ul);
    expect(that % gas.molar_masses()[0] == 0.0280134);
    expect(that % gas.molar_masses()[2] == 0.0440095);
  };

  tag("fn:ansatz::eos::Nasa9") / "rejects impossible species"_test = [] {
    const auto rejects = [](auto change) {
      auto species = reference::species;
      change(species[1]);
      return throws<core::FatalError>([&] { eos::Nasa9{species}; });
    };
    using Species = eos::Nasa9Species<3>;
    constexpr double infinite = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    expect(not rejects([](Species&) {}));
    expect(rejects([](Species& s) { s = {}; })) << "nothing is set";
    expect(rejects([](Species& s) { s.molar_mass = 0; }));
    expect(rejects([](Species& s) { s.reference_pressure = 0; }));
    expect(rejects([](Species& s) { s.temperatures = {0, 1000, 6000, 20000}; }));
    expect(rejects([](Species& s) { s.temperatures = {200, 1000, 1000, 20000}; }));
    expect(rejects([](Species& s) { s.temperatures = {200, 1000, 6000, infinite}; }));
    expect(rejects([](Species& s) {
      s.temperatures = {21e3, 22e3, 23e3, 24e3};
      s.coefficients = {{{0, 0, 4}, {0, 0, 4}, {0, 0, 4}}};
    })) << "no common range";
    expect(rejects([](Species& s) {
      s.temperatures = {20e3, 21e3, 22e3, 23e3};
      s.coefficients = {{{0, 0, 4}, {0, 0, 4}, {0, 0, 4}}};
    })) << "one common temperature";
    expect(rejects([](Species& s) {
      s.temperatures = {-100, 1000, 6000, 20000};
      s.coefficients = {{{0, 0, 4}, {0, 0, 4}, {0, 0, 4}}};
    })) << "negative";
    expect(rejects([](Species& s) { s.coefficients[0][7] = nan; }));
    expect(rejects([](Species& s) { s.coefficients[2][8] = infinite; }));
    expect(rejects([](Species& s) { s.coefficients[0][0] = -1e6; })) << "at the lowest temperature";
    expect(rejects([](Species& s) { s.coefficients[2][6] = -1e-12; })) << "at the highest";
  };
};
}  // namespace

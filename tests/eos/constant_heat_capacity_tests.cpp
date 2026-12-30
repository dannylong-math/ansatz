// What needs no derivatives, in every build.
#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cstddef>
#include <limits>
#include <tuple>

#include "fugacity_reference.hpp"

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace eos = ansatz::eos;
namespace reference = fugacity_reference;
using ansatz::linalg::SmallVector;

constexpr double infinite = std::numeric_limits<double>::infinity();
constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();
constexpr eos::ConstantHeatCapacitySpecies good{.molar_mass = 0.04, .heat_capacity = 20.8};

const suite<"constant heat capacity"> constant_heat_capacity_suite = [] {
  tag("fn:ansatz::eos::ConstantHeatCapacity::helmholtz_density") /
      "matches Fugacity, also with an absent species"_test = []<class Real>() {
    const eos::ConstantHeatCapacity gas{reference::species};
    constexpr double relative = property_checks::is_single<Real> ? 1e-6 : 1e-14;
    for (const auto& state : reference::states<Real>) {
      SmallVector<Real, 3> rho;
      for (std::size_t i = 0; i < 3; ++i) { rho[i] = static_cast<Real>(state.rho[i]); }
      const Real got = gas.helmholtz_density(rho, static_cast<Real>(state.T));
      const double want = state.values.helmholtz_energy;
      expect(core::all_of(core::abs(got / static_cast<Real>(want) - 1) < Real(relative)))
          << "T=" << state.T;
    }
  } | std::tuple<double, float, core::Simd<double, 4>, core::Simd<float, 8>>{};

  tag("fn:ansatz::eos::ConstantHeatCapacity::molar_masses") / "tells the molar masses"_test = [] {
    const eos::ConstantHeatCapacity gas{reference::species};
    expect(that % gas.component_count == 3_ul);
    expect(that % gas.molar_masses()[0] == 0.028);
    expect(that % gas.molar_masses()[2] == 0.044);
  };

  tag("fn:ansatz::eos::ConstantHeatCapacity") / "rejects impossible species"_test = [] {
    const auto rejects = [](auto change) {
      eos::ConstantHeatCapacitySpecies species = good;
      change(species);
      return throws<core::FatalError>(
          [&] { eos::ConstantHeatCapacity<2>{std::array{good, species}}; });
    };
    using Species = eos::ConstantHeatCapacitySpecies;
    expect(rejects([](Species& s) { s = {}; })) << "nothing is set";
    expect(rejects([](Species& s) { s.molar_mass = 0; }));
    expect(rejects([](Species& s) { s.heat_capacity = 8.3; })) << "less than the gas constant";
    expect(rejects([](Species& s) { s.reference_temperature = 0; }));
    expect(rejects([](Species& s) { s.reference_pressure = -1; }));
    expect(rejects([](Species& s) { s.reference_enthalpy = infinite; }));
    expect(rejects([](Species& s) { s.reference_entropy = not_a_number; }));
    expect(not rejects([](Species&) {}));
  };
};
}  // namespace

// What needs no derivatives, in every build.
#include <boost/ut.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <tuple>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace eos = ansatz::eos;
namespace prop = ansatz::eos::prop;
using ansatz::linalg::SmallVector;

constexpr eos::ConstantHeatCapacitySpecies nitrogen{.molar_mass = 0.028, .heat_capacity = 29.1};
constexpr eos::ConstantHeatCapacitySpecies argon{.molar_mass = 0.04, .heat_capacity = 20.8};

template <class Real>
bool is_close(Real got, double want, double relative) {
  return core::all_of(core::abs(got - Real(want)) <= Real(relative * want));
}

const suite<"ideal gas"> ideal_gas_suite = [] {
  // This file is built without optimization too, where derivatives are not supported.
  tag("fn:ansatz::eos::EquationOfState::evaluate") / "the pressure needs no derivative"_test =
      []<class Real>() {
        const eos::EquationOfState gas{eos::ConstantHeatCapacity{std::array{nitrogen, argon}}};
        const auto fluid = gas.evaluate(prop::pressure, SmallVector<Real, 2>{30, 10}, 300);
        expect(is_close(fluid.pressure(), 99773.55141784, 2e-7));  // 40 mol/m^3 * R * 300 K
      } | std::tuple<double, float, core::Simd<double, 4>, core::Simd<float, 8>>{};

  tag("fn:ansatz::eos::EquationOfState::molar_masses") / "tells the molar masses"_test = [] {
    const eos::EquationOfState gas{eos::ConstantHeatCapacity{std::array{nitrogen, argon}}};
    expect(that % gas.component_count == 2_ul);
    expect(that % gas.molar_masses()[0] == 0.028);
    expect(that % gas.molar_masses()[1] == 0.04);
  };
};
}  // namespace

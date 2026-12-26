// Counts how often a model and its derivatives are calculated.
#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/enzyme.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/core/with_derivative.hpp>
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cstddef>
#include <ostream>
#include <tuple>

namespace counting {

namespace core = ansatz::core;
namespace eos = ansatz::eos;
using ansatz::linalg::SmallVector;

struct Counts {
  int model = 0;   // calls of the model
  int first = 0;   // calculations of the first derivative by temperature
  int second = 0;  // and of the second
  int mixing = 0;  // calculations of a derivative by the concentrations, along one direction
  bool operator==(const Counts&) const = default;
};
std::ostream& operator<<(std::ostream& out, const Counts& c) {
  return out << "{model=" << c.model << ", first=" << c.first << ", second=" << c.second
             << ", mixing=" << c.mixing << "}";
}

Counts counts;

[[gnu::noinline]] ANSATZ_NOT_DIFFERENTIATED void count(int Counts::* what) { ++(counts.*what); }

// -T^3 and its derivatives. Each states the next one, and counts when it is asked for that.
struct Second {
  template <class Real>
  Real operator()(Real T) const { return -6 * T; }
};
struct First {
  template <class Real>
  Real operator()(Real T) const { return -3 * T * T; }
  template <class Real>
  Real derivative(Real T, Real dT) const {
    count(&Counts::second);
    return Second{}(T) * dT;
  }
};
struct Thermal {
  template <class Real>
  Real operator()(Real T) const { return -T * T * T; }
  template <class Real>
  Real derivative(Real T, Real dT) const {
    count(&Counts::first);
    return core::WithDerivative{First{}}(T) * dT;
  }
};

// The sum of rho_i log(rho_i).
struct Mixing {
  template <class Real>
  Real operator()(const SmallVector<Real, 2>& rho) const {
    return rho[0] * core::log(rho[0]) + rho[1] * core::log(rho[1]);
  }
  template <class Real>
  Real derivative(const SmallVector<Real, 2>& rho, const SmallVector<Real, 2>& direction) const {
    count(&Counts::mixing);
    return (core::log(rho[0]) + 1) * direction[0] + (core::log(rho[1]) + 1) * direction[1];
  }
};

// Satisfies the concepts for the ideal and for the residual part.
struct Counted {
  static constexpr std::size_t component_count = 2;
  SmallVector<double, 2> molar_masses() const { return {0.03, 0.04}; }

  template <core::Number Real>
  Real helmholtz_density(const SmallVector<Real, 2>& rho, Real T) const {
    count(&Counts::model);
    return Real(eos::gas_constant) * T * core::WithDerivative{Mixing{}}(rho) +
           (rho[0] + rho[1]) * core::WithDerivative{Thermal{}}(T);
  }
};
}  // namespace counting

namespace {
using namespace boost::ut;
using namespace counting;
namespace prop = ansatz::eos::prop;

constexpr auto everything = prop::pressure + prop::helmholtz_energy + prop::entropy +
                            prop::internal_energy + prop::enthalpy + prop::chemical_potential +
                            prop::heat_capacity_v + prop::heat_capacity_p + prop::sound_speed;

template <class Real, class Gas>
Counts count_for(const Gas& gas, auto wanted) {
  counts = {};
  static_cast<void>(gas.evaluate(wanted, SmallVector<Real, 2>{3, 5}, 2));
  return counts;
}

const suite<"needed derivatives"> needed_derivatives_suite = [] {
  tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "calculates only the derivatives it needs"_test =
      []<class Real>() {
        const eos::EquationOfState gas{Counted{}};
        const auto count = [&](auto wanted) { return count_for<Real>(gas, wanted); };
        expect(that % count(prop::pressure) == Counts{});
        expect(that % count(prop::helmholtz_energy) == Counts{.model = 1});
        expect(that % count(prop::helmholtz_energy + prop::pressure) == Counts{.model = 1});
        expect(that % count(prop::chemical_potential) == Counts{.model = 1, .mixing = 2});
        expect(that % count(prop::entropy) == Counts{.model = 1, .first = 1});
        expect(that % count(prop::internal_energy) == Counts{.model = 1, .first = 1});
        expect(that % count(prop::enthalpy) == Counts{.model = 1, .first = 1});
        expect(that % count(prop::pressure + prop::entropy + prop::enthalpy +
                            prop::chemical_potential) ==
               Counts{.model = 1, .first = 1, .mixing = 2});
        const Counts second = count(prop::heat_capacity_v);
        expect(that % second.model == 1);
        expect(that % second.second >= 1);
        expect(that % second.mixing == 0);
        expect(that % count(prop::sound_speed + prop::heat_capacity_p) == second);
      } | std::tuple<double, core::Simd<double, 4>>{};

  tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "calculates only the derivatives of the residual part it needs"_test = []<class Real>() {
    constexpr eos::ConstantHeatCapacitySpecies species{.molar_mass = 0.03, .heat_capacity = 30};
    const eos::EquationOfState gas{eos::ConstantHeatCapacity{std::array{species, species}},
                                   Counted{}};
    const auto count = [&](auto wanted) { return count_for<Real>(gas, wanted); };
    expect(that % count(prop::helmholtz_energy) == Counts{.model = 1});
    // Along one direction, all concentrations together.
    expect(that % count(prop::pressure) == Counts{.model = 1, .mixing = 1});
    expect(that % count(prop::pressure + prop::chemical_potential) ==
           Counts{.model = 1, .mixing = 2});
    expect(that % count(prop::entropy) == Counts{.model = 1, .first = 1});
    expect(that % count(prop::pressure + prop::entropy + prop::enthalpy +
                        prop::chemical_potential) ==
           Counts{.model = 1, .first = 1, .mixing = 2});
    expect(that % count(prop::heat_capacity_v).model == 1);
    expect(that % count(prop::heat_capacity_v).mixing == 0);
    // The second derivatives by the temperature, and by the density.
    expect(that % count(prop::sound_speed).model == 2);
    expect(that % count(everything).model == 2);
    expect(that % count(everything).second == count(prop::heat_capacity_v).second);
  } | std::tuple<double, core::Simd<double, 4>>{};

  tag("fn:ansatz::eos::EquationOfState::evaluate") / "uses derivatives that a model states"_test =
      []<class Real>() {
        const auto fluid = eos::EquationOfState{Counted{}}.evaluate(
            prop::entropy + prop::heat_capacity_v, SmallVector<Real, 2>{1, 1}, 2);
        expect(core::all_of(core::abs(fluid.entropy() - 24) < 1e-12));          // 2 * 3 T^2
        expect(core::all_of(core::abs(fluid.heat_capacity_v() - 48) < 1e-12));  // 2 * 6 T^2
      } | std::tuple<double, core::Simd<double, 4>>{};
};
}  // namespace

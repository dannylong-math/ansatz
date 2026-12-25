// The code about derivatives shown in website/src/content/docs/guides/core.mdx, between the
// markers //! [tag].

#include <boost/ut.hpp>
//! [energy]
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>

namespace core = ansatz::core;

constexpr double R = 8.314462618;  // gas constant [J/(mol K)]
constexpr double cv = 1.5 * R;     // heat capacity of a gas of single atoms [J/(mol K)]

// Helmholtz energy [J/m^3] at the concentration c [mol/m^3] and the temperature T [K], up to
// terms that are linear in both.
template <class Real>
Real helmholtz(Real c, Real T) {
  return Real(R) * T * c * (core::log(c) - 1) - Real(cv) * T * c * (core::log(T) - 1);
}
//! [energy]

//! [pressure]
template <class Real>
Real pressure(Real c, Real T) {
  const auto energy = [&](Real x) { return helmholtz(x, T); };
  const Real chemical_potential = core::gradient(energy, c);
  return c * chemical_potential - helmholtz(c, T);
}
//! [pressure]

//! [heat-capacity]
template <class Real>
Real heat_capacity(Real c, Real T) {
  const auto energy = [&](Real x) { return helmholtz(c, x); };
  const auto slope = [&](Real x) { return core::gradient(energy, x); };
  return -T * core::jvp(slope, T, Real(1)).derivative;
}
//! [heat-capacity]

namespace {
using namespace boost::ut;

const suite<"core guide derivatives"> core_guide_derivatives_suite = [] {
  tag("fn:ansatz::core::gradient") / "the pressure is that of an ideal gas"_test = [] {
    expect(approx(pressure(40.0, 300.0), 40.0 * R * 300.0, 1e-8));
  };

  tag("fn:ansatz::core::jvp") / "the heat capacity is the constant of the model"_test = [] {
    expect(approx(heat_capacity(40.0, 300.0), 40.0 * cv, 1e-9));
  };
};
}  // namespace

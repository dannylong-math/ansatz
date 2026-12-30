// The code about derivatives shown in website/src/content/docs/guides/core.mdx, between the
// markers //! [tag].

#include <boost/ut.hpp>
#include <ansatz/core/with_derivative.hpp>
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

//! [own-derivative]
constexpr double a = 1200;  // [J/(kg K)]
constexpr double b = 0.6;   // [J/(kg K^2)]

// Temperature T [K] of a gas with the internal energy e = a T + b T^2 / 2 [J/kg].
struct SolveTemperature {
  template <class Real>
  Real operator()(Real e) const {
    Real T = 300;
    for (int i = 0; i < 6; ++i) {  // Newton's method
      T += (e - T * (Real(a) + Real(b) * T / 2)) / (Real(a) + Real(b) * T);
    }
    return T;
  }

  // de = (a + b T) dT, where T is the value of the function at e.
  template <class Real>
  Real derivative(Real /*e*/, Real de, Real T) const { return de / (Real(a) + Real(b) * T); }
};

constexpr core::WithDerivative temperature{SolveTemperature{}};
//! [own-derivative]

//! [choice]
// Derivative of the flux of u by u. Where the velocity is positive, the flux takes the inflow
// instead of u, so it does not depend on u.
template <class Real>
Real flux_slope(Real velocity, Real inflow, Real u) {
  const auto flux = [&](Real x) {
    const Real upwind = core::select(velocity > 0, inflow, x);
    return velocity * upwind * upwind;
  };
  return core::jvp(flux, u, Real(1)).derivative;
}
//! [choice]

//! [loop]
#include <ansatz/core/for_each.hpp>

#include <vector>

// The derivative of the pressure by the temperature [Pa/K] at each point.
core::Result<void, core::EvaluationError>
pressure_slopes(const core::Context<>& context, const std::vector<double>& concentrations,
                const std::vector<double>& temperatures, std::vector<double>& slopes) {
  const auto points = static_cast<core::LocalIndex>(slopes.size());
  return core::for_each(context, {.begin = 0, .end = points},
                        [c = concentrations.data(), T = temperatures.data(),
                         out = slopes.data()](core::LocalIndex i) {
                          const auto at_point = [&](double x) { return pressure(c[i], x); };
                          out[i] = core::jvp(at_point, T[i], 1.0).derivative;
                          return core::EvaluationError::none;
                        });
}
//! [loop]

namespace {
using namespace boost::ut;

const suite<"core guide derivatives"> core_guide_derivatives_suite = [] {
  tag("fn:ansatz::core::jvp") / tag("fn:ansatz::core::select") /
      "an upwind flux does not depend on u where it takes the inflow"_test = [] {
    expect(that % flux_slope(2.0, 5.0, 3.0) == 0.0);
    expect(that % flux_slope(-2.0, 5.0, 3.0) == -12.0);
  };

  tag("fn:ansatz::core::gradient") / "the pressure is that of an ideal gas"_test = [] {
    expect(approx(pressure(40.0, 300.0), 40.0 * R * 300.0, 1e-8));
  };

  tag("fn:ansatz::core::WithDerivative") / "the solve finds the temperature and its slope"_test = [] {
    const double e = 500 * (a + b * 500 / 2);
    expect(approx(temperature(e), 500.0, 1e-9));
    expect(approx(core::gradient(temperature, e), 1 / (a + b * 500), 1e-15));
  };

  tag("fn:ansatz::core::for_each") / tag("fn:ansatz::core::jvp") /
      "the slopes of the pressure at all points"_test = [] {
    const core::Context context;
    std::vector<double> slopes(2);
    expect(static_cast<bool>(pressure_slopes(context, {40, 50}, {300, 900}, slopes)));
    expect(approx(slopes[0], 40 * R, 1e-9));
    expect(approx(slopes[1], 50 * R, 1e-9));
  };

  tag("fn:ansatz::core::jvp") / "the heat capacity is the constant of the model"_test = [] {
    expect(approx(heat_capacity(40.0, 300.0), 40.0 * cv, 1e-9));
  };
};
}  // namespace

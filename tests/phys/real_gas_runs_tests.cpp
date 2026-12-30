// Whole simulations of flows with equations of state from ansatz::eos.
#include <boost/ut.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/phys/compressible_flow.hpp>
#include <ansatz/phys/pure_fluid.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>

#include <cmath>
#include <cstddef>
#include <numbers>

#include "flow_on_box.hpp"
#include "pure_fluids.hpp"

namespace {
using namespace boost::ut;
namespace phys = ansatz::phys;
namespace prop = ansatz::eos::prop;
namespace sbp = ansatz::sbp;
using ansatz::linalg::SmallVector;
using flow_on_box::Flow;
using flow_on_box::Point;
using flow_on_box::State;

constexpr double wave_number = 2 * std::numbers::pi;
constexpr double temperature = 400;

template <class Gas>
using PureFluidOf = decltype(phys::PureFluid(Gas::gas(), pure_fluids::range));
template <class Gas, int D, int Order>
using Physics = phys::CompressibleFlow<sbp::PolynomialOperator<sbp::Lobatto, Order + 1>, D,
                                       PureFluidOf<Gas>>;

const suite<"flows of real gases"> real_gas_runs_suite = [] {
  // Such waves keep their shape if they are small. The speed comes from second derivatives of the
  // equation of state, while the flow uses only its pressure and energy.
  tag("fn:ansatz::phys::CompressibleFlow") / tag("fn:ansatz::phys::PureFluid") / tag("slow") /
      "a wave moves with the speed of sound"_test = []<class Gas>() {
        const auto gas = Gas::gas();
        const auto rest =
            gas.evaluate(prop::pressure + prop::internal_energy + prop::sound_speed,
                         SmallVector<double, 1>{Gas::concentration}, temperature);
        const double density = Gas::concentration * gas.molar_masses()[0];
        const double speed = rest.sound_speed();
        constexpr double size = 1e-6;
        const auto wave = [&](const Point<1>& x) {
          const double change = size * std::sin(wave_number * x[0]);
          const double rho = density * (1 + change);
          const double velocity = speed * change;
          const double energy =
              rest.internal_energy() + (rest.internal_energy() + rest.pressure()) * change;
          return State<1>{rho, rho * velocity, energy + rho * velocity * velocity / 2};
        };
        const auto cells = flow_on_box::box<1>(3);
        Flow<Physics<Gas, 1, 6>, 1, 6> flow(
            cells, Physics<Gas, 1, 6>({gas, pure_fluids::range},
                                      {.viscosity = 0, .conductivity = 0}, cells.cell_size()));
        flow.set(wave);
        flow.run(1 / speed, 200);  // once around the box
        const State<1> error = flow.error(wave);
        constexpr double tolerance = 1e-4 * size;
        expect(that % error[0] < tolerance * density);
        expect(that % error[1] < tolerance * density * speed);
        expect(that % error[2] <
               tolerance * std::abs(rest.internal_energy() + rest.pressure()));
      } | pure_fluids::all{};

  tag("fn:ansatz::phys::CompressibleFlow") / tag("fn:ansatz::phys::PureFluid") / tag("slow") /
      "mass, momentum and energy stay constant to rounding"_test = []<class Gas>() {
        const auto gas = Gas::gas();
        const double density = Gas::concentration * gas.molar_masses()[0];
        const auto start = [&](const Point<2>& x) {
          const double wave = std::sin(wave_number * (2 * x[0] - x[1]) + 1);
          const double rho = density * (1 + 0.05 * wave);
          const double u = 50 + 20 * std::sin(wave_number * (x[0] + 2 * x[1]));
          const double v = 30 * wave;
          const double energy =
              gas.evaluate(prop::internal_energy,
                           SmallVector<double, 1>{rho / gas.molar_masses()[0]},
                           temperature + 20 * wave)
                  .internal_energy();
          return State<2>{rho, rho * u, rho * v, energy + rho * (u * u + v * v) / 2};
        };
        const auto cells = flow_on_box::box<2>(4);
        Flow<Physics<Gas, 2, 2>, 2, 2> flow(
            cells, Physics<Gas, 2, 2>({gas, pure_fluids::range},
                                      {.viscosity = density, .conductivity = 1000 * density},
                                      cells.cell_size()));
        flow.set(start);
        const State<2> before = flow.totals();
        flow.run(5e-4, 50);
        const State<2> after = flow.totals();
        expect(that % flow.error(start)[0] > 0.01 * density) << "the flow changes";
        // Of the momentum of a gas that moves with 100 m/s, and of the energy.
        constexpr double tolerance = 1e-13;
        expect(approx(after[0], before[0], tolerance * density));
        expect(approx(after[1], before[1], tolerance * density * 100));
        expect(approx(after[2], before[2], tolerance * density * 100));
        expect(approx(after[3], before[3], tolerance * std::abs(before[3])));
      } | pure_fluids::all{};
};
}  // namespace

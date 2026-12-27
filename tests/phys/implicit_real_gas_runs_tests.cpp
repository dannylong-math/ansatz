// Implicit steps for flows with equations of state from ansatz::eos, in SI units.
#include <boost/ut.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/phys/compressible_flow.hpp>
#include <ansatz/phys/flow_error_weights.hpp>
#include <ansatz/phys/pure_fluid.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>

#include "flow_on_box.hpp"
#include "implicit_flow.hpp"
#include "pure_fluids.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {
using namespace boost::ut;
namespace phys = ansatz::phys;
namespace prop = ansatz::eos::prop;
namespace sbp = ansatz::sbp;
using ansatz::linalg::SmallVector;
using flow_on_box::Flow;
using flow_on_box::Point;
using flow_on_box::State;

const suite<"implicit flows of real gases"> implicit_real_gas_runs_suite = [] {
  // The energy of nitrogen is 0 at 415 K, so it has both signs here. Together with the momentum,
  // which has them too, it needs weights that do not depend on its own size: without them, some
  // steps with the dense gas cannot be solved, as rounding errors are too large.
  tag("fn:ansatz::phys::FlowErrorWeights") / tag("fn:ansatz::phys::PureFluid") / tag("slow") /
      "slabs approach the explicit run and keep the totals"_test = []<class Gas>() {
        constexpr double wave_number = 2 * std::numbers::pi;
        constexpr double end_time = 2e-3;
        const auto gas = Gas::gas();
        const double density = Gas::concentration * gas.molar_masses()[0];
        const phys::PureFluid fluid(gas, pure_fluids::range);
        using Physics = phys::CompressibleFlow<sbp::PolynomialOperator<sbp::Lobatto, 3>, 2,
                                               std::remove_const_t<decltype(fluid)>>;
        const auto cells = flow_on_box::box<2>(4);
        const Physics physics(fluid, {.viscosity = 0.1 * density, .conductivity = 100 * density},
                              cells.cell_size());
        // Of density, momentum and energy.
        const std::array sizes{density, density * 300, density * 300, density * 1e5};
        const auto run = [&](const auto& advance) {
          Flow<Physics, 2, 2> flow(cells, physics);
          flow.set([&](const Point<2>& x) {
            const double wave = std::sin(wave_number * (2 * x[0] - x[1]) + 1);
            const double rho = density * (1 + 0.05 * wave);
            const double u = 50 + 20 * std::sin(wave_number * (x[0] + 2 * x[1]));
            const double v = 30 * wave;
            const double energy =
                gas.evaluate(prop::internal_energy,
                             SmallVector<double, 1>{rho / gas.molar_masses()[0]}, 415 + 20 * wave)
                    .internal_energy();
            return State<2>{rho, rho * u, rho * v, energy + rho * (u * u + v * v) / 2};
          });
          const State<2> before = flow.totals();
          advance(flow);
          const State<2> after = flow.totals();
          for (std::size_t c = 0; c < sizes.size(); ++c) {
            // The energy of the dense gas is much larger, as it has the enthalpy of formation.
            const double tolerance = 1e-12 * std::max(sizes[c], std::abs(before[c]));
            expect(approx(after[c], before[c], tolerance)) << "component" << c;
          }
          return flow.values();
        };
        const std::vector<double> want = run([](auto& flow) { flow.run(end_time, 1000); });
        std::vector<double> errors;
        for (const int steps : {4, 8}) {
          const std::vector<double> got = run([&](auto& flow) {
            implicit_flow::Stepper implicit(
                flow, implicit_flow::steps(3, end_time, end_time / steps));
            implicit.stepper.add_error_weights(phys::FlowErrorWeights(fluid, 1e-6));
            implicit.run();
            expect(that % implicit.stepper.statistics().rejected_steps == 0UZ);
          });
          double largest = 0;
          for (std::size_t i = 0; i < got.size(); ++i) {
            largest = std::max(largest, std::abs(got[i] - want[i]) / sizes[i % sizes.size()]);
          }
          errors.push_back(largest);
        }
        expect(that % errors[1] < 0.01);
        expect(that % errors[1] < errors[0] / 16) << "the order is 5";
      } | std::tuple<pure_fluids::Nitrogen, pure_fluids::PengRobinson>{};
};
}  // namespace

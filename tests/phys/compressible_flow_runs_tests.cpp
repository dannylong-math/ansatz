// Whole simulations of compressible flow on a periodic box with SSPRK3.
#include <boost/ut.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/phys/compressible_flow.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <tuple>
#include <vector>

#include "flow_on_box.hpp"
#include "manufactured_flow.hpp"
#include "perfect_gas.hpp"

namespace {
using namespace boost::ut;
namespace phys = ansatz::phys;
namespace sbp = ansatz::sbp;
using flow_on_box::Flow;
using flow_on_box::Point;
using flow_on_box::State;
using manufactured_flow::Method;
using test_fluids::PerfectGas;

constexpr PerfectGas gas;
constexpr double wave_number = 2 * std::numbers::pi;

double order_between(double coarse, double fine) { return std::log2(coarse / fine); }

template <int D>
double length(const State<D>& x) {
  double squares = 0;
  for (const double component : x) { squares += component * component; }
  return std::sqrt(squares);
}

template <int D, int Order, class PointRule = sbp::Lobatto>
struct Setup {
  static constexpr int dimension = D;
  static constexpr int order = Order;
  using Basis = ansatz::tensor::LagrangeBasis<sbp::Lobatto, Order + 1, PointRule, Order + 1>;
  using Physics = phys::CompressibleFlow<Basis, D, PerfectGas>;
};

template <int D>
State<D> state(double density, const Point<D>& velocity, double T) {
  State<D> u{density};
  u[D + 1] = density * gas.heat_capacity * T;
  for (std::size_t d = 0; d < velocity.size(); ++d) {
    u[1 + d] = density * velocity[d];
    u[D + 1] += density * velocity[d] * velocity[d] / 2;
  }
  return u;
}

const suite<"compressible flow runs"> compressible_flow_runs_suite = [] {
  // The density has no diffusion. For such equations, a Galerkin method without stabilization is of
  // order p + 1 on uniform meshes if the degree p is odd, but only of order p if it is even. That
  // is not due to the quadrature or the diagonal mass matrix: it also holds with exact integrals.
  // With diffusion in every equation, the order would be p + 1 for all degrees. For p = 3, the order
  // gets close to 4 only on finer meshes: it is 3.8 and then 3.7 here.
  tag("fn:ansatz::phys::CompressibleFlow") / tag("slow") /
      "the error shrinks at the expected rate"_test = []<class M>() {
        constexpr double end_time = 0.1;
        constexpr int p = M::order;
        constexpr std::array coarsest{8, 4, 4, 2};
        std::vector<double> errors;
        for (int cells = coarsest[p - 1], i = 0; i < 3; cells *= 2, ++i) {
          const auto mesh = flow_on_box::box<2>(cells);
          Flow<typename M::Physics, 2, p> flow(mesh, M::create(mesh));
          flow.set([](const Point<2>& x) { return manufactured_flow::solution<2>.exact(x, 0); });
          // The largest stable steps, for sound and for friction. Their error is much smaller than
          // that in space.
          const double h = 1.0 / (cells * p * p);
          const double step = std::min(0.4 * p * h, 18 * h * h);
          flow.run(end_time, static_cast<int>(std::ceil(end_time / step)));
          errors.push_back(length<2>(flow.error(
              [](const Point<2>& x) { return manufactured_flow::solution<2>.exact(x, end_time); })));
        }
        const double expected = p % 2 == 0 ? p : p + 1;
        expect(that % order_between(errors[0], errors[1]) > expected - 0.4);
        expect(approx(order_between(errors[1], errors[2]), expected, 0.4)) << errors[2];
      } | std::tuple<Method<1>, Method<2>, Method<3>, Method<4>, Method<2, sbp::Gauss>>{};

  // On one mesh, against a run with much smaller steps. The source changes in time, so each stage
  // has to be computed at the right time.
  tag("fn:ansatz::phys::CompressibleFlow") / tag("fn:ansatz::ode::TimeStepper") / tag("slow") /
      "the error in time is of order 3"_test = [] {
        using M = Method<2>;
        const auto mesh = flow_on_box::box<2>(4);
        constexpr double end_time = 0.4;
        const auto run = [&](int steps) {
          Flow<M::Physics, 2, M::order> flow(mesh, M::create(mesh));
          flow.set([](const Point<2>& x) { return manufactured_flow::solution<2>.exact(x, 0); });
          flow.run(end_time, steps);
          return flow.values();
        };
        const auto exact = run(160);
        std::vector<double> errors;
        for (const int steps : {10, 20, 40}) {
          const auto got = run(steps);
          double largest = 0;
          for (std::size_t i = 0; i < got.size(); ++i) {
            largest = std::max(largest, std::abs(got[i] - exact[i]));
          }
          errors.push_back(largest);
        }
        constexpr double tolerance = 0.2;
        expect(approx(order_between(errors[0], errors[1]), 3.0, tolerance)) << errors[0];
        expect(approx(order_between(errors[1], errors[2]), 3.0, tolerance)) << errors[1];
      };

  // The waves are too short for the mesh, so nothing cancels by symmetry or by good resolution.
  tag("fn:ansatz::phys::CompressibleFlow") / tag("slow") /
      "mass, momentum and energy stay constant to rounding"_test = []<class S>() {
        constexpr int D = S::dimension;
        const auto mesh = flow_on_box::box<D>(4);
        for (const double viscosity : {0.0, 0.01}) {
          Flow<typename S::Physics, D, S::order> flow(
              mesh, typename S::Physics(gas, {.viscosity = viscosity, .conductivity = viscosity},
                                        mesh.cell_size()));
          const auto wave = [](const Point<D>& x, int number, double phase) {
            double sum = 0;
            for (std::size_t d = 0; d < x.size(); ++d) { sum += (number - 2 * (d % 2)) * x[d]; }
            return std::sin(wave_number * sum + phase);
          };
          const auto start = [&](const Point<D>& x) {
            Point<D> velocity{};
            for (std::size_t d = 0; d < velocity.size(); ++d) {
              velocity[d] = 0.2 + 0.2 * wave(x, 3, 1.0 + static_cast<double>(d));
            }
            return state<D>(1 + 0.2 * wave(x, 3, 0), velocity, 1 + 0.1 * wave(x, 2, 5));
          };
          flow.set(start);
          const State<D> before = flow.totals();
          flow.run(0.2, 50);
          const State<D> after = flow.totals();
          expect(that % length<D>(flow.error(start)) > 0.05) << "the flow changes";
          constexpr double tolerance = 5e-14;
          for (std::size_t c = 0; c < before.size(); ++c) {
            expect(approx(after[c], before[c], tolerance))
                << "component" << c << "viscosity" << viscosity;
          }
        }
      } | std::tuple<Setup<1, 4>, Setup<2, 3, sbp::Gauss>, Setup<3, 2>>{};

  // So small that friction does not heat the gas and the density stays constant. Then each velocity
  // follows the equation of heat with the diffusivity viscosity / density.
  tag("fn:ansatz::phys::CompressibleFlow") / tag("slow") / "friction slows a shear wave"_test = [] {
    using S = Setup<2, 6>;
    constexpr double viscosity = 0.05;
    constexpr double density = 1.25;
    constexpr double end_time = 0.25;
    constexpr double size = 1e-5;
    const auto mesh = flow_on_box::box<2>(2);
    Flow<S::Physics, 2, S::order> flow(
        mesh, S::Physics(gas, {.viscosity = viscosity, .conductivity = 0}, mesh.cell_size()));
    const auto at = [&](double amplitude) {
      return [=](const Point<2>& x) {
        return state<2>(density,
                        {amplitude * std::sin(wave_number * x[1]),
                         amplitude * std::cos(wave_number * x[0])},
                        1);
      };
    };
    flow.set(at(size));
    flow.run(end_time, 200);
    const double decay =
        std::exp(-viscosity / density * wave_number * wave_number * end_time);
    const State<2> error = flow.error(at(size * decay));
    expect(that % decay < 0.7);
    expect(that % error[1] < 1e-4 * size);
    expect(that % error[2] < 1e-4 * size);
  };

  // At constant pressure, heat spreads with the diffusivity conductivity / (density c_p). The gas
  // moves a little, as it expands where it gets warmer. The rest are terms of the order of
  // (diffusivity wave_number / speed of sound)^2, here 1e-4 of the decay.
  tag("fn:ansatz::phys::CompressibleFlow") / tag("slow") /
      "heat spreads at constant pressure"_test = [] {
        using S = Setup<1, 6>;
        constexpr double conductivity = 0.004;
        constexpr double density = 1.25;
        constexpr double diffusivity = conductivity / (density * gas.gamma * gas.heat_capacity);
        constexpr double end_time = 4;
        constexpr double size = 1e-5;
        const auto mesh = flow_on_box::box<1>(2);
        const S::Physics physics(gas, {.viscosity = 0, .conductivity = conductivity},
                                 mesh.cell_size());
        Flow<S::Physics, 1, S::order> flow(mesh, physics);
        const auto at = [&](double amplitude) {
          return [=](const Point<1>& x) {
            const double T = 1 + amplitude * std::sin(wave_number * x[0]);
            const double slope = amplitude * wave_number * std::cos(wave_number * x[0]);
            return state<1>(density / T, {diffusivity * slope / T}, T);
          };
        };
        flow.set(at(size));
        flow.run(end_time, 400);
        const double decay = std::exp(-diffusivity * wave_number * wave_number * end_time);
        expect(that % decay < 0.85);
        expect(that % flow.error(at(size * decay))[0] < 1e-3 * size);
      };
};
}  // namespace

// A flow that solves the equations of Navier and Stokes with a source, on a box with sides of
// length 1: density, velocities and temperature are waves in different directions.
//
// The source comes from the equations in another form than that of the library, with material
// derivatives of the velocity and the temperature. It was compared with the one that a computer
// algebra system derives from the form with fluxes.
#pragma once

#include <ansatz/core/combine.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/phys/compressible_flow.hpp>
#include <ansatz/phys/steps.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <tuple>
#include <type_traits>

#include "perfect_gas.hpp"

namespace manufactured_flow {

namespace core = ansatz::core;
namespace phys = ansatz::phys;
namespace tensor = ansatz::tensor;

constexpr test_fluids::PerfectGas gas;
constexpr double viscosity = 0.02;
constexpr double conductivity = 0.03;

using Point = std::array<double, 2>;
using State = std::array<double, 4>;  // density, momentum and total energy

// A number and its derivatives at a point.
struct Local {
  double value;
  double rate;                  // by the time
  Point slope;                  // by the position
  std::array<Point, 2> second;  // twice by the position
};

struct Wave {
  double mean;
  double amplitude;
  std::array<int, 2> direction;
  double frequency;
  double phase;

  [[nodiscard]] Local at(const Point& x, double t) const {
    constexpr double k = 2 * std::numbers::pi;
    const double angle =
        k * (direction[0] * x[0] + direction[1] * x[1] - frequency * t) + phase;
    const double wave = amplitude * std::sin(angle);
    const double slope = amplitude * k * std::cos(angle);
    Local local{.value = mean + wave, .rate = -frequency * slope, .slope = {}, .second = {}};
    for (std::size_t i = 0; i < 2; ++i) {
      local.slope[i] = direction[i] * slope;
      for (std::size_t j = 0; j < 2; ++j) {
        local.second[i][j] = -k * k * direction[i] * direction[j] * wave;
      }
    }
    return local;
  }
};

constexpr Wave density{1, 0.1, {1, 1}, 1, 0};
constexpr std::array<Wave, 2> velocity{{{0.4, 0.1, {0, 1}, -0.5, 1}, {-0.3, 0.1, {1, -1}, 1, 2}}};
constexpr Wave temperature{1, 0.1, {1, 0}, 0.5, 3};

inline State exact(const Point& x, double t) {
  const double rho = density.at(x, t).value;
  const double u = velocity[0].at(x, t).value;
  const double v = velocity[1].at(x, t).value;
  const double T = temperature.at(x, t).value;
  return {rho, rho * u, rho * v, rho * (gas.heat_capacity * T + (u * u + v * v) / 2)};
}

// What has to be added to the time derivative of each component.
inline State source(const Point& x, double t) {
  const Local rho = density.at(x, t);
  const std::array<Local, 2> u{velocity[0].at(x, t), velocity[1].at(x, t)};
  const Local T = temperature.at(x, t);
  // The rate of change for somebody who moves with the flow.
  const auto material = [&](const Local& f) {
    return f.rate + u[0].value * f.slope[0] + u[1].value * f.slope[1];
  };
  const double divergence = u[0].slope[0] + u[1].slope[1];
  const double R = (gas.gamma - 1) * gas.heat_capacity;

  const double mass = material(rho) + rho.value * divergence;
  State result{mass, 0, 0, 0};
  const double kinetic = (u[0].value * u[0].value + u[1].value * u[1].value) / 2;
  double heating = rho.value * gas.heat_capacity * material(T) +
                   R * rho.value * T.value * divergence -
                   conductivity * (T.second[0][0] + T.second[1][1]);
  for (std::size_t i = 0; i < 2; ++i) {
    const double pressure_slope = R * (rho.slope[i] * T.value + rho.value * T.slope[i]);
    const double divergence_slope = u[0].second[0][i] + u[1].second[1][i];
    const double friction =
        viscosity * (u[i].second[0][0] + u[i].second[1][1] + divergence_slope / 3);
    const double force = rho.value * material(u[i]) + pressure_slope - friction;
    result[1 + i] = mass * u[i].value + force;
    result[3] += force * u[i].value;
    for (std::size_t j = 0; j < 2; ++j) {
      const double stress = viscosity * (u[i].slope[j] + u[j].slope[i] -
                                         (i == j ? 2.0 / 3 * divergence : 0));
      heating -= stress * u[i].slope[j];
    }
  }
  result[3] += mass * (gas.heat_capacity * T.value + kinetic) + heating;
  return result;
}

// Integrates the source with each test function, times a factor.
template <class Evaluator, class PointRule, int LinePoints>
struct SourceKernel {
  using Scratch = Evaluator::template Fields<tensor::eval::value>;

  Evaluator evaluator;
  const ansatz::mesh::CartesianMesh<2>* cells;
  double time;
  double factor = 1;

  core::EvaluationError operator()(const auto& batch, const auto& /*in*/, Scratch& fields,
                                   auto& out) const {
    using Real = std::remove_cvref_t<decltype(out[0])>;
    constexpr auto points = PointRule::template quadrature<LinePoints>().nodes;
    evaluator.for_each_point([&](std::size_t q) {
      std::array<State, std::size_t{Real::size}> sources;
      for (int lane = 0; lane < Real::size; ++lane) {
        Point x = cells->lower_corner(batch[lane]);
        x[0] += points[q % LinePoints] * cells->cell_size()[0];
        x[1] += points[q / LinePoints] * cells->cell_size()[1];
        sources[static_cast<std::size_t>(lane)] = source(x, time);
      }
      ansatz::linalg::SmallVector<Real, 4> all;
      for (std::size_t c = 0; c < 4; ++c) {
        all[c] = Real([&](int lane) { return factor * sources[static_cast<std::size_t>(lane)][c]; });
      }
      fields.set_source(q, all);
    });
    evaluator.integrate(tensor::eval::value, fields, out);
    return core::EvaluationError::none;
  }
};

// A method for the equations of a flow, with the source.
template <class Flow, class Kernel>
struct WithSource : Flow {
  Kernel kernel;

  [[nodiscard]] auto explicit_residual_steps(double t) const {
    Kernel now = kernel;
    now.time = t;
    const auto [flux, divide] = Flow::explicit_residual_steps();
    return std::tuple(flux,
                      phys::cell_pass<core::Combine::add>(now, phys::reads(), phys::field::output),
                      divide);
  }
  // The residual is what the state changes by, minus what changes it.
  [[nodiscard]] auto implicit_residual_steps(double t) const {
    Kernel now = kernel;
    now.time = t;
    now.factor = -1;
    return std::tuple_cat(
        Flow::implicit_residual_steps(),
        std::tuple(phys::cell_pass<core::Combine::add>(now, phys::reads(), phys::field::output)));
  }
};

// The method of an order, with as many quadrature points as nodes.
template <int Order, class PointRule = ansatz::sbp::Lobatto>
struct Method {
  static constexpr int order = Order;
  static constexpr int line_nodes = Order + 1;
  using Basis =
      tensor::LagrangeBasis<ansatz::sbp::Lobatto, line_nodes, PointRule, line_nodes>;
  using Flow = phys::CompressibleFlow<Basis, 2, test_fluids::PerfectGas>;
  using Evaluator = tensor::CellEvaluator<Basis, 2, 4, core::Simd<double, Flow::lanes>>;
  using Physics = WithSource<Flow, SourceKernel<Evaluator, PointRule, line_nodes>>;

  static Physics create(const ansatz::mesh::CartesianMesh<2>& cells) {
    return {Flow(gas, {.viscosity = viscosity, .conductivity = conductivity}, cells.cell_size()),
            {.evaluator = Evaluator(cells.cell_size()), .cells = &cells, .time = 0}};
  }
};

}  // namespace manufactured_flow

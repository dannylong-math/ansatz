// A flow that solves the equations of Navier and Stokes with a source, on a box with sides of
// length 1: density, velocities and temperature are waves in different directions.
//
// The source comes from the equations in another form than that of the library, with material
// derivatives of the velocity and the temperature. It was compared with the one that a computer
// algebra system derives from the form with fluxes, in 2D and in 3D.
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

template <int D>
using Point = std::array<double, std::size_t{D}>;
template <int D>
using State = std::array<double, std::size_t{D + 2}>;  // density, momentum and total energy

// A number and its derivatives at a point.
template <int D>
struct Local {
  double value;
  double rate;                                   // by the time
  Point<D> slope;                                // by the position
  std::array<Point<D>, std::size_t{D}> second;  // twice by the position

  [[nodiscard]] double laplacian() const {
    double sum = 0;
    for (std::size_t i = 0; i < slope.size(); ++i) { sum += second[i][i]; }
    return sum;
  }
};

template <int D>
struct Wave {
  double mean;
  double amplitude;
  std::array<int, std::size_t{D}> direction;
  double frequency;
  double phase;

  [[nodiscard]] Local<D> at(const Point<D>& x, double t) const {
    constexpr double k = 2 * std::numbers::pi;
    double turns = -frequency * t;
    for (std::size_t i = 0; i < x.size(); ++i) { turns += direction[i] * x[i]; }
    const double angle = k * turns + phase;
    const double wave = amplitude * std::sin(angle);
    const double slope = amplitude * k * std::cos(angle);
    Local<D> local{.value = mean + wave, .rate = -frequency * slope, .slope = {}, .second = {}};
    for (std::size_t i = 0; i < x.size(); ++i) {
      local.slope[i] = direction[i] * slope;
      for (std::size_t j = 0; j < x.size(); ++j) {
        local.second[i][j] = -k * k * direction[i] * direction[j] * wave;
      }
    }
    return local;
  }
};

template <int D>
struct Solution {
  Wave<D> density;
  std::array<Wave<D>, std::size_t{D}> velocity;
  Wave<D> temperature;

  [[nodiscard]] State<D> exact(const Point<D>& x, double t) const {
    const double rho = density.at(x, t).value;
    State<D> state{rho};
    double energy = gas.heat_capacity * temperature.at(x, t).value;
    for (std::size_t i = 0; i < x.size(); ++i) {
      const double u = velocity[i].at(x, t).value;
      state[1 + i] = rho * u;
      energy += u * u / 2;
    }
    state.back() = rho * energy;
    return state;
  }

  // What has to be added to the time derivative of each component.
  [[nodiscard]] State<D> source(const Point<D>& x, double t) const {
    const Local<D> rho = density.at(x, t);
    const Local<D> T = temperature.at(x, t);
    std::array<Local<D>, std::size_t{D}> u;
    double divergence = 0;
    double kinetic = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      u[i] = velocity[i].at(x, t);
      divergence += u[i].slope[i];
      kinetic += u[i].value * u[i].value / 2;
    }
    // The rate of change for somebody who moves with the flow.
    const auto material = [&](const Local<D>& f) {
      double rate = f.rate;
      for (std::size_t i = 0; i < x.size(); ++i) { rate += u[i].value * f.slope[i]; }
      return rate;
    };
    const double R = (gas.gamma - 1) * gas.heat_capacity;

    const double mass = material(rho) + rho.value * divergence;
    State<D> result{mass};
    double heating = rho.value * gas.heat_capacity * material(T) +
                     R * rho.value * T.value * divergence - conductivity * T.laplacian();
    for (std::size_t i = 0; i < x.size(); ++i) {
      const double pressure_slope = R * (rho.slope[i] * T.value + rho.value * T.slope[i]);
      double divergence_slope = 0;
      for (std::size_t j = 0; j < x.size(); ++j) { divergence_slope += u[j].second[j][i]; }
      const double friction = viscosity * (u[i].laplacian() + divergence_slope / 3);
      const double force = rho.value * material(u[i]) + pressure_slope - friction;
      result[1 + i] = mass * u[i].value + force;
      result.back() += force * u[i].value;
      for (std::size_t j = 0; j < x.size(); ++j) {
        const double stress = viscosity * (u[i].slope[j] + u[j].slope[i] -
                                           (i == j ? 2.0 / 3 * divergence : 0));
        heating -= stress * u[i].slope[j];
      }
    }
    result.back() += mass * (gas.heat_capacity * T.value + kinetic) + heating;
    return result;
  }
};

template <int D>
constexpr Solution<D> solution = {};
template <>
constexpr Solution<2> solution<2>{
    .density = {1, 0.1, {1, 1}, 1, 0},
    .velocity = {{{0.4, 0.1, {0, 1}, -0.5, 1}, {-0.3, 0.1, {1, -1}, 1, 2}}},
    .temperature = {1, 0.1, {1, 0}, 0.5, 3}};
// Each number depends on more than one direction, and none on the same as another.
template <>
constexpr Solution<3> solution<3>{
    .density = {1, 0.1, {1, 1, 0}, 1, 0},
    .velocity = {{{0.4, 0.1, {0, 1, 1}, -0.5, 1},
                  {-0.3, 0.1, {1, 0, -1}, 1, 2},
                  {0.2, 0.1, {1, -1, 0}, 0.5, 4}}},
    .temperature = {1, 0.1, {1, 0, 1}, 0.5, 3}};

// Integrates the source with each test function, times a factor.
template <int D, class Evaluator, class PointRule, int LinePoints>
struct SourceKernel {
  using Scratch = Evaluator::template Fields<tensor::eval::value>;

  Evaluator evaluator;
  const ansatz::mesh::CartesianMesh<D>* cells;
  Solution<D> solution;
  double time;
  double factor = 1;

  core::EvaluationError operator()(const auto& batch, const auto& /*in*/, Scratch& fields,
                                   auto& out) const {
    using Real = std::remove_cvref_t<decltype(out[0])>;
    constexpr auto points = PointRule::template quadrature<LinePoints>().nodes;
    evaluator.for_each_point([&](std::size_t q) {
      std::array<State<D>, std::size_t{Real::size}> sources;
      for (int lane = 0; lane < Real::size; ++lane) {
        Point<D> x = cells->lower_corner(batch[lane]);
        std::size_t rest = q;
        for (std::size_t d = 0; d < x.size(); ++d) {
          x[d] += points[rest % LinePoints] * cells->cell_size()[d];
          rest /= LinePoints;
        }
        sources[static_cast<std::size_t>(lane)] = solution.source(x, time);
      }
      ansatz::linalg::SmallVector<Real, D + 2> all;
      for (std::size_t c = 0; c < std::size_t{D + 2}; ++c) {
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
template <int Order, class PointRule = ansatz::sbp::Lobatto, int D = 2>
struct Method {
  static constexpr int dimension = D;
  static constexpr int order = Order;
  static constexpr int line_nodes = Order + 1;
  using Basis =
      tensor::LagrangeBasis<ansatz::sbp::Lobatto, line_nodes, PointRule, line_nodes>;
  using Flow = phys::CompressibleFlow<Basis, D, test_fluids::PerfectGas>;
  using Evaluator = tensor::CellEvaluator<Basis, D, D + 2, core::Simd<double, Flow::lanes>>;
  using Physics = WithSource<Flow, SourceKernel<D, Evaluator, PointRule, line_nodes>>;

  static Physics create(const ansatz::mesh::CartesianMesh<D>& cells,
                        const Solution<D>& solution = manufactured_flow::solution<D>) {
    return {Flow(gas, {.viscosity = viscosity, .conductivity = conductivity}, cells.cell_size()),
            {.evaluator = Evaluator(cells.cell_size()),
             .cells = &cells,
             .solution = solution,
             .time = 0}};
  }
};

}  // namespace manufactured_flow

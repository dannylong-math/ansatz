// Whole simulations of advection and diffusion on a periodic box with SSPRK3.
#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>
#include <ansatz/phys/advection_diffusion.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <numbers>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace ode = ansatz::ode;
namespace phys = ansatz::phys;
namespace sbp = ansatz::sbp;
namespace tensor = ansatz::tensor;
using Point = std::array<double, 2>;

constexpr Point velocity{1.0, 0.5};
constexpr double diffusivity = 0.02;

// Polynomials of a degree, with the quadrature points at the nodes, or more accurate ones.
template <int Order, class PointRule>
struct Method {
  static constexpr int order = Order;
  static constexpr std::size_t line_nodes = Order + 1;
  using Basis = tensor::LagrangeBasis<sbp::Lobatto, line_nodes, PointRule, line_nodes>;
};

// A square with sides of length 1, and a state on it.
template <class M>
class Simulation {
public:
  explicit Simulation(core::GlobalIndex cells_per_side)
      : cells_(context_.communication(), {.cells = {cells_per_side, cells_per_side}}) {}

  // Where node i of a cell is, or any point given on the line from 0 to 1 in each direction.
  [[nodiscard]] Point position(core::LocalIndex cell, const Point& in_cell) const {
    Point x = cells_.lower_corner(cell);
    for (std::size_t d = 0; d < 2; ++d) { x[d] += in_cell[d] * cells_.cell_size()[d]; }
    return x;
  }

  void set(const auto& function) {
    for_each_node([&](core::LocalIndex cell, int i, const Point& in_cell, double /*mass*/) {
      value(cell, i) = function(position(cell, in_cell));
    });
  }

  void run(double end_time, double time_step) {
    ode::TimeStepper stepper({.end_time = end_time, .time_step = time_step}, layout_);
    stepper.template add_explicit_residual<ode::Overwrite>(std::ref(residual_));
    registry_.connect(stepper);
    const auto result = stepper.solve(u_);
    expect(static_cast<bool>(result)) << "the simulation failed";
  }

  // The integral of the state with the rule of the nodes, which is exact for order 1 and 2: the
  // trapezoidal rule and that of Simpson.
  [[nodiscard]] double total() {
    double sum = 0;
    for_each_node([&](core::LocalIndex cell, int i, const Point& /*in_cell*/, double mass) {
      sum += mass * value(cell, i);
    });
    return sum;
  }

  // The square root of the integral of the squared error, with 4 Gauss points in each direction.
  [[nodiscard]] double error(const auto& exact) {
    constexpr std::array points{0.069431844202973712, 0.33000947820757187, 0.66999052179242813,
                                0.93056815579702629};
    constexpr std::array weights{0.17392742256872693, 0.32607257743127307, 0.32607257743127307,
                                 0.17392742256872693};
    double sum = 0;
    for (core::LocalIndex cell = 0; cell < cells_.owned_cells().end; ++cell) {
      for (std::size_t q = 0; q < 16; ++q) {
        const Point in_cell{points[q % 4], points[q / 4]};
        const auto along_x = shapes(in_cell[0]);
        const auto along_y = shapes(in_cell[1]);
        double u = 0;
        for (std::size_t i = 0; i < M::line_nodes * M::line_nodes; ++i) {
          u += along_x[i % M::line_nodes] * along_y[i / M::line_nodes] *
               value(cell, static_cast<int>(i));
        }
        const double difference = u - exact(position(cell, in_cell));
        sum += weights[q % 4] * weights[q / 4] * cell_volume() * difference * difference;
      }
    }
    return std::sqrt(sum);
  }

  // The largest error at a node.
  [[nodiscard]] double largest_error(const auto& exact) {
    double largest = 0;
    for_each_node([&](core::LocalIndex cell, int i, const Point& in_cell, double /*mass*/) {
      largest = std::max(largest, std::abs(value(cell, i) - exact(position(cell, in_cell))));
    });
    return largest;
  }

private:
  using Space = mesh::FunctionSpace<2, mesh::ContinuousNodes<M::order>>;
  using Physics = phys::AdvectionDiffusion<typename M::Basis, 2>;

  // The polynomials that are 1 at one of the equidistant nodes and 0 at the others.
  static std::array<double, M::line_nodes> shapes(double x) {
    if constexpr (M::order == 1) {
      return {1 - x, x};
    } else {
      return {(1 - x) * (1 - 2 * x), 4 * x * (1 - x), x * (2 * x - 1)};
    }
  }

  [[nodiscard]] double cell_volume() const { return cells_.cell_size()[0] * cells_.cell_size()[1]; }

  [[nodiscard]] double& value(core::LocalIndex cell, int i) {
    return u_.values()[static_cast<std::size_t>(space_.index_map()(cell, i))];
  }

  void for_each_node(const auto& function) const {
    constexpr auto line_weights = [] {
      if constexpr (M::order == 1) {
        return std::array{1. / 2, 1. / 2};
      } else {
        return std::array{1. / 6, 4. / 6, 1. / 6};
      }
    }();
    for (core::LocalIndex cell = 0; cell < cells_.owned_cells().end; ++cell) {
      for (std::size_t i = 0; i < M::line_nodes * M::line_nodes; ++i) {
        const std::size_t x = i % M::line_nodes;
        const std::size_t y = i / M::line_nodes;
        const Point in_cell{static_cast<double>(x) / M::order, static_cast<double>(y) / M::order};
        function(cell, static_cast<int>(i), in_cell, line_weights[x] * line_weights[y] * cell_volume());
      }
    }
  }

  core::Context<> context_;
  mesh::CartesianMesh<2> cells_;
  Space space_{cells_};
  core::MemoryRegistry<> registry_{context_};
  linalg::Layout<> layout_{registry_.create_layout(space_.shape())};
  linalg::Vector<double> u_ = layout_.create_vector<double>(core::Lifetime::persistent);
  phys::CellResidual<Physics, Space> residual_{
      Physics({.velocity = velocity, .diffusivity = diffusivity}, cells_.cell_size()), space_,
      layout_};
  [[maybe_unused]] core::MemoryReport report_ = [this] {
    registry_.connect(residual_);
    return registry_.allocate();
  }();
};

// A wave that moves with the velocity, while diffusion makes it smaller.
constexpr double wave_number = 2 * std::numbers::pi; // in both directions
auto wave(double t) {
  return [t](const Point& x) {
    const double decay = std::exp(-2 * diffusivity * wave_number * wave_number * t);
    const double phase = x[0] + x[1] - (velocity[0] + velocity[1]) * t;
    return 1 + decay * std::sin(wave_number * phase);
  };
}

double order_between(double coarse, double fine) { return std::log2(coarse / fine); }

const suite<"advection-diffusion runs"> advection_diffusion_runs_suite = [] {
  // Between the nodes, the error is at least that of the best polynomial of degree p, which is of
  // order p + 1. At the nodes it is smaller for p = 2: elements with Lobatto nodes transport waves
  // with an error of order 2 p there. So the error of the whole state is a sum of orders 3 and 4 for
  // p = 2, and shrinks a little faster than order 3 on grids as coarse as these.
  //
  // The time step falls with the square of the cells, so the error in time is of order 6.
  tag("fn:ansatz::phys::AdvectionDiffusion") / tag("slow") /
      "the error shrinks at the expected rate"_test = []<class M>() {
        constexpr double end_time = 0.1;
        const auto exact = wave(end_time);
        std::vector<double> errors;
        std::vector<double> at_nodes;
        for (const int cells : {8, 16, 32}) {
          Simulation<M> simulation(cells);
          simulation.set(wave(0));
          simulation.run(end_time, 0.25 / (cells * cells));
          errors.push_back(simulation.error(exact));
          at_nodes.push_back(simulation.largest_error(exact));
        }
        for (const std::size_t i : {0UZ, 1UZ}) {
          const double order = order_between(errors[i], errors[i + 1]);
          const double order_at_nodes = order_between(at_nodes[i], at_nodes[i + 1]);
          expect(that % order > M::order + 0.9) << "grid" << i;
          expect(approx(order_at_nodes, 2.0 * M::order, 0.2)) << "grid" << i;
        }
        expect(approx(order_between(errors[1], errors[2]), M::order + 1.0, 0.4));
      } | std::tuple<Method<1, sbp::Lobatto>, Method<2, sbp::Lobatto>, Method<2, sbp::Gauss>>{};

  // For order 1, waves on the grid are eigenvectors of central differences, so the exact solution
  // of the equations in time is known. The rest is the error of SSPRK3, which is of order 3.
  tag("fn:ansatz::phys::AdvectionDiffusion") / tag("fn:ansatz::ode::TimeStepper") /
      "the error in time is of order 3"_test = [] {
        constexpr int cells = 8;
        constexpr double h = 1.0 / cells;
        constexpr double end_time = 0.5;
        const double angle = wave_number * h;
        std::complex<double> rate = 0;
        for (const double a : velocity) {
          rate += std::complex(2 * diffusivity * (std::cos(angle) - 1) / (h * h),
                               -a * std::sin(angle) / h);
        }
        const std::complex<double> factor = std::exp(rate * end_time);
        const auto exact = [&](const Point& x) {
          return std::imag(factor * std::polar(1.0, wave_number * (x[0] + x[1])));
        };
        std::vector<double> errors;
        for (const int steps : {10, 20, 40}) {
          Simulation<Method<1, sbp::Lobatto>> simulation(cells);
          simulation.set([](const Point& x) { return std::sin(wave_number * (x[0] + x[1])); });
          simulation.run(end_time, end_time / steps);
          errors.push_back(simulation.largest_error(exact));
        }
        constexpr double tolerance = 0.15;
        expect(approx(order_between(errors[0], errors[1]), 3.0, tolerance));
        expect(approx(order_between(errors[1], errors[2]), 3.0, tolerance));
      };

  // What leaves a cell enters its neighbors, as the slopes of all test functions add up to 0. The
  // state is rough, so that its total does not stay constant by symmetry.
  tag("fn:ansatz::phys::AdvectionDiffusion") / "the total stays constant to rounding"_test =
      []<class M>() {
        Simulation<M> simulation(5);
        simulation.set([](const Point& x) {
          const auto fraction = [](double y) { return y - std::floor(y); }; // the box is periodic
          return 1 + std::sin(40 * fraction(x[0] + 1e-9) + 300 * fraction(x[1] + 1e-9));
        });
        const double before = simulation.total();
        const double size_before = simulation.error([](const Point&) { return 0.0; });
        simulation.run(0.5, 0.005);
        const double size_after = simulation.error([](const Point&) { return 0.0; });
        expect(that % (size_before - size_after) > 0.01) << "the state changes";
        constexpr double tolerance = 1e-13;
        expect(approx(simulation.total(), before, tolerance));
      } | std::tuple<Method<1, sbp::Lobatto>, Method<2, sbp::Lobatto>, Method<2, sbp::Gauss>>{};
};
}  // namespace

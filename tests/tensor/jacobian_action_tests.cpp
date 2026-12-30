// The Jacobian of a nonlinear residual times a vector, in a pass. Enzyme differentiates only what
// happens at a point.
#include <boost/ut.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/kernel_scratch.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include "cell_matrices.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
using namespace cell_matrices;
namespace eval = ansatz::tensor::eval;
using core::EvaluationError;

constexpr auto targets = eval::value + eval::gradient;

// The source |u|^2 u and the flux |u|^2 grad u.
template <class Fields>
struct Cubic {
  Fields::Output operator()(const typename Fields::Input& in) const {
    const auto u = in.value();
    const auto square = u.dot(u);
    typename Fields::Output out;
    out.set_source(square * u);
    out.set_flux(square * in.gradient());
    return out;
  }
};

template <class Evaluator>
struct Residual {
  using Scratch = Evaluator::template Fields<targets>;
  Evaluator evaluator;

  EvaluationError operator()(const auto& /*batch*/, const auto& in, Scratch& fields,
                             auto& out) const {
    const auto& [u] = in;
    evaluator.evaluate(u, fields);
    evaluator.for_each_point(fields, Cubic<Scratch>());
    evaluator.integrate(targets, fields, out);
    return EvaluationError::none;
  }
};

template <class Evaluator>
struct JacobianAction {
  using Fields = Evaluator::template Fields<targets>;
  struct Scratch {
    Fields at_u;
    Fields fields;
  };
  Evaluator evaluator;

  EvaluationError operator()(const auto& /*batch*/, const auto& in, Scratch& scratch,
                             auto& out) const {
    const auto& [u, v] = in;
    auto& [at_u, fields] = scratch;
    evaluator.evaluate(u, at_u);
    evaluator.evaluate(v, fields);
    evaluator.for_each_point([&](std::size_t q) {
      fields.store(q, core::jvp(Cubic<Fields>(), at_u.read(q), fields.read(q)).derivative);
    });
    evaluator.integrate(targets, fields, out);
    return EvaluationError::none;
  }
};

// Runs a kernel for all cells and returns its results.
template <template <class> class Kernel, class Grid, class... Inputs>
Numbers<typename Grid::Number> run(const Grid& grid, const Inputs&... inputs) {
  const core::Context context;
  core::MemoryRegistry registry(context);
  core::KernelScratch<Kernel<typename Grid::Evaluator>> scratch(registry);
  registry.allocate();
  Numbers<typename Grid::Number> out{std::vector<typename Grid::Number>(grid.size())};
  const auto map = grid.space.index_map();
  const auto result = core::run_pass(
      context, grid.space.template batches<Grid::lanes>(),
      Kernel<typename Grid::Evaluator>{grid.evaluator}, scratch,
      std::tuple{core::gather_from(inputs, map)...},
      core::scatter_into<core::Combine::add>(out, map));
  expect(static_cast<bool>(result));
  return out;
}

const suite<"Jacobian action"> jacobian_action_suite = [] {
  // At a constant u, the derivative of the source is 3 u^2 v and that of the flux u^2 grad v.
  tag("fn:ansatz::tensor::CellEvaluator") / tag("fn:ansatz::tensor::PointEvaluator") /
      tag("fn:ansatz::core::jvp") /
      "around a constant state it is a sum of assembled matrices"_test =
      []<class G>() {
        using T = G::Number;
        const G grid;
        const std::vector<double> mass = grid.mass_matrix();
        std::vector<double> matrix = grid.stiffness_matrix();
        for (std::size_t i = 0; i < matrix.size(); ++i) { matrix[i] = 4 * matrix[i] + 12 * mass[i]; }
        const Numbers<T> two{std::vector<T>(grid.size(), T(2))};
        const auto apply = [&](const Numbers<T>& v, Numbers<T>& out) {
          out = run<JacobianAction>(grid, two, v);
        };
        constexpr double tolerance = std::same_as<T, float> ? 1e-6 : 1e-14;
        expect(that % largest_difference<T>(matrix, grid.size(), apply) < tolerance);
      } | std::tuple<Grid<1, 1, 1, double, 4>, Grid<2, 2, 1, double, 4>, Grid<2, 1, 1, float, 8>,
                     Grid<3, 1, 1, double, 4>, FromList<Grid<2, 2, 1, double, 4>>,
                     FromList<Grid<2, 1, 1, float, 8>>>{};

  tag("fn:ansatz::tensor::CellEvaluator") / tag("fn:ansatz::tensor::PointEvaluator") /
      tag("fn:ansatz::core::jvp") / "it is the derivative of the residual"_test = []<class G>() {
        const G grid;
        Numbers<double> u{std::vector<double>(grid.size())};
        Numbers<double> v = u;
        for (std::size_t i = 0; i < grid.size(); ++i) {
          u.numbers[i] = static_cast<double>((7 * i + 3) % 11) / 8;
          v.numbers[i] = static_cast<double>((5 * i + 1) % 13) / 8 - 0.5;
        }
        const auto residual_at = [&](double step) {
          Numbers<double> moved = u;
          for (std::size_t i = 0; i < grid.size(); ++i) { moved.numbers[i] += step * v.numbers[i]; }
          return run<Residual>(grid, moved).numbers;
        };
        // This formula has no error for the residual, which is a cubic function of the step.
        const auto far_up = residual_at(2);
        const auto up = residual_at(1);
        const auto down = residual_at(-1);
        const auto far_down = residual_at(-2);
        const auto got = run<JacobianAction>(grid, u, v).numbers;
        double size = 0;
        for (const double x : far_up) { size = std::max(size, std::abs(x)); }
        expect(that % size > 0.1) << "there is something to compare";
        for (std::size_t i = 0; i < grid.size(); ++i) {
          const double want = (8 * (up[i] - down[i]) - (far_up[i] - far_down[i])) / 12;
          expect(approx(got[i] / size, want / size, 1e-14)) << i;
        }
      } | std::tuple<Grid<1, 2, 2, double, 2>, Grid<2, 2, 2, double, 4>,
                     Grid<2, 2, 2, double, 4, true>, Grid<3, 2, 2, double, 4>,
                     FromList<Grid<2, 2, 2, double, 4>>, FromList<Grid<3, 1, 2, double, 4>>>{};
};
}  // namespace

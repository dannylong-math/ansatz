#include <boost/ut.hpp>
#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/kernel_scratch.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include "../recording_backend.hpp"
#include "cell_matrices.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
using namespace cell_matrices;
namespace eval = ansatz::tensor::eval;
using core::EvaluationError;

template <class Evaluator>
struct Mass {
  using Scratch = Evaluator::template Fields<eval::value>;
  Evaluator evaluator;

  EvaluationError operator()(const auto& /*batch*/, const auto& in, Scratch& fields,
                             auto& out) const {
    const auto& [u] = in;
    evaluator.evaluate(u, fields);
    evaluator.for_each_point(fields, [](const Scratch::Input& at_point) {
      typename Scratch::Output result;
      result.set_source(at_point.value());
      return result;
    });
    evaluator.integrate(eval::value, fields, out);
    return EvaluationError::none;
  }
};

template <class Evaluator>
struct Laplace {
  using Scratch = Evaluator::template Fields<eval::gradient>;
  Evaluator evaluator;

  EvaluationError operator()(const auto& /*batch*/, const auto& in, Scratch& fields,
                             auto& out) const {
    const auto& [u] = in;
    evaluator.evaluate(u, fields);
    evaluator.for_each_point(fields, [](const Scratch::Input& at_point) {
      typename Scratch::Output result;
      result.set_flux(at_point.gradient());
      return result;
    });
    evaluator.integrate(eval::gradient, fields, out);
    return EvaluationError::none;
  }
};

// The largest relative difference between a kernel in a pass and an assembled matrix.
template <class Kernel, class Grid>
double difference(const Grid& grid, const std::vector<double>& matrix) {
  using T = Grid::Number;
  const core::Context context;
  core::MemoryRegistry registry(context);
  core::KernelScratch<Kernel> scratch(registry);
  registry.allocate();
  const auto map = grid.space.index_map();
  const auto apply = [&](const Numbers<T>& u, Numbers<T>& out) {
    const auto result = core::run_pass(
        context, grid.space.template batches<Grid::lanes>(), Kernel{grid.evaluator}, scratch,
        std::tuple{core::gather_from(u, map)}, core::scatter_into<core::Combine::add>(out, map));
    expect(static_cast<bool>(result));
  };
  return largest_difference<T>(matrix, grid.size(), apply);
}

// An object with a kernel, which gets its scratch memory from the registry.
using LargeBasis = ansatz::tensor::LagrangeBasis<ansatz::sbp::Lobatto, 8, ansatz::sbp::Gauss, 8>;
using LargeEvaluator = ansatz::tensor::CellEvaluator<LargeBasis, 3, 5, core::Simd<double, 4>>;
struct LargeOperator {
  std::optional<core::KernelScratch<Laplace<LargeEvaluator>, RecordingBackend>> scratch;
  void create_storage(core::MemoryRegistry<RecordingBackend>& registry) { scratch.emplace(registry); }
};

// Cells that share no values.
struct OwnValues {
  static constexpr int size = 5 * 512;
  core::LocalIndex operator()(core::LocalIndex cell, int i) const { return cell * size + i; }
};

// 5 components at 512 points, with a value and 3 derivatives for each, in 4 lanes.
static_assert(LargeEvaluator::scratch_bytes<eval::value> == 5 * 512 * 8 * 4);
static_assert(LargeEvaluator::scratch_bytes<eval::gradient> == 3 * 5 * 512 * 8 * 4);
static_assert(LargeEvaluator::scratch_bytes<eval::value, eval::gradient> == 4 * 5 * 512 * 8 * 4);

const suite<"cell passes"> cell_passes_suite = [] {
  tag("fn:ansatz::tensor::CellEvaluator") / "the operators of a pass are assembled matrices"_test =
      []<class G>() {
        const G grid;
        constexpr double tolerance = std::same_as<typename G::Number, float> ? 1e-6 : 1e-14;
        expect(that % difference<Mass<typename G::Evaluator>>(grid, grid.mass_matrix()) < tolerance);
        expect(that % difference<Laplace<typename G::Evaluator>>(grid, grid.stiffness_matrix()) <
               tolerance);
      } | std::tuple<Grid<1, 1, 1, double, 4>, Grid<1, 2, 2, double, 2>, Grid<2, 1, 1, float, 8>,
                     Grid<2, 2, 2, double, 4>, Grid<2, 2, 1, double, 4, true>,
                     Grid<3, 1, 1, double, 4>, Grid<3, 2, 2, double, 4>,
                     Grid<3, 2, 1, float, 4, true>>{};

  tag("fn:ansatz::tensor::CellEvaluator") / tag("fn:ansatz::core::KernelScratch") /
      "the registry allocates and reports the stated scratch memory once"_test = [] {
        constexpr std::size_t bytes = LargeEvaluator::scratch_bytes<eval::gradient>;
        const core::Context context{RecordingBackend()};
        core::MemoryRegistry registry(context);
        LargeOperator laplace;
        registry.connect(laplace, "laplace");
        const auto report = registry.allocate();
        expect(that % report.clients.size() == 1U) << fatal;
        expect(that % report.clients[0].client == std::string("laplace"));
        expect(that % report.clients[0].scratch == bytes);

        // Two passes over two batches.
        const Numbers<double> u{std::vector<double>(5 * OwnValues::size, 1.0)};
        Numbers<double> out{std::vector<double>(5 * OwnValues::size)};
        const Laplace<LargeEvaluator> kernel{LargeEvaluator(std::array{1.0, 1.0, 1.0})};
        for (int pass = 0; pass < 2; ++pass) {
          const auto result = core::run_pass(
              context, core::CellBatches<4>({.begin = 0, .end = 5}), kernel, *laplace.scratch,
              std::tuple{core::gather_from(u, OwnValues())},
              core::scatter_into<core::Combine::add>(out, OwnValues()));
          expect(static_cast<bool>(result));
        }
        expect(that % context.backend().log->allocated == std::vector<std::size_t>{bytes});
      };
};
}  // namespace

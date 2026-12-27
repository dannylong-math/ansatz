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
#include <ansatz/tensor/point_evaluator.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include "../recording_backend.hpp"
#include "cell_matrices.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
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

// Runs a kernel in cells of which only the part with x < cut counts, where x goes from 0 to 1. Each
// has a cut of its own, and its own number of points. The kernel knows nothing about it.
template <template <class> class Kernel, class Evaluator>
struct InCutCells {
  using Real = Evaluator::CellValues::value_type;
  struct Scratch {
    std::array<typename Evaluator::Place, Evaluator::max_point_count> places;
    std::array<Real, Evaluator::max_point_count> weights;
    Kernel<Evaluator>::Scratch fields;
  };
  std::span<const double> cuts;

  // 2, 3 or 4 points along x and 2 along y, but none if no part of the cell counts.
  [[nodiscard]] std::size_t points(core::LocalIndex cell) const {
    const auto number = static_cast<std::size_t>(cell);
    return cuts[number] > 0 ? 4 + 2 * (number % 3) : 0;
  }

  EvaluationError operator()(const auto& batch, const auto& in, Scratch& scratch, auto& out) const {
    std::size_t count = 0;
    for (int l = 0; l < Real::size; ++l) { count = std::max(count, points(batch[l])); }
    for (std::size_t q = 0; q < count; ++q) {
      // A place and a weight.
      const auto in_lane = [&](int l) -> std::array<double, 3> {
        const std::size_t own = points(batch[l]);
        // Lanes with fewer points repeat their first one, or take the center.
        if (own == 0) { return {0.5, 0.5, 0.0}; }
        const double cut = cuts[static_cast<std::size_t>(batch[l])];
        const std::size_t i = q < own ? q : 0;
        const auto [x, weight_x] = gauss(i / 2, own / 2);
        const auto [y, weight_y] = gauss(i % 2, 2);
        return {cut * x, y, q < own ? cut * weight_x * weight_y : 0.0};
      };
      scratch.places[q][0] = Real([&](int l) { return in_lane(l)[0]; });
      scratch.places[q][1] = Real([&](int l) { return in_lane(l)[1]; });
      scratch.weights[q] = Real([&](int l) { return in_lane(l)[2]; });
    }
    const Evaluator evaluator(std::array{0.5, 2.0}, std::span(scratch.places).first(count),
                              std::span(scratch.weights).first(count));
    return Kernel<Evaluator>{evaluator}(batch, in, scratch.fields, out);
  }

private:
  static std::pair<double, double> gauss(std::size_t i, std::size_t count) {
    const auto pick = [i](const auto& rule) { return std::pair(rule.nodes[i], rule.weights[i]); };
    if (count == 3) { return pick(ansatz::sbp::Gauss::quadrature<3>()); }
    if (count == 4) { return pick(ansatz::sbp::Gauss::quadrature<4>()); }
    return pick(ansatz::sbp::Gauss::quadrature<2>());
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
template <int Size>
struct OwnValues {
  static constexpr int size = Size;
  core::LocalIndex operator()(core::LocalIndex cell, int i) const { return cell * size + i; }
};

// The results of a kernel for cut cells, for 4 values in each cell.
template <class Cut>
std::vector<double> results(const std::vector<double>& cuts, const std::vector<double>& u) {
  const core::Context context;
  core::MemoryRegistry registry(context);
  core::KernelScratch<Cut> scratch(registry);
  registry.allocate();
  const Numbers<double> in{u};
  Numbers<double> out{std::vector<double>(u.size())};
  const core::CellBatches<4> batches({.begin = 0, .end = static_cast<int>(cuts.size())});
  const auto result = core::run_pass(context, batches, Cut{cuts}, scratch,
                                     std::tuple{core::gather_from(in, OwnValues<4>())},
                                     core::scatter_into<core::Combine::add>(out, OwnValues<4>()));
  expect(static_cast<bool>(result));
  return out.numbers;
}

// 5 components at 512 points, with a value and 3 derivatives for each, in 4 lanes.
static_assert(LargeEvaluator::scratch_bytes<eval::value> == 5 * 512 * 8 * 4);
static_assert(LargeEvaluator::scratch_bytes<eval::gradient> == 3 * 5 * 512 * 8 * 4);
static_assert(LargeEvaluator::scratch_bytes<eval::value, eval::gradient> == 4 * 5 * 512 * 8 * 4);

const suite<"cell passes"> cell_passes_suite = [] {
  tag("fn:ansatz::tensor::CellEvaluator") / tag("fn:ansatz::tensor::PointEvaluator") /
      "the operators of a pass are assembled matrices"_test =
      []<class G>() {
        const G grid;
        constexpr double tolerance = std::same_as<typename G::Number, float> ? 1e-6 : 1e-14;
        expect(that % difference<Mass<typename G::Evaluator>>(grid, grid.mass_matrix()) < tolerance);
        expect(that % difference<Laplace<typename G::Evaluator>>(grid, grid.stiffness_matrix()) <
               tolerance);
      } | std::tuple<Grid<1, 1, 1, double, 4>, Grid<1, 2, 2, double, 2>, Grid<2, 1, 1, float, 8>,
                     Grid<2, 2, 2, double, 4>, Grid<2, 2, 1, double, 4, true>,
                     Grid<3, 1, 1, double, 4>, Grid<3, 2, 2, double, 4>,
                     Grid<3, 2, 1, float, 4, true>, FromList<Grid<1, 2, 2, double, 2>>,
                     FromList<Grid<2, 1, 1, float, 8>>, FromList<Grid<2, 2, 1, double, 4, true>>,
                     FromList<Grid<3, 1, 2, double, 4>>>{};

  // Integrals of the functions 1 - x and x of a cell and their derivatives, up to x = cut.
  tag("fn:ansatz::tensor::PointEvaluator") /
      "the same kernels work in cut cells, each with its own points"_test = [] {
        using Basis = ansatz::tensor::LagrangeBasis<ansatz::sbp::Lobatto, 2, ansatz::sbp::Gauss, 2>;
        using Evaluator = ansatz::tensor::PointEvaluator<Basis, 2, 1, core::Simd<double, 4>, 8>;
        const std::vector cuts{0.25, 0.0, 1.0, 0.5, 0.7, 0.1, 0.0};
        const std::vector<double> u = [&] {
          std::vector<double> numbers;
          numbers.reserve(28);
          for (int i = 0; i < 28; ++i) { numbers.push_back((7 * i + 3) % 11 - 4); }
          return numbers;
        }();
        const auto mass = results<InCutCells<Mass, Evaluator>>(cuts, u);
        const auto laplace = results<InCutCells<Laplace, Evaluator>>(cuts, u);
        std::size_t cell = 0;
        for (const double a : cuts) {
          const double mixed = a * a / 2 - a * a * a / 3;
          const double left = a - a * a + a * a * a / 3;
          const double mass_x[2][2] = {{left, mixed}, {mixed, a * a * a / 3}};
          for (std::size_t i = 0; i < 4; ++i) {
            double want_mass = 0;
            double want_laplace = 0;
            for (std::size_t j = 0; j < 4; ++j) {
              const double value = u[4 * cell + j];
              const double m_x = 0.5 * mass_x[i % 2][j % 2];
              const double m_y = 2.0 * line_mass<1>[i / 2][j / 2];
              const double k_x = a * line_stiffness<1>[i % 2][j % 2] / 0.5;
              const double k_y = line_stiffness<1>[i / 2][j / 2] / 2.0;
              want_mass += m_x * m_y * value;
              want_laplace += (k_x * m_y + m_x * k_y) * value;
            }
            expect(approx(mass[4 * cell + i], want_mass, 1e-14)) << cell << i;
            expect(approx(laplace[4 * cell + i], want_laplace, 1e-13)) << cell << i;
          }
          ++cell;
        }
      };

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
        using Map = OwnValues<5 * 512>;
        const Numbers<double> u{std::vector<double>(5 * Map::size, 1.0)};
        Numbers<double> out{std::vector<double>(5 * Map::size)};
        const Laplace<LargeEvaluator> kernel{LargeEvaluator(std::array{1.0, 1.0, 1.0})};
        for (int pass = 0; pass < 2; ++pass) {
          const auto result = core::run_pass(
              context, core::CellBatches<4>({.begin = 0, .end = 5}), kernel, *laplace.scratch,
              std::tuple{core::gather_from(u, Map())},
              core::scatter_into<core::Combine::add>(out, Map()));
          expect(static_cast<bool>(result));
        }
        expect(that % context.backend().log->allocated == std::vector<std::size_t>{bytes});
      };
};
}  // namespace

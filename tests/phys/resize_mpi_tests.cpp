// A residual after changes of its mesh on several ranks. The method has a field on the corners of
// the cells, while the state is quadratic, and prepares a field with the size of a cell.
#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/phys/steps.hpp>

#include "../mesh/cartesian_checks.hpp"
#include "../mesh/function_space_checks.hpp"
#include "../mesh/ranks_checks.hpp"
#include "continuous_viscosity.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace phys = ansatz::phys;
using core::EvaluationError;
using phys::field::output;
using phys::field::state;
using Box = mesh::CartesianBox<2>;
using CornerSpace = mesh::FunctionSpace<2, mesh::ContinuousNodes<1>>;
using QuadraticSpace = mesh::FunctionSpace<2, mesh::ContinuousNodes<2>>;

// Multiplies the state by a value from the corners and by the size of the cell.
struct Multiply {
  EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& out) const {
    const auto& [u, corners, area] = in;
    for (std::size_t i = 0; i < out.size(); ++i) {
      out[i] = area[i] * u[i] * corners[i % corners.size()];
    }
    return EvaluationError::none;
  }
};

struct AtCorners {};
struct Area {};

class Method {
public:
  using value_type = double;
  static constexpr int component_count = 1;
  static constexpr int lanes = 4;

  explicit Method(const mesh::CartesianMesh<2>& cells)
      : area_(cells.cell_size()[0] * cells.cell_size()[1]),
        corners_(std::make_shared<CornerSpace>(cells)) {}

  [[nodiscard]] auto auxiliary_fields() const {
    return std::tuple(phys::auxiliary_field(AtCorners(), *corners_), phys::auxiliary_field(Area()));
  }
  [[nodiscard]] auto setup_steps() const {
    return std::tuple(phys::field_operation(
        [area = area_](auto& areas) -> core::Result<void, EvaluationError> {
          for (double& value : areas.owned_values()) { value = area; }
          return core::ok();
        },
        phys::reads(), Area()));
  }
  [[nodiscard]] static auto explicit_residual_steps() {
    return std::tuple(
        phys::cell_pass<core::Combine::max>(continuous_viscosity::LargestValue(),
                                            phys::reads(state), AtCorners()),
        phys::cell_pass<core::Combine::add>(Multiply(), phys::reads(state, AtCorners(), Area()),
                                            output));
  }

private:
  double area_;
  std::shared_ptr<const CornerSpace> corners_;  // at another place in each new method
};

// Does not convert anything, as the tests write new values.
constexpr auto no_transfer = []<class T>(std::span<const T> /*from*/, std::span<T> /*to*/) {};

template <core::Communication C>
class Problem {
  using Vector = linalg::Vector<double, core::backend::Serial, C>;

public:
  Problem(const Box& box, const core::LayoutOptions& options, C communication)
      : context_(core::backend::Serial(), std::move(communication)),
        cells_(context_.communication(), box),
        space_(cells_),
        registry_(context_),
        layout_(registry_.create_layout(space_.shape(), options), space_.ghost_neighbors()),
        u_(layout_.template create_vector<double>(core::Lifetime::persistent)),
        out_(layout_.template create_vector<double>(core::Lifetime::scratch)),
        residual_(Method(cells_), space_, layout_) {
    registry_.connect(residual_);
    registry_.allocate();
  }

  void change_mesh(const Box& box) {
    cells_ = mesh::CartesianMesh<2>(context_.communication(), box);
    space_ = QuadraticSpace(cells_);
    residual_.replace_physics(Method(cells_));
    registry_.resize(layout_, space_.shape(), no_transfer);
    layout_.replace_neighbors(space_.ghost_neighbors());
  }

  // Changes the size of a layout that has nothing to do with the residual.
  void resize_another_layout() {
    const auto other = registry_.create_layout({.owned = 3});
    registry_.resize(other, {.owned = 5}, no_transfer);
  }

  // The residual of a state that depends only on the mesh: the values that this rank owns.
  std::vector<double> compute() {
    const NodeGrid<2> grid(cells_.box().cells, 2);
    std::ranges::fill(u_.values(), 1000.0);  // ghosts are wrong until a pass refreshes them
    for_each_owned_value(cells_, space_, grid, [&](std::size_t here, std::size_t global) {
      u_.values()[here] = std::sin(1.0 + (2.7 * static_cast<double>(global)));
    });
    expect(static_cast<bool>(residual_(0.0, u_, out_)));
    const auto owned = std::as_const(out_).owned_values();
    return {owned.begin(), owned.end()};
  }

  [[nodiscard]] core::LocalIndex cell_count() const { return cells_.owned_cells().end; }

private:
  core::Context<core::backend::Serial, C> context_;
  mesh::CartesianMesh<2> cells_;
  QuadraticSpace space_;
  core::MemoryRegistry<core::backend::Serial, C> registry_;
  linalg::Layout<core::backend::Serial, C> layout_;
  Vector u_;
  Vector out_;
  phys::CellResidual<Method, QuadraticSpace, core::backend::Serial, C> residual_;
};

void expect_same_bits(const std::vector<double>& got, const std::vector<double>& want,
                      const std::string& what) {
  const auto bits = [](double value) { return std::bit_cast<std::uint64_t>(value); };
  expect(std::ranges::equal(got, want, {}, bits, bits)) << what;
}

const suite<"resize on several ranks"> resize_mpi_suite = [] {
  tag("fn:ansatz::phys::CellResidual") / tag("fn:ansatz::linalg::Layout::replace_neighbors") /
      "after changes of the mesh, equals a residual created for it"_test = [] {
        const int ranks = core::comm::Mpi().size();
        const std::vector<Box> boxes{
            {.cells = {1, 1}},                        // all ranks but one lose their cells
            {.cells = {6, 3}},                        // and get some again
            {.cells = {8, 8}, .ranks = {ranks, 1}},
            {.cells = {8, 8}, .ranks = {1, ranks}},   // the same sizes, but other neighbors
            {.cells = {2, 1}},
            {.cells = {40, 30}},                      // needs new memory
        };
        // The returned values also show that all ways to share memory agree.
        run_with_every_sharing(
            [&](const core::LayoutOptions& options, const auto& communication) {
              std::vector<double> all;
              Problem changed({.cells = {7, 5}}, options, communication);
              expect(changed.cell_count() > 0);
              changed.compute();
              for (const Box& box : boxes) {
                changed.change_mesh(box);
                const std::vector<double> got = changed.compute();
                expect_same_bits(got, Problem(box, options, communication).compute(),
                                 describe(box));
                all.append_range(got);
              }
              return all;
            },
            "changes of the mesh");
      };

  tag("fn:ansatz::phys::CellResidual") / "a rank can start without cells"_test = [] {
    run_with_every_sharing(
        [&](const core::LayoutOptions& options, const auto& communication) {
          Problem changed({.cells = {1, 1}}, options, communication);
          expect(that % changed.cell_count() == (communication.rank() == 0 ? 1 : 0));
          changed.compute();
          const Box box{.cells = {7, 5}};
          changed.change_mesh(box);
          expect(changed.cell_count() > 0);
          std::vector<double> got = changed.compute();
          expect_same_bits(got, Problem(box, options, communication).compute(), describe(box));
          return got;
        },
        "first cells");
  };

  tag("fn:ansatz::phys::CellResidual") / "a change of another layout changes nothing"_test = [] {
    run_with_every_sharing(
        [&](const core::LayoutOptions& options, const auto& communication) {
          Problem problem({.cells = {7, 5}}, options, communication);
          const std::vector<double> before = problem.compute();
          problem.resize_another_layout();
          std::vector<double> after = problem.compute();
          expect_same_bits(after, before, "another layout");
          return after;
        },
        "another layout");
  };
};
}  // namespace

// What all ranks do if a residual fails on one of them.
#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/phys/steps.hpp>

#include <algorithm>
#include <cstddef>
#include <span>
#include <tuple>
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
using Result = core::Result<void, EvaluationError>;
using Context = core::Context<core::backend::Serial, core::comm::Mpi>;
using Vector = linalg::Vector<double, core::backend::Serial, core::comm::Mpi>;
using QuadraticSpace = mesh::FunctionSpace<1, mesh::ContinuousNodes<2>>;

struct Common {
  using value_type = double;
  static constexpr int component_count = 1;
  static constexpr int lanes = 1;
};

struct CountCells {
  EvaluationError operator()(const auto& /*batch*/, const auto& /*in*/, auto& out) const {
    out.fill(1);
    return EvaluationError::none;
  }
};

// Counts the cells of each node, unless the preparation fails on this rank. The residual sends no
// messages: ranks that do not agree on the failure would give wrong results, and not wait forever.
struct CellCount {};
struct FailingSetup : Common {
  const bool* fails;
  int* setups;

  [[nodiscard]] static auto auxiliary_fields() {
    return std::tuple(phys::auxiliary_field(CellCount()));
  }
  [[nodiscard]] auto setup_steps() const {
    return std::tuple(
        phys::cell_pass<core::Combine::add>(CountCells(), phys::reads(), CellCount()),
        phys::field_operation(
            [fails = fails, setups = setups](Vector& /*count*/) -> Result {
              ++*setups;
              if (*fails) { return core::recoverable(EvaluationError::other, "no"); }
              return core::ok();
            },
            phys::reads(), CellCount()));
  }
  [[nodiscard]] static auto explicit_residual_steps() {
    return std::tuple(phys::field_operation(
        [](const Vector& count, Vector& out) -> Result {
          std::ranges::copy(count.owned_values(), out.owned_values().begin());
          return core::ok();
        },
        phys::reads(CellCount()), output));
  }
};

// Two passes over the cells, of which the first does not accept negative values.
struct Doubled {};
struct TwoPasses : Common {
  struct Double {
    EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& out) const {
      const auto& [u] = in;
      for (std::size_t i = 0; i < out.size(); ++i) { out[i] = 2.0 * u[i]; }
      return core::any_of(u[1] < 0.0) ? EvaluationError::invalid_state : EvaluationError::none;
    }
  };
  [[nodiscard]] static auto auxiliary_fields() {
    return std::tuple(phys::auxiliary_field(Doubled()));
  }
  [[nodiscard]] static auto explicit_residual_steps() {
    return std::tuple(
        phys::cell_pass<core::Combine::add>(Double(), phys::reads(state), Doubled()),
        phys::cell_pass<core::Combine::add>(Double(), phys::reads(Doubled()), output));
  }
};

// Two cells on each rank, with a residual on them.
template <class Physics>
struct Problem {
  Context context{core::backend::Serial(), core::comm::Mpi()};
  QuadraticSpace space;
  core::MemoryRegistry<core::backend::Serial, core::comm::Mpi> registry{context};
  linalg::Layout<core::backend::Serial, core::comm::Mpi> layout;
  Vector u = layout.template create_vector<double>(core::Lifetime::persistent);
  Vector out = layout.template create_vector<double>(core::Lifetime::scratch);
  phys::CellResidual<Physics, QuadraticSpace, core::backend::Serial, core::comm::Mpi> residual;

  Problem(const Physics& physics, core::Sharing sharing)
      : space(mesh::CartesianMesh<1>(context.communication(),
                                     {.cells = {2 * context.communication().size()}})),
        layout(registry.create_layout(space.shape(), {.sharing = sharing}),
               space.ghost_neighbors()),
        residual(physics, space, layout) {
    registry.connect(residual);
    registry.allocate();
  }

  std::vector<double> results() {
    const std::span<const double> values = out.owned_values();
    return {values.begin(), values.end()};
  }
};

const std::vector all_sharings{core::Sharing::messages, core::Sharing::shared_copy,
                               core::Sharing::in_place};

const suite<"failures on one of several ranks"> failures_mpi_suite = [] {
  const core::comm::Mpi run;

  tag("fn:ansatz::phys::CellResidual") / "no rank computes if one cannot prepare"_test =
      [&](core::Sharing sharing) {
        for (int bad = 0; bad < run.size(); ++bad) {
          bool fails = run.rank() == bad;
          int setups = 0;
          Problem problem(FailingSetup{{}, &fails, &setups}, sharing);
          std::ranges::fill(problem.out.values(), 7.0);
          const auto result = problem.residual(0.0, problem.u, problem.out);
          expect(not static_cast<bool>(result)) << "rank" << bad << "fails" << fatal;
          expect(result.error().error_code == EvaluationError::other);
          expect(that % problem.results() == std::vector<double>(4, 7.0));

          fails = false;
          expect(static_cast<bool>(problem.residual(0.0, problem.u, problem.out)));
          expect(that % setups == 2) << "all ranks prepare again";
          // Two cells meet at the first node of each, and the second is in the middle.
          expect(that % problem.results() == std::vector<double>{2, 1, 2, 1});
        }
      } | all_sharings;

  tag("fn:ansatz::phys::CellResidual") / "a kernel fails on its rank, and nothing waits"_test =
      [&](core::Sharing sharing) {
        Problem problem(TwoPasses(), sharing);
        for (int bad = 0; bad < run.size(); ++bad) {
          const bool is_bad = run.rank() == bad;
          std::ranges::fill(problem.u.owned_values(), 1.0);
          if (is_bad) { problem.u.owned_values()[1] = -1; }  // inside a cell
          const auto result = problem.residual(0.0, problem.u, problem.out);
          expect(static_cast<bool>(result) != is_bad) << "rank" << bad << "fails" << fatal;
          if (is_bad) { expect(result.error().error_code == EvaluationError::invalid_state); }

          std::ranges::fill(problem.u.owned_values(), 1.0);
          expect(static_cast<bool>(problem.residual(0.0, problem.u, problem.out)));
          // A shared node gets 2 + 2 in the first pass, and twice 8 in the second.
          expect(that % problem.results() == std::vector<double>{16, 4, 16, 4});
        }
      } | all_sharings;
};
}  // namespace

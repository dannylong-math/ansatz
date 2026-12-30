#include <boost/ut.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/phys/concepts.hpp>
#include <ansatz/phys/steps.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <string>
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
using Vector = linalg::Vector<double>;
using Result = core::Result<void, EvaluationError>;
using Space = mesh::FunctionSpace<1, mesh::ContinuousNodes<1>>;

// Twice the value at a node minus those at the nodes next to it.
struct Differences {
  EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& out) const {
    const auto& [u] = in;
    out[0] = u[0] - u[1];
    out[1] = u[1] - u[0];
    return EvaluationError::none;
  }
};

// How many cells a node has.
struct CountCells {
  EvaluationError operator()(const auto& /*batch*/, const auto& /*in*/, auto& out) const {
    out.fill(1);
    return EvaluationError::none;
  }
};

struct Common {
  using value_type = double;
  static constexpr int component_count = 1;
  static constexpr int lanes = 2;
};

// Takes differences, divides them by the number of cells, and takes differences of the result.
struct Average {};
struct CellCount {};
struct DifferencesOfAverages : Common {
  int* setups;

  [[nodiscard]] static auto auxiliary_fields() {
    return std::tuple(phys::auxiliary_field(Average()), phys::auxiliary_field(CellCount()));
  }
  [[nodiscard]] auto setup_steps() const {
    return std::tuple(
        phys::cell_pass<core::Combine::add>(CountCells(), phys::reads(), CellCount()),
        phys::field_operation(
            [setups = setups](Vector& /*count*/) -> Result {
              ++*setups;
              return core::ok();
            },
            phys::reads(), CellCount()));
  }
  [[nodiscard]] static auto explicit_residual_steps() {
    return std::tuple(
        phys::cell_pass<core::Combine::add>(Differences(), phys::reads(state), Average()),
        phys::field_operation(
            [](const Vector& count, Vector& average) -> Result {
              average.set_quotient(average, count);
              return core::ok();
            },
            phys::reads(CellCount()), Average()),
        phys::cell_pass<core::Combine::add>(Differences(), phys::reads(Average()), output));
  }
};

// Steps that write down their names, of which some fail.
struct Step {
  std::string name;
  std::vector<std::string>* log;
  EvaluationError error = EvaluationError::none;

  Result operator()(const Vector& /*u*/, Vector& /*out*/) const {
    log->push_back(name);
    if (error == EvaluationError::none) { return core::ok(); }
    return core::recoverable(error, name);
  }
};
struct FailingSteps : Common {
  std::vector<std::string>* log;

  [[nodiscard]] static auto auxiliary_fields() { return std::tuple(); }
  [[nodiscard]] auto explicit_residual_steps() const {
    const auto step = [&](const char* name, EvaluationError error) {
      return phys::field_operation(Step{name, log, error}, phys::reads(state), output);
    };
    return std::tuple(step("good", EvaluationError::none),
                      step("first", EvaluationError::inner_solve_failed),
                      step("second", EvaluationError::invalid_state),
                      step("last", EvaluationError::none));
  }
};

// Preparations that fail the first time.
struct FailingSetup : Common {
  std::vector<std::string>* log;

  [[nodiscard]] static auto auxiliary_fields() { return std::tuple(phys::auxiliary_field(Average())); }
  [[nodiscard]] auto setup_steps() const {
    return std::tuple(phys::field_operation(
        [log = log](Vector& /*average*/) -> Result {
          log->push_back("setup");
          if (log->size() == 1) { return core::recoverable(EvaluationError::other, "no"); }
          return core::ok();
        },
        phys::reads(), Average()));
  }
  [[nodiscard]] auto explicit_residual_steps() const {
    return std::tuple(phys::field_operation(Step{"step", log}, phys::reads(state), output));
  }
};

// Adds 1 to all values of a field.
constexpr auto add_one = [](Vector& field) -> Result {
  for (double& value : field.owned_values()) { value += 1; }
  return core::ok();
};

// Adds to the output with an operation and two passes. Another field counts the residuals.
struct Residuals {};
struct SeveralSums : Common {
  [[nodiscard]] static auto auxiliary_fields() {
    return std::tuple(phys::auxiliary_field(Residuals()));
  }
  [[nodiscard]] static auto explicit_residual_steps() {
    return std::tuple(
        phys::field_operation(add_one, phys::reads(), output),
        phys::field_operation(add_one, phys::reads(), Residuals()),
        phys::cell_pass<core::Combine::add>(Differences(), phys::reads(state), output),
        phys::cell_pass<core::Combine::add>(CountCells(), phys::reads(), output),
        phys::field_operation(
            [](const Vector& residuals, Vector& out) -> Result {
              for (std::size_t i = 0; i < out.owned_values().size(); ++i) {
                out.owned_values()[i] += 100 * residuals.owned_values()[i];
              }
              return core::ok();
            },
            phys::reads(Residuals()), output));
  }
};

// Two passes that add to the output, and no other step.
struct TwoPasses : Common {
  [[nodiscard]] static auto auxiliary_fields() { return std::tuple(); }
  [[nodiscard]] static auto explicit_residual_steps() {
    return std::tuple(
        phys::cell_pass<core::Combine::add>(Differences(), phys::reads(state), output),
        phys::cell_pass<core::Combine::add>(CountCells(), phys::reads(), output));
  }
};

// Methods with a list that a constant object does not give. They must not compile, as a setup would
// be left out otherwise.
struct ChangingSetup : TwoPasses {
  [[nodiscard]] auto setup_steps() { return std::tuple(); }
};
struct ChangingFields : Common {
  [[nodiscard]] auto auxiliary_fields() { return std::tuple(); }
  [[nodiscard]] static auto explicit_residual_steps() { return std::tuple(); }
};
struct ChangingSteps : Common {
  [[nodiscard]] static auto auxiliary_fields() { return std::tuple(); }
  [[nodiscard]] auto explicit_residual_steps() { return std::tuple(); }
};
static_assert(phys::CellPhysics<TwoPasses>);
static_assert(not phys::CellPhysics<ChangingSetup>);
static_assert(not phys::CellPhysics<ChangingFields>);
static_assert(not phys::CellPhysics<ChangingSteps>);

// A line of cells with a state on it.
struct Line {
  core::Context<> context;
  Space space;
  core::MemoryRegistry<> registry{context};
  linalg::Layout<> layout{registry.create_layout(space.shape())};
  Vector u = layout.create_vector<double>(core::Lifetime::persistent);
  Vector out = layout.create_vector<double>(core::Lifetime::scratch);

  static Space line(core::GlobalIndex cells) {
    return Space({core::comm::Single(), {.cells = {cells}}});
  }
  explicit Line(core::GlobalIndex cells) : space(line(cells)) {}
};

const suite<"field operations"> field_operations_suite = [] {
  tag("fn:ansatz::phys::field_operation") / tag("fn:ansatz::phys::CellResidual") /
      "an operation changes a field between two passes"_test = [] {
        Line line(5);
        int setups = 0;
        phys::CellResidual residual(DifferencesOfAverages{{}, &setups}, line.space, line.layout);
        line.registry.connect(residual);
        line.registry.allocate();
        std::ranges::copy(std::array{1, 2, 4, 8, 16}, line.u.values().begin());
        for (int call = 0; call < 2; ++call) {
          expect(static_cast<bool>(residual(0.0, line.u, line.out)));
          const std::vector<double> got(line.out.values().begin(), line.out.values().end());
          expect(that % got == std::vector<double>{-27, 8, 0.5, -14.5, 33}) << "call" << call;
        }
        expect(that % setups == 1) << "the setup runs once";
      };

  tag("fn:ansatz::phys::CellResidual") / tag("fn:ansatz::phys::cell_pass") /
      "several passes add to the output"_test = [] {
        Line line(3);
        phys::CellResidual residual(TwoPasses(), line.space, line.layout);
        line.registry.connect(residual);
        line.registry.allocate();
        std::ranges::copy(std::array{1, 2, 4}, line.u.values().begin());
        for (int call = 0; call < 2; ++call) {
          expect(static_cast<bool>(residual(0.0, line.u, line.out)));
          const std::vector<double> got(line.out.values().begin(), line.out.values().end());
          expect(that % got == std::vector<double>{-2, 1, 7}) << "call" << call;
        }
      };

  tag("fn:ansatz::phys::CellResidual") / tag("fn:ansatz::phys::field_operation") /
      "an operation starts with an output of 0, and with the old values of another field"_test = [] {
        Line line(3);
        phys::CellResidual residual(SeveralSums(), line.space, line.layout);
        line.registry.connect(residual);
        line.registry.allocate();
        std::ranges::copy(std::array{1, 2, 4}, line.u.values().begin());
        for (int call = 1; call <= 3; ++call) {
          expect(static_cast<bool>(residual(0.0, line.u, line.out)));
          const std::vector<double> got(line.out.values().begin(), line.out.values().end());
          const double count = 100 * call;
          expect(that % got == std::vector<double>{count - 1, count + 2, count + 8}) << "call" << call;
        }
      };

  tag("fn:ansatz::phys::CellResidual") / "prepares again after a change of the size"_test = [] {
    Line line(3);
    int setups = 0;
    phys::CellResidual residual(DifferencesOfAverages{{}, &setups}, line.space, line.layout);
    line.registry.connect(residual);
    line.registry.allocate();
    expect(static_cast<bool>(residual(0.0, line.u, line.out)));

    line.space = Line::line(5);
    line.registry.resize(line.layout, line.space.shape(),
                         []<class T>(std::span<const T> /*from*/, std::span<T> to) {
                           for (std::size_t i = 0; i < to.size(); ++i) { to[i] = T(1 << i); }
                         });
    expect(static_cast<bool>(residual(0.0, line.u, line.out)));
    const std::vector<double> got(line.out.values().begin(), line.out.values().end());
    expect(that % got == std::vector<double>{-27, 8, 0.5, -14.5, 33});
    expect(that % setups == 2);
  };

  tag("fn:ansatz::phys::CellResidual") /
      "runs all steps after a failure and returns the first one"_test = [] {
        Line line(3);
        std::vector<std::string> log;
        phys::CellResidual residual(FailingSteps{{}, &log}, line.space, line.layout);
        line.registry.connect(residual);
        line.registry.allocate();
        const auto result = residual(0.0, line.u, line.out);
        expect(not static_cast<bool>(result)) << fatal;
        expect(result.error().error_code == EvaluationError::inner_solve_failed);
        expect(that % result.error().message == std::string("first"));
        expect(that % log == std::vector<std::string>{"good", "first", "second", "last"});
      };

  tag("fn:ansatz::phys::CellResidual") / "computes nothing until its preparations succeed"_test = [] {
    Line line(3);
    std::vector<std::string> log;
    phys::CellResidual residual(FailingSetup{{}, &log}, line.space, line.layout);
    line.registry.connect(residual);
    line.registry.allocate();
    const auto result = residual(0.0, line.u, line.out);
    expect(not static_cast<bool>(result)) << fatal;
    expect(result.error().error_code == EvaluationError::other);
    expect(static_cast<bool>(residual(0.0, line.u, line.out)));
    expect(static_cast<bool>(residual(0.0, line.u, line.out)));
    expect(that % log == std::vector<std::string>{"setup", "setup", "step", "step"});
  };
};
}  // namespace

#include <boost/ut.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/phys/concepts.hpp>
#include <ansatz/phys/steps.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace ode = ansatz::ode;
namespace phys = ansatz::phys;
using core::EvaluationError;

// Twice the value at a node minus those at the nodes next to it, which are the integrals of
// products of slopes on a line with cells of length 1. Values below 0 are invalid.
template <class Real>
struct Differences {
  EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& out) const {
    const auto& [u] = in;
    if (core::any_of(u[0] < Real(0))) { return EvaluationError::invalid_state; }
    out[0] = u[0] - u[1];
    out[1] = u[1] - u[0];
    return EvaluationError::none;
  }
};

// The same, with intermediate results in scratch memory.
template <class Real>
struct DifferencesInScratch {
  struct Scratch {
    std::array<Real, 1> slope;
  };
  EvaluationError operator()(const auto& /*batch*/, const auto& in, Scratch& scratch,
                             auto& out) const {
    const auto& [u] = in;
    scratch.slope[0] = u[1] - u[0];
    out[0] = -scratch.slope[0];
    out[1] = scratch.slope[0];
    return EvaluationError::none;
  }
};

template <std::floating_point T, template <class> class Kernel>
struct OnePass {
  using value_type = T;
  static constexpr int component_count = 1;
  static constexpr int lanes = 2;
  [[nodiscard]] static auto auxiliary_fields() { return std::tuple(); }
  [[nodiscard]] static auto explicit_residual_steps() {
    return std::tuple(phys::cell_pass<core::Combine::add>(Kernel<core::Simd<T, lanes>>(),
                                                          phys::reads(phys::field::state),
                                                          phys::field::output));
  }
};

// Adds a source that is the time, on cells of length 1.
struct SourceInTime {
  using value_type = double;
  static constexpr int component_count = 1;
  static constexpr int lanes = 2;
  struct Kernel {
    double time;
    EvaluationError operator()(const auto& /*batch*/, const auto& /*in*/, auto& out) const {
      for (auto& integral : out) { integral = time / 2; }
      return EvaluationError::none;
    }
  };
  [[nodiscard]] static auto auxiliary_fields() { return std::tuple(); }
  [[nodiscard]] static auto explicit_residual_steps(double t) {
    return std::tuple(phys::cell_pass<core::Combine::add>(Kernel{t}, phys::reads(),
                                                          phys::field::output));
  }
};

using LinearSpace = mesh::FunctionSpace<1, mesh::ContinuousNodes<1>>;
template <class T, template <class> class Kernel>
using Residual = phys::CellResidual<OnePass<T, Kernel>, LinearSpace>;
static_assert(ode::ExplicitResidual<Residual<double, Differences>, linalg::Vector<double>>);
static_assert(ode::ExplicitResidual<Residual<float, Differences>, linalg::Vector<float>>);

const suite<"cell residual"> cell_residual_suite = [] {
  tag("fn:ansatz::phys::CellResidual") / "runs a pass and replaces what the output held"_test =
      []<class Physics>() {
        using T = Physics::value_type;
        const core::Context context;
        const LinearSpace space({context.communication(), {.cells = {5}, .upper = {5}}});
        core::MemoryRegistry registry(context);
        const linalg::Layout layout(registry.create_layout(space.shape()));
        linalg::Vector u = layout.create_vector<T>(core::Lifetime::persistent);
        linalg::Vector out = layout.create_vector<T>(core::Lifetime::scratch);
        phys::CellResidual residual(Physics(), space, layout);
        registry.connect(residual);
        registry.allocate();
        std::ranges::copy(std::array{1, 2, 4, 8, 16}, u.values().begin());
        std::ranges::fill(out.values(), T(100));
        for (int call = 0; call < 2; ++call) {
          expect(static_cast<bool>(residual(0.0, u, out)));
          const std::vector<T> got(out.values().begin(), out.values().end());
          expect(that % got == std::vector<T>{-16, -1, -2, -4, 23}) << "call" << call;
        }
      } |
      std::tuple<OnePass<double, Differences>, OnePass<float, Differences>,
                 OnePass<double, DifferencesInScratch>>{};

  tag("fn:ansatz::phys::CellResidual") / "gives the time to steps that depend on it"_test = [] {
    const core::Context context;
    const LinearSpace space({context.communication(), {.cells = {4}, .upper = {4}}});
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout(space.shape()));
    const linalg::Vector u = layout.create_vector<double>(core::Lifetime::persistent);
    linalg::Vector out = layout.create_vector<double>(core::Lifetime::scratch);
    phys::CellResidual residual(SourceInTime(), space, layout);
    registry.connect(residual);
    registry.allocate();
    for (const double t : {0.25, 3.0}) {
      expect(static_cast<bool>(residual(t, u, out)));
      for (const double value : out.values()) { expect(that % value == t); }
    }
  };

  tag("fn:ansatz::phys::CellResidual") / "returns the failure of a kernel"_test = [] {
    const core::Context context;
    const LinearSpace space({context.communication(), {.cells = {4}}});
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout(space.shape()));
    linalg::Vector u = layout.create_vector<double>(core::Lifetime::persistent);
    linalg::Vector out = layout.create_vector<double>(core::Lifetime::scratch);
    phys::CellResidual residual(OnePass<double, Differences>(), space, layout);
    registry.connect(residual);
    registry.allocate();
    u.values()[3] = -1;
    const auto result = residual(0.0, u, out);
    expect(not static_cast<bool>(result)) << fatal;
    expect(result.error().error_code == EvaluationError::invalid_state);
  };

  tag("fn:ansatz::phys::CellResidual") / "rejects a layout that does not fit the space"_test = [] {
    const core::Context context;
    const LinearSpace space({context.communication(), {.cells = {4}}});
    core::MemoryRegistry registry(context);
    const auto create = [&](const core::Shape& shape) {
      const linalg::Layout layout(registry.create_layout(shape));
      const phys::CellResidual residual(OnePass<double, Differences>(), space, layout);
    };
    expect(nothrow([&] { create({.owned = 4}); }));
    expect(throws<core::FatalError>([&] { create({.owned = 5}); }));
    expect(throws<core::FatalError>([&] { create({.owned = 4, .components = 2}); }));

    // They fit each other, but not the physics.
    const mesh::FunctionSpace<1, mesh::ContinuousNodes<1>, 2> two_components(
        {context.communication(), {.cells = {4}}});
    const linalg::Layout layout(registry.create_layout(two_components.shape()));
    expect(throws<core::FatalError>([&] {
      const phys::CellResidual residual(OnePass<double, Differences>(), two_components, layout);
    }));
  };
};
}  // namespace

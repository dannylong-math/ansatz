#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>
#include <ansatz/phys/valid_states.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <tuple>

#include "perfect_gas.hpp"

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace ode = ansatz::ode;
namespace phys = ansatz::phys;

constexpr test_fluids::PerfectGas gas;

const suite<"valid states"> valid_states_suite = [] {
  tag("fn:ansatz::phys::RequireValidStates") / "looks at the state of every node"_test =
      []<std::floating_point T>() {
        const core::Context context;
        core::MemoryRegistry registry(context);
        const linalg::Layout layout(registry.create_layout({.owned = 5, .components = 4}));
        linalg::Vector u = layout.create_vector<T>(core::Lifetime::persistent);
        registry.allocate();
        const phys::RequireValidStates check(gas);
        // The kinetic energy is 1 for a density of 1.
        const auto set = [&](std::size_t node, const std::array<T, 4>& state) {
          std::ranges::copy(state, u.values().begin() + static_cast<std::ptrdiff_t>(4 * node));
        };
        const std::array<T, 4> good{1, 1, -1, T(1.01)};
        for (std::size_t node = 0; node < 5; ++node) { set(node, good); }
        expect(static_cast<bool>(check(0, u)));
        constexpr T nan = std::numeric_limits<T>::quiet_NaN();
        for (std::size_t node = 0; node < 5; ++node) {
          for (const std::array<T, 4>& bad :
               {std::array<T, 4>{-1, 1, -1, 5}, {0, 0, 0, 5}, {nan, 1, -1, 5}, {1, 1, -1, -5},
                {1, 1, -1, T(0.99)}, {1, 1, nan, 5}, {1, 1, -1, nan}}) {
            set(node, bad);
            const auto result = check(0, u);
            expect(not result) << "node" << node << fatal;
            expect(result.error().error_code == core::EvaluationError::invalid_state);
          }
          set(node, good);
        }
      } | std::tuple<double, float>{};

  tag("fn:ansatz::phys::RequireValidStates") / "rejects vectors that cannot hold a flow"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 5, .components = 2}));
    const linalg::Vector u = layout.create_vector<double>(core::Lifetime::persistent);
    registry.allocate();
    expect(throws<core::FatalError>([&] { phys::RequireValidStates(gas)(0, u).ignore(); }));
  };

  // The energy falls to 0 at time 1, which is in the fourth step.
  tag("fn:ansatz::phys::RequireValidStates") / tag("fn:ansatz::ode::TimeStepper") /
      "ends a run before the state becomes impossible"_test = [](bool after_stages) {
        const core::Context context;
        core::MemoryRegistry registry(context);
        const linalg::Layout layout(registry.create_layout({.owned = 2, .components = 3}));
        linalg::Vector u = layout.create_vector<double>(core::Lifetime::persistent);
        ode::TimeStepper stepper({.end_time = 9, .time_step = 0.3, .min_time_step = 0.3}, layout);
        stepper.add_explicit_residual(
            [](double, const linalg::Vector<double>&, linalg::Vector<double>& u_dot)
                -> ode::EvaluationResult {
              u_dot.values()[5] = -1;
              return core::ok();
            });
        if (after_stages) {
          stepper.add_stage_postprocessor(phys::RequireValidStates(gas));
        } else {
          stepper.add_step_postprocessor(phys::RequireValidStates(gas));
        }
        registry.connect(stepper);
        registry.allocate();
        std::ranges::copy(std::array{1.0, 0.0, 1.0, 1.0, 0.0, 1.0}, u.values().begin());
        expect(throws<core::FatalError>([&] { stepper.solve(u).ignore(); }));
        expect(that % stepper.statistics().step == std::size_t{3});
        constexpr double tolerance = 1e-14;
        expect(approx(u.values()[5], 0.1, tolerance)) << "the last good state";
      } | std::array{false, true};

  // The energy decays with the rate 1, for which a step of 2 is too large: it ends below 0.
  tag("fn:ansatz::phys::RequireValidStates") / tag("fn:ansatz::ode::TimeStepper") /
      "makes a step smaller that ends in an impossible state"_test = [](bool after_stages) {
        const core::Context context;
        core::MemoryRegistry registry(context);
        const linalg::Layout layout(registry.create_layout({.owned = 1, .components = 3}));
        linalg::Vector u = layout.create_vector<double>(core::Lifetime::persistent);
        ode::TimeStepper stepper({.end_time = 2, .time_step = 2}, layout);
        stepper.add_explicit_residual(
            [](double, const linalg::Vector<double>& state, linalg::Vector<double>& u_dot)
                -> ode::EvaluationResult {
              u_dot.values()[2] = -state.values()[2];
              return core::ok();
            });
        if (after_stages) {
          stepper.add_stage_postprocessor(phys::RequireValidStates(gas));
        } else {
          stepper.add_step_postprocessor(phys::RequireValidStates(gas));
        }
        registry.connect(stepper);
        registry.allocate();
        std::ranges::copy(std::array{1.0, 0.0, 1.0}, u.values().begin());
        expect(static_cast<bool>(stepper.solve(u)));
        expect(that % stepper.statistics().rejected_steps == std::size_t{1});
        expect(approx(u.values()[2], std::exp(-2.0), 0.01));
      } | std::array{false, true};
};
}  // namespace

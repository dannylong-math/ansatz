#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/phys/flow_error_weights.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <ranges>
#include <utility>

#include "perfect_gas.hpp"

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace phys = ansatz::phys;
using test_fluids::PerfectGas;

static_assert(ansatz::ode::ErrorWeights<phys::FlowErrorWeights<PerfectGas>, linalg::Vector<double>>);

// A gas whose energy counts from another state.
struct ShiftedGas {
  template <core::Number Real>
  phys::FluidState<Real> state(const Real& density, const Real& energy) const {
    phys::FluidState<Real> result = PerfectGas().state(density, energy + Real(3) * density);
    result.temperature_by_density += Real(3) * result.temperature_by_energy;
    return result;
  }
};

// What is added to weights of 1 at some nodes with density, momenta and energy.
template <int Components = 4, std::size_t N>
auto weights_of(const auto& fluid, const std::array<double, N>& state, double tolerance) {
  const core::Context context;
  core::MemoryRegistry registry(context);
  const linalg::Layout layout(registry.create_layout({.owned = N / Components, .components = Components}));
  linalg::Vector u = layout.create_vector<double>(core::Lifetime::persistent);
  linalg::Vector weights = layout.create_vector<double>(core::Lifetime::persistent);
  registry.allocate();
  std::ranges::copy(state, u.values().begin());
  std::ranges::fill(weights.values(), 1.0);
  auto result = phys::FlowErrorWeights(fluid, tolerance)(u, weights);
  std::array<double, N> values{};
  std::ranges::transform(weights.values(), values.begin(), [](double w) { return w - 1; });
  return std::pair(std::move(result), values);
}

const suite<"error weights of a flow"> flow_error_weights_suite = [] {
  // The first gas moves: its thermal energy is 2 * 1.8 * 1 = 3.6 and its kinetic energy
  // 2 * (1 + 4) / 2 = 5. The second one is at rest, with a thermal energy of 0.5 * 1.8 * 2 = 1.8.
  constexpr std::array state{2.0, 2.0, -4.0, 8.6, 0.5, 0.0, 0.0, 1.8};
  constexpr double tolerance = 1e-12;

  tag("fn:ansatz::phys::FlowErrorWeights") / "fit the size of each unknown"_test = [=] {
    const auto [result, weights] = weights_of(PerfectGas(), state, 1e-3);
    expect(static_cast<bool>(result));
    const std::array want{2.0, std::sqrt(2 * 8.6), std::sqrt(2 * 8.6), 8.6,
                          0.5, std::sqrt(0.5 * 1.8), std::sqrt(0.5 * 1.8), 1.8};
    for (const std::size_t i : std::views::iota(0UZ, want.size())) {
      expect(approx(1e-3 * weights[i] * want[i], 1.0, tolerance)) << "number" << i;
    }
  };

  tag("fn:ansatz::phys::FlowErrorWeights") / "fit all momenta in three dimensions"_test = [=] {
    // The thermal energy is 3.6 and the kinetic energy 2 * (1 + 4 + 4) / 2 = 9.
    constexpr std::array in_space{2.0, 2.0, -4.0, 4.0, 12.6};
    const auto [result, weights] = weights_of<5>(PerfectGas(), in_space, 1e-3);
    expect(static_cast<bool>(result));
    const double momentum = std::sqrt(2 * 12.6);
    const std::array want{2.0, momentum, momentum, momentum, 12.6};
    for (const std::size_t i : std::views::iota(0UZ, want.size())) {
      expect(approx(1e-3 * weights[i] * want[i], 1.0, tolerance)) << "number" << i;
    }
  };

  tag("fn:ansatz::phys::FlowErrorWeights") /
      "do not depend on the state from which the energy counts"_test = [=] {
        std::array shifted = state;
        shifted[3] -= 3 * shifted[0];
        shifted[7] -= 3 * shifted[4];
        const auto [result, want] = weights_of(PerfectGas(), state, 1e-3);
        const auto [shifted_result, got] = weights_of(ShiftedGas(), shifted, 1e-3);
        expect(static_cast<bool>(result));
        expect(static_cast<bool>(shifted_result));
        for (const std::size_t i : std::views::iota(0UZ, want.size())) {
          expect(approx(got[i] / want[i], 1.0, tolerance)) << "number" << i;
        }
      };

  tag("fn:ansatz::phys::FlowErrorWeights") / "report an impossible state"_test = [=] {
    std::array bad = state;
    bad[4] = -0.5;
    const auto result = weights_of(PerfectGas(), bad, 1e-3).first;
    expect(not result) << fatal;
    expect(result.error().error_code == core::EvaluationError::invalid_state);
  };

  tag("fn:ansatz::phys::FlowErrorWeights") / "reject what makes no sense"_test = [] {
    for (const double bad : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()}) {
      expect(throws<core::FatalError>([&] {
        [[maybe_unused]] const phys::FlowErrorWeights weights(PerfectGas(), bad);
      })) << "tolerance" << bad;
    }
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 5, .components = 2}));
    const linalg::Vector u = layout.create_vector<double>(core::Lifetime::persistent);
    linalg::Vector weights = layout.create_vector<double>(core::Lifetime::persistent);
    registry.allocate();
    expect(throws<core::FatalError>([&] {
      phys::FlowErrorWeights(PerfectGas(), 1e-3)(u, weights).ignore();
    })) << "two components";
  };
};
}  // namespace

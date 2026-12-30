// Derivatives in several threads at once, which share the functions. Also built with
// ThreadSanitizer, see CMakeLists.txt.
#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>

#include <array>
#include <thread>
#include <tuple>
#include <vector>

#include "derivative_loops.hpp"

namespace {
using namespace boost::ut;
using namespace derivative_loops;

// Each thread calculates all points into arrays of its own.
template <class Real, class F, class Inputs>
void expect_same_in_threads(const F& f, const Inputs& in) {
  const auto run = [&] {
    return evaluate<Real>(f, in, [](core::LocalIndex size, const auto& body) {
      core::backend::Serial().for_each({.begin = 0, .end = size}, body);
    });
  };
  std::array<decltype(run()), 4> results;
  {
    std::vector<std::jthread> threads;
    threads.reserve(results.size());
    for (auto& result : results) {
      threads.emplace_back([&run, &result] {
        for (int repetition = 0; repetition < 20; ++repetition) { result = run(); }
      });
    }
  }
  const auto want = run();
  for (const auto& result : results) { expect(result == want); }
}

const suite<"derivatives in threads"> derivatives_in_threads_suite = [] {
  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") /
      tag("fn:ansatz::core::WithDerivative") /
      "threads do not disturb each other"_test = []<class Real>() {
    using T = LaneNumber<Real>;
    expect_same_in_threads<Real>(IdealGas{}, gas_states<T>());
    const Stated stated{core::WithDerivative{
        stated_derivatives::Temperature{.gas = &stated_derivatives::gas}}};
    expect_same_in_threads<Real>(stated, stated_inputs<T>());
  } | std::tuple<double, core::Simd<double, 4>, core::Simd<float, 8>>{};
};
}  // namespace

#include <boost/ut.hpp>
#include <ansatz/core/alpaka.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/reduce.hpp>

#include "backend_checks.hpp"
#include "child_process.hpp"
#include "held_alpaka.hpp"
#include "pass_checks.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <semaphore>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::EvaluationError;
using core::LocalIndex;
using core::backend::Alpaka;
using core::backend::Serial;

using Early = Alpaka<alpaka::queueKind::NonBlocking>;

static_assert(core::Backend<Alpaka<>>);
static_assert(core::Backend<Early>);
static_assert(core::Backend<HeldAlpaka>);

constexpr LocalIndex size = 1000;

// The outcome of a loop, with numbers as bits: two NaNs can be equal, and 0.0 is not -0.0.
struct Outcome {
  std::vector<std::uint64_t> numbers;
  EvaluationError error;
  std::string message;
  std::uint64_t sum;
};

// Fails at each multiple of `period`, with two codes in turn. Never fails if it is 0.
template <class B>
Outcome run(LocalIndex period) {
  const core::Context context{B()};
  std::vector<double> numbers(static_cast<std::size_t>(size));
  double* const x = numbers.data();
  const auto result = core::for_each(context, {.begin = 1, .end = size}, [=](LocalIndex i) {
    x[i] = std::log(0.1 * i) / 3; // rounded
    if (period == 0 or i % period != 0) { return EvaluationError::none; }
    x[i] = std::nan("");
    return i / period % 2 == 0 ? EvaluationError::other : EvaluationError::invalid_state;
  });
  const double sum = core::reduce(
      context, {.begin = 0, .end = size}, 0.0, std::plus<>(),
      [=](LocalIndex i) { return std::isnan(x[i]) ? 0.0 : x[i]; });

  Outcome outcome{.numbers = {},
                  .error = result ? EvaluationError::none : result.error().error_code,
                  .message = result ? "" : std::string(result.error().message),
                  .sum = std::bit_cast<std::uint64_t>(sum)};
  for (const double number : numbers) {
    outcome.numbers.push_back(std::bit_cast<std::uint64_t>(number));
  }
  return outcome;
}

// Many cells add to each of five places, with numbers that are rounded.
template <class B>
std::vector<std::uint64_t> run_rounding_pass() {
  const core::Context context{B()};
  constexpr LocalIndex cells = 203;
  Numbers<double> in{std::vector<double>(cells)};
  for (std::size_t i = 0; i < in.numbers.size(); ++i) {
    in.numbers[i] = std::sin(static_cast<double>(i)) / 3;
  }
  Numbers<double> out{std::vector<double>(5, 0.1)};
  const auto result = core::run_pass(
      context, core::CellBatches<4>({.begin = 0, .end = cells}),
      [](const auto& /*batch*/, const auto& reads, auto& local) {
        const auto& [u] = reads;
        local = {u[0] / 7, u[0] * u[0]};
        return EvaluationError::none;
      },
      std::tuple{core::gather_from(in, PerCell())},
      core::scatter_into<core::Combine::add>(out, Ring{5}));
  expect(static_cast<bool>(result));
  std::vector<std::uint64_t> bits;
  bits.reserve(out.numbers.size());
  for (const double number : out.numbers) { bits.push_back(std::bit_cast<std::uint64_t>(number)); }
  return bits;
}

const suite<"alpaka"> alpaka_suite = [] {
  add_backend_tests<Serial>("ansatz::core::backend::Serial");
  add_backend_tests<Alpaka<>>("ansatz::core::backend::Alpaka");
  add_backend_tests<Early>("ansatz::core::backend::Alpaka");
  add_backend_tests<HeldAlpaka>("ansatz::core::backend::Alpaka");
  add_loop_tests<Serial, Alpaka<>, Early>();
  add_pass_tests<Alpaka<>, Early>();

  tag("fn:ansatz::core::backend::Alpaka::for_each") /
      tag("fn:ansatz::core::backend::Alpaka::reduce") /
      "gives the same bits as the serial backend"_test = []<class B>() {
    // Without failures, with many, with one at the last index, and with none in the range.
    for (const LocalIndex period : {LocalIndex{0}, LocalIndex{7}, size - 1, size}) {
      const Outcome want = run<Serial>(period);
      const Outcome got = run<B>(period);
      expect(that % (want.error != EvaluationError::none) == (period == 7 or period == size - 1));
      expect(got.error == want.error) << "period=" << period;
      expect(that % got.message == want.message) << "period=" << period;
      expect(that % got.numbers == want.numbers) << "period=" << period;
      expect(that % got.sum == want.sum) << "period=" << period;
    }
    // Another order changes the sum, so the comparison above could fail.
    expect(that % run<Backward>(0).sum != run<Serial>(0).sum);
  } | std::tuple<Alpaka<>, Early>{};

  tag("fn:ansatz::core::run_pass") /
      "gives the same bits as on the serial backend"_test = []<class B>() {
    const auto want = run_rounding_pass<Serial>();
    expect(that % run_rounding_pass<B>() == want);
    // Another order changes the sums, so the comparison above could fail.
    expect(run_rounding_pass<Backward>() != want);
  } | std::tuple<Alpaka<>, Early>{};

  tag("fn:ansatz::core::backend::Alpaka::for_each") / "runs on the calling thread"_test = [] {
    const auto caller = std::this_thread::get_id();
    bool same = false;
    const Alpaka backend;
    backend.for_each({.begin = 0, .end = 1},
                     [&](LocalIndex) { same = std::this_thread::get_id() == caller; });
    expect(same); // without wait(), as it has returned after the loop
  };

  tag("fn:ansatz::core::backend::Alpaka::for_each") /
      tag("fn:ansatz::core::backend::Alpaka::wait") /
      "can return before the loop is done"_test = [] {
    std::binary_semaphore returned{0};
    bool in_time = false;
    const Early backend;
    backend.for_each({.begin = 0, .end = 1}, [&](LocalIndex) {
      in_time = returned.try_acquire_for(std::chrono::seconds(10));
    });
    returned.release();
    backend.wait();
    expect(in_time);
  };

  tag("fn:ansatz::core::backend::Alpaka::for_each") /
      "an exception ends the program"_test = []<class B>() {
    const auto [died, output] = run_in_child([] {
      const core::Context context{B()};
      core::for_each(context, {.begin = 0, .end = 1}, [](LocalIndex) -> EvaluationError {
        core::fatal("thrown by a body");
      }).ignore();
    });
    expect(died);
    expect(output.contains("thrown by a body")) << output;
  } | std::tuple<Alpaka<>, Early>{};

  tag("fn:ansatz::core::backend::Alpaka::available_memory") /
      "arrays that need more memory than there is are refused"_test = [] {
    if (not Serial::available_memory()) {
      expect(true) << "it is not known on this system";
      return;
    }
    const core::Context context{Alpaka()};
    core::MemoryRegistry registry(context);
    const core::Layout layout =
        registry.create_layout({.owned = std::numeric_limits<LocalIndex>::max()});
    const std::vector arrays = layout.create_block<double>(1000);  // 16 TB
    std::string message;
    try {
      registry.allocate();
    } catch (const core::FatalError& error) {
      message = error.message();
    }
    expect(message.contains(" available. ")) << message;
  };

  tag("fn:ansatz::core::Array") / "an array ends after the loops that read it"_test = [] {
    const core::Context context{HeldAlpaka()};
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 1000});
    double sum = 0;
    const auto start_to_add = [&](const auto& array) {
      context.backend().for_each(
          {.begin = 0, .end = 1000},
          [x = array.values().data(), to = &sum](LocalIndex i) { *to += x[i]; });
    };
    auto array = layout.create_array<double>(core::Lifetime::scratch);
    auto other = layout.create_array<double>(core::Lifetime::scratch);
    registry.allocate();
    std::ranges::fill(array.values(), 1.0);
    start_to_add(std::as_const(array));
    array = std::move(other);  // releases the memory of the first one
    expect(that % sum == 1000.0);

    std::ranges::fill(array.values(), 1.0);
    try {
      const auto local = std::move(array);
      start_to_add(local);
      throw std::runtime_error("");
    } catch (const std::runtime_error&) {
      expect(that % sum == 2000.0) << "after an exception";
    }
  };

  tag("fn:ansatz::core::backend::Alpaka::allocate") / "too much memory is a fatal error"_test = [] {
    expect(throws<core::FatalError>([] {
      const auto numbers = Alpaka().allocate<double>(std::numeric_limits<std::size_t>::max());
    }));
  };
};
}  // namespace

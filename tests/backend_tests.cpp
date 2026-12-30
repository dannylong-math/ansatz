#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>

#include "backend_checks.hpp"

#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::LocalIndex;
using core::backend::Serial;

static_assert(core::Backend<Serial>);
static_assert(core::Backend<Backward>);
static_assert(not core::Backend<int>);

// The sanitizers end the program on an allocation that is too large, unless told otherwise.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
constexpr bool allocation_can_fail = false;
#else
constexpr bool allocation_can_fail = true;
#endif

template <class T>
void expect_usable_memory() {
  const auto numbers = Serial().allocate<T>(3);
  expect(that % (reinterpret_cast<std::uintptr_t>(numbers.get()) % 64) == 0U);
  for (std::size_t i = 0; i < 3; ++i) { numbers[i] = static_cast<T>(i); }
  expect(that % numbers[2] == T{2});
}

// Needs a larger alignment than what every array gets.
struct alignas(256) Block {
  double value;
};

const suite<"backend"> backend_suite = [] {
  add_backend_tests<Serial>("ansatz::core::backend::Serial");
  add_backend_tests<Backward>("Backward");

  tag("fn:ansatz::core::backend::Serial::allocate") /
      "gives aligned memory that can be written"_test = [] {
    expect_usable_memory<float>();
    expect_usable_memory<double>();
  };

  tag("fn:ansatz::core::backend::Serial::allocate") / "respects a larger alignment"_test = [] {
    // Several at once, as a single one could be aligned by chance.
    std::vector<decltype(Serial().allocate<Block>(1))> arrays(8);
    for (auto& array : arrays) {
      array = Serial().allocate<Block>(1);
      expect(that % (reinterpret_cast<std::uintptr_t>(array.get()) % 256) == 0U);
    }
  };

  tag("fn:ansatz::core::backend::Serial::allocate") / "accepts an empty array"_test = [] {
    expect(nothrow([] { const auto numbers = Serial().allocate<double>(0); }));
  };

  tag("fn:ansatz::core::backend::Serial::allocate") / "too much memory is a fatal error"_test = [] {
    constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
    // The size in bytes of the first does not fit into an integer, and would wrap around to 8.
    std::vector<std::size_t> counts{max / sizeof(double) + 2};
    if (allocation_can_fail) { counts.push_back(max / sizeof(double) / 4); }
    for (const std::size_t count : counts) {
      try {
        const auto numbers = Serial().allocate<double>(count);
        expect(false) << "nothing was thrown for" << count;
      } catch (const core::FatalError& error) {
        expect(that % std::string{error.message()} ==
               "not enough memory for " + std::to_string(count) + " numbers of 8 bytes");
      }
    }
  };

  tag("fn:ansatz::core::backend::Serial::available_memory") / "is known on Linux"_test = [] {
    const auto available = Serial::available_memory();
#ifdef __linux__
    // An independent source, as a wrong unit would be off by a factor of 1024.
    const auto installed =
        static_cast<std::size_t>(sysconf(_SC_PHYS_PAGES)) * static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    expect(available.has_value()) << fatal;
    expect(that % *available < installed);
    expect(that % *available > installed / 512);
#else
    expect(not available.has_value());
#endif
  };

  tag("fn:ansatz::core::backend::Serial::for_each") / "visits the indices in order"_test = [] {
    std::vector<LocalIndex> visited;
    Serial().for_each({.begin = 2, .end = 5}, [&](LocalIndex i) { visited.push_back(i); });
    expect(that % visited == std::vector<LocalIndex>{2, 3, 4});
  };

  tag("fn:ansatz::core::backend::Serial::reduce") / "combines in the order of the indices"_test = [] {
    const auto append = [](LocalIndex digits, LocalIndex digit) { return 10 * digits + digit; };
    const auto itself = [](LocalIndex i) { return i; };
    expect(that % Serial().reduce({.begin = 2, .end = 5}, LocalIndex{0}, append, itself) == 234);
  };
};
}  // namespace

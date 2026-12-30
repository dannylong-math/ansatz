#include <boost/ut.hpp>
#include <ansatz/core/annotations.hpp>
#include <ansatz/core/if_any.hpp>
#include <ansatz/core/simd.hpp>

#include <cstdint>
#include <latch>
#include <source_location>
#include <thread>
#include <vector>

#include "simd_support.hpp"

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::Simd;
using simd_support::all_simd_types;
using simd_support::expect_lanes_agree;
using simd_support::sample;

// The work changes only the lanes that need it, although it runs for all of them.
struct Correction {
  template <class Real>
  ANSATZ_FUNCTION Real operator()(Real x) const {
    Real result = x;
    core::if_any(x > 1, [&] { result = core::select(x > 1, x * x, result); });
    return result;
  }
};

std::vector<core::IfAnyCount> counts_on_line(std::uint_least32_t line) {
  auto counts = core::if_any_counts();
  std::erase_if(counts, [line](const auto& count) { return count.where.line() != line; });
  return counts;
}

const suite<"if_any"> if_any_suite = [] {
  tag("fn:ansatz::core::if_any") / "runs the work once if any lane needs it"_test = []<class V>() {
    const V x([](int lane) { return typename V::value_type(lane); });
    for (int lane = 0; lane < V::size; ++lane) {
      int runs = 0;
      core::if_any(x == lane, [&] { ++runs; });
      expect(that % runs == 1) << "lane=" << lane;
    }
  } | all_simd_types{};

  tag("fn:ansatz::core::if_any") / "skips work that no lane needs"_test = []<class V>() {
    int runs = 0;
    core::if_any(V(1) < 0, [&] { ++runs; });
    expect(that % runs == 0);
  } | all_simd_types{};

  tag("fn:ansatz::core::if_any") / "is an ordinary branch for plain numbers"_test = [] {
    int runs = 0;
    core::if_any(1.0 < 0, [&] { ++runs; });
    expect(that % runs == 0);
    core::if_any(1.0 > 0, [&] { ++runs; });
    expect(that % runs == 1);
  };

  tag("fn:ansatz::core::if_any") / "a kernel agrees with plain numbers"_test = []<class V>() {
    for (int offset = 0; offset < 17; ++offset) {
      expect_lanes_agree<V>(Correction{}, sample<V>(offset));
    }
  } | all_simd_types{};

#ifndef NDEBUG
  tag("fn:ansatz::core::if_any_counts") / tag("fn:ansatz::core::reset_if_any_counts") /
      "tells how often each call ran its work"_test = [] {
    const Simd<double, 2> x([](int lane) { return double(lane); });
    core::reset_if_any_counts();
    for (int limit = 0; limit < 5; ++limit) {
      core::if_any(x >= limit, [] {});  // true for limits 0 and 1
      core::if_any(x < limit, [] {});   // true for limits 1 to 4
    }
    const auto here = std::source_location::current();
    const auto first = counts_on_line(here.line() - 3);
    const auto second = counts_on_line(here.line() - 2);
    expect(that % first.size() == 1) << fatal;
    expect(that % second.size() == 1) << fatal;
    expect(that % first[0].reached == 5);
    expect(that % first[0].taken == 2);
    expect(that % second[0].reached == 5);
    expect(that % second[0].taken == 4);

    core::reset_if_any_counts();
    const auto after = counts_on_line(here.line() - 3);
    expect(that % after.size() == 1) << fatal;
    expect(that % after[0].reached == 0);
    expect(that % after[0].taken == 0);
  };

  tag("fn:ansatz::core::if_any_counts") / "counts calls from several threads"_test = [] {
    constexpr int calls = 100'000;
    const auto here = std::source_location::current();
    const auto kernel = [](double x) { core::if_any(x > 0, [] {}); };
    std::latch both_ready(2);  // so that the threads count at the same time
    const auto repeat = [&] {
      both_ready.arrive_and_wait();
      for (int i = 0; i < calls; ++i) { kernel(i % 2); }
    };
    std::thread other(repeat);
    repeat();
    other.join();
    const auto counts = counts_on_line(here.line() + 1);
    expect(that % counts.size() == 1) << fatal;
    expect(that % counts[0].reached == 2 * calls);
    expect(that % counts[0].taken == calls);
  };
#else
  tag("fn:ansatz::core::if_any_counts") / "is empty without assertions"_test = [] {
    core::if_any(1.0 > 0, [] {});
    expect(core::if_any_counts().empty());
  };
#endif
};
}  // namespace

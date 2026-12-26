#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/monitors.hpp>
#include <ansatz/core/schedule.hpp>

#include <functional>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;

struct Statistics {
  int step = 0;
};

const suite<"monitors"> monitors_suite = [] {
  tag("fn:ansatz::core::Monitors::add") / "each monitor has a schedule of its own"_test = [] {
    core::Monitors<Statistics> monitors;
    std::vector<int> all;
    std::vector<int> some;
    monitors.add([&](const Statistics& statistics) { all.push_back(statistics.step); });
    monitors.add([&](const Statistics& statistics) { some.push_back(statistics.step); },
                 core::EverySteps(2));
    for (int step = 0; step < 5; ++step) { monitors.notify({.step = step}); }
    expect(that % all == std::vector{0, 1, 2, 3, 4});
    expect(that % some == std::vector{0, 2, 4});
  };

  tag("fn:ansatz::core::Monitors::notify") / "schedules and callbacks can keep a state"_test = [] {
    struct Once {
      bool is_new = true;
      bool is_due(const Statistics& /*statistics*/) { return std::exchange(is_new, false); }
    };
    core::Monitors<Statistics> monitors;
    std::vector<int> calls;
    monitors.add([&calls, count = 10](const Statistics& /*statistics*/) mutable {
      calls.push_back(count++);
    });
    monitors.add([&calls](const Statistics& /*statistics*/) { calls.push_back(0); }, Once());
    monitors.notify({});
    monitors.notify({});
    expect(that % calls == std::vector{10, 0, 11}) << "in the order in which they were added";
  };

  tag("fn:ansatz::core::Monitors::add") / "an empty function is a fatal error"_test = [] {
    core::Monitors<Statistics> monitors;
    expect(throws<core::FatalError>([&] { monitors.add(std::function<void(const Statistics&)>()); }));
  };
};
}  // namespace

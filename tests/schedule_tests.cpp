#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/schedule.hpp>

#include <concepts>
#include <cstddef>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;

// Statistics of two different loops, and some without a number of steps.
struct TimeStatistics {
  double time = 0;
  std::size_t step = 0;
};
struct SolverStatistics {
  int step = 0;
  double residual = 1;
};
struct Residual {
  double residual = 1;
};
struct FractionalStep {
  double step = 0;
};
struct WhetherStepped {
  bool step = false;
};

static_assert(core::Schedule<core::EverySteps, TimeStatistics>);
static_assert(core::Schedule<core::EverySteps, SolverStatistics>);
static_assert(not core::Schedule<core::EverySteps, Residual>);
static_assert(not core::Schedule<core::EverySteps, FractionalStep>);
static_assert(not core::Schedule<core::EverySteps, WhetherStepped>);
static_assert(not std::constructible_from<core::EverySteps, bool>);
static_assert(core::Schedule<core::Always, TimeStatistics>);
static_assert(core::Schedule<core::Always, Residual>);

// Archetype: a schedule with nothing but what the concept lists. It can only be asked if it is
// not const, as a schedule may keep a state.
struct Once {
  Once(const Once&) = delete;
  bool is_due(const Residual& statistics) {
    const bool due = not done && statistics.residual < 0.5;
    done = done || due;
    return due;
  }
  bool done;
};
static_assert(core::Schedule<Once, Residual>);
static_assert(not core::Schedule<const Once, Residual>);
static_assert(not core::Schedule<Once, TimeStatistics>);

struct AnswersWithNumber {
  int is_due(const Residual& /*statistics*/) { return 1; }
};
static_assert(not core::Schedule<AnswersWithNumber, Residual>);

template <class Statistics>
std::vector<int> due_steps(core::Schedule<Statistics> auto schedule, int steps) {
  std::vector<int> due;
  Statistics statistics;
  for (int i = 0; i <= steps; ++i) {
    if (schedule.is_due(statistics)) { due.push_back(i); }
    ++statistics.step;
  }
  return due;
}

const suite<"schedule"> schedule_suite = [] {
  tag("fn:ansatz::core::EverySteps") /
      "is due at each multiple, for any statistics with steps"_test = [] {
    using Steps = std::vector<int>;
    expect(that % due_steps<TimeStatistics>(core::EverySteps(3), 10) == Steps{0, 3, 6, 9});
    expect(that % due_steps<SolverStatistics>(core::EverySteps(3), 10) == Steps{0, 3, 6, 9});
    expect(that % due_steps<SolverStatistics>(core::EverySteps(1), 2) == Steps{0, 1, 2});
  };

  tag("fn:ansatz::core::EverySteps") / "gives the same answer when it is asked again"_test = [] {
    const core::EverySteps schedule(2);
    const TimeStatistics statistics{.time = 0.1, .step = 4};
    expect(schedule.is_due(statistics));
    expect(schedule.is_due(statistics));
  };

  tag("fn:ansatz::core::EverySteps") / "rejects a distance that is not positive"_test = [] {
    expect(throws<core::FatalError>([] { core::EverySteps(0); }));
    expect(throws<core::FatalError>([] { core::EverySteps(std::size_t{0}); }));
    expect(throws<core::FatalError>([] { core::EverySteps(-1); }));
  };

  tag("fn:ansatz::core::Always") / "is due whatever the statistics are"_test = [] {
    expect(core::Always::is_due(Residual{}));
    expect(that % due_steps<SolverStatistics>(core::Always(), 2) == std::vector<int>{0, 1, 2});
  };
};
}  // namespace

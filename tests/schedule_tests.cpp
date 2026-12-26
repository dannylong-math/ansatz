#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/schedule.hpp>

#include <concepts>
#include <cstddef>
#include <limits>
#include <tuple>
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
struct WholeTime {
  int time = 0;
};

static_assert(core::Schedule<core::EverySteps, TimeStatistics>);
static_assert(core::Schedule<core::EverySteps, SolverStatistics>);
static_assert(not core::Schedule<core::EverySteps, Residual>);
static_assert(not core::Schedule<core::EverySteps, FractionalStep>);
static_assert(not core::Schedule<core::EverySteps, WhetherStepped>);
static_assert(not std::constructible_from<core::EverySteps, bool>);
static_assert(core::Schedule<core::Always, TimeStatistics>);
static_assert(core::Schedule<core::Always, Residual>);

static_assert(core::TimedSchedule<core::AtTimes, TimeStatistics>);
static_assert(core::TimedSchedule<core::EveryInterval, TimeStatistics>);
static_assert(not core::Schedule<core::AtTimes, SolverStatistics>);
static_assert(not core::Schedule<core::EveryInterval, SolverStatistics>);
static_assert(not core::Schedule<core::AtTimes, WholeTime>);
static_assert(not core::TimedSchedule<core::EverySteps, TimeStatistics>);

using Timed = core::AnyOf<core::AtTimes, core::EverySteps>;
static_assert(core::TimedSchedule<Timed, TimeStatistics>);
static_assert(core::TimedSchedule<core::AllOf<Timed, core::EverySteps>, TimeStatistics>);
static_assert(not core::Schedule<Timed, SolverStatistics>);
static_assert(core::Schedule<core::AnyOf<core::EverySteps, core::Always>, SolverStatistics>);
static_assert(core::Schedule<core::AllOf<core::EverySteps, core::Always>, SolverStatistics>);
static_assert(not core::TimedSchedule<core::AnyOf<core::EverySteps, core::Always>, TimeStatistics>);
static_assert(not core::TimedSchedule<core::AllOf<core::EverySteps, core::Always>, TimeStatistics>);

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

// The times at which a schedule is due, if it is asked at each of these.
std::vector<double> due_times(core::Schedule<TimeStatistics> auto schedule,
                              const std::vector<double>& times) {
  std::vector<double> due;
  for (const double time : times) {
    if (schedule.is_due(TimeStatistics{.time = time})) { due.push_back(time); }
  }
  return due;
}

// Is due every second time it is asked, and asks for a time that it is given.
struct EverySecondQuestion {
  double next = 0;
  int questions = 0;
  bool is_due(const TimeStatistics& /*statistics*/) { return ++questions % 2 == 0; }
  [[nodiscard]] double next_time(const TimeStatistics& /*statistics*/) const { return next; }
};

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();
using Times = std::vector<double>;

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

  tag("fn:ansatz::core::AtTimes") / "is due at the first step at or after each time"_test = [] {
    const core::AtTimes schedule{0.75, 0.25, 0.25};  // in any order
    expect(that % due_times(schedule, {0, 0.25, 0.5, 0.75, 1}) == Times{0.25, 0.75});
    expect(that % due_times(schedule, {0, 0.2, 0.3, 0.4, 0.8}) == Times{0.3, 0.8});
    expect(that % due_times(schedule, {0, 2, 3}) == Times{2}) << "once for all that were passed";
    expect(that % due_times(core::AtTimes(Times{}), {0, 1}) == Times{});
  };

  tag("fn:ansatz::core::AtTimes") / "counts the start, but nothing before it"_test = [] {
    const core::AtTimes schedule{-1, 0, 0.5};
    expect(that % due_times(schedule, {0, 0.5, 1}) == Times{0, 0.5});
    expect(that % due_times(schedule, {0.25, 1}) == Times{1});
  };

  tag("fn:ansatz::core::AtTimes") / tag("fn:ansatz::core::EveryInterval") /
      "starts again when the time goes back, or stays"_test = [] {
    const Times twice{0, 0.5, 1, 0, 0.5, 1};
    expect(that % due_times(core::AtTimes{0, 1}, twice) == Times{0, 1, 0, 1});
    expect(that % due_times(core::EveryInterval(1), twice) == Times{0, 1, 0, 1});
    expect(that % due_times(core::AtTimes{0, 1}, {0, 0, 1}) == Times{0, 0, 1});
    expect(that % due_times(core::EveryInterval(1), {0, 0, 1}) == Times{0, 0, 1});
  };

  // 3 * 0.1 is the number after 0.3.
  tag("fn:ansatz::core::AtTimes") / tag("fn:ansatz::core::EveryInterval") /
      "times that differ by rounding are the same"_test = [] {
    const double above = 3 * 0.1;
    expect(that % above > 0.3) << fatal;
    expect(that % due_times(core::AtTimes{above}, {0, 0.3, above, 0.4}) == Times{0.3});
    expect(that % due_times(core::AtTimes{0.3}, {above, 0.4}) == Times{above});
    expect(that % due_times(core::EveryInterval(0.1), {0.25, 0.3, above, 0.35}) == Times{0.3});
    expect(that % due_times(core::EveryInterval(0.1), {0.3, above, 0.35}) == Times{0.3});
    // Close to 0, the rounding is that of the times before.
    expect(that % due_times(core::AtTimes{0}, {-0.1, -1e-17, 0.1}) == Times{-1e-17});
    // The third one is -3.3 + 3 * 1.1, which is a little above 0.
    expect(that % due_times(core::EveryInterval(1.1, -3.3), {0, 0.5}) == Times{0});
    expect(that % due_times(core::AtTimes{0.3 + 1e-14}, {0.3, 0.4}) == Times{0.4});
  };

  tag("fn:ansatz::core::EveryInterval") / "is due at each multiple, also below zero"_test = [] {
    const Times quarters{-0.5, -0.25, 0, 0.25, 0.5, 0.75, 1};
    expect(that % due_times(core::EveryInterval(0.5), quarters) == Times{-0.5, 0, 0.5, 1});
    expect(that % due_times(core::EveryInterval(0.5, 0.25), quarters) == Times{-0.25, 0.25, 0.75});
    expect(that % due_times(core::EveryInterval(0.5), {0.1, 0.4, 0.6, 0.9, 3.1, 3.2}) ==
           Times{0.6, 3.1});
    expect(that % due_times(core::EveryInterval(1e-20), {1, 2, 3}) == Times{1, 2, 3})
        << "an interval below the resolution of the time";
  };

  tag("fn:ansatz::core::AtTimes::next_time") / "names the time after the last one asked"_test = [] {
    core::AtTimes schedule{0.3, 1};
    const auto next_after = [&schedule](double time) {
      const TimeStatistics statistics{.time = time};
      std::ignore = schedule.is_due(statistics);
      return schedule.next_time(statistics);
    };
    expect(that % next_after(0) == 0.3);
    expect(that % next_after(0.3) == 1.0);
    expect(that % next_after(1) == infinity);
    expect(that % next_after(0.5) == 1.0) << "after a new start";
  };

  tag("fn:ansatz::core::EveryInterval::next_time") / "does not add up rounding errors"_test = [] {
    core::EveryInterval schedule(0.1, 2);
    TimeStatistics statistics{.time = 2};
    for (int i = 0; i < 100'000; ++i) {
      expect(schedule.is_due(statistics)) << "i=" << i << fatal;
      statistics.time = schedule.next_time(statistics);
    }
    expect(that % statistics.time == 2 + (100'000 * 0.1));
  };

  tag("fn:ansatz::core::AtTimes") / tag("fn:ansatz::core::EveryInterval") /
      "rejects times that cannot work"_test = [] {
    expect(throws<core::FatalError>([] { core::AtTimes{0, nan}; }));
    expect(throws<core::FatalError>([] { core::AtTimes{infinity}; }));
    expect(throws<core::FatalError>([] { core::EveryInterval(0); }));
    expect(throws<core::FatalError>([] { core::EveryInterval(-1); }));
    expect(throws<core::FatalError>([] { core::EveryInterval{nan}; }));
    expect(throws<core::FatalError>([] { core::EveryInterval{infinity}; }));
    expect(throws<core::FatalError>([] { core::EveryInterval(1, nan); }));
  };

  tag("fn:ansatz::core::AnyOf") / "is due when one of the schedules is"_test = [] {
    const core::AnyOf schedule(core::EverySteps(3), core::EverySteps(2));
    expect(that % due_steps<SolverStatistics>(schedule, 7) == std::vector<int>{0, 2, 3, 4, 6});
  };

  tag("fn:ansatz::core::AllOf") / "is due when all of the schedules are"_test = [] {
    const core::AllOf schedule(core::EverySteps(3), core::EverySteps(2));
    expect(that % due_steps<SolverStatistics>(schedule, 13) == std::vector<int>{0, 6, 12});
  };

  // Otherwise a schedule with a state would miss a step.
  tag("fn:ansatz::core::AnyOf") / tag("fn:ansatz::core::AllOf") /
      "asks every schedule at each step"_test = [] {
    const Times times{1, 2, 3, 4};
    const EverySecondQuestion second;
    expect(that % due_times(core::AnyOf(core::AtTimes{1, 3}, second), times) == Times{1, 2, 3, 4});
    expect(that % due_times(core::AnyOf(second, core::AtTimes{1, 2}), times) == Times{1, 2, 4});
    expect(that % due_times(core::AllOf(core::AtTimes{3, 4}, second), times) == Times{4});
    expect(that % due_times(core::AllOf(second, core::AtTimes{2, 3}), times) == Times{2});
  };

  tag("fn:ansatz::core::AnyOf::next_time") / tag("fn:ansatz::core::AllOf::next_time") /
      "is the first one of all schedules"_test = [] {
    const auto next = [](auto schedule) {
      const TimeStatistics statistics{.time = 1};
      std::ignore = schedule.is_due(statistics);
      return schedule.next_time(statistics);
    };
    const core::AtTimes at_times{0, 2.5};
    expect(that % next(core::AnyOf(at_times, core::EveryInterval(2))) == 2.0);
    expect(that % next(core::AnyOf(at_times, core::EveryInterval(3))) == 2.5);
    expect(that % next(core::AnyOf(core::EverySteps(1), at_times)) == 2.5);
    expect(that % next(core::AnyOf(EverySecondQuestion{.next = 1}, at_times)) == 2.5)
        << "ignores a time that has passed";
    expect(that % next(core::AnyOf(EverySecondQuestion{.next = nan}, at_times)) == 2.5);
    expect(that % next(core::AllOf(at_times, core::EveryInterval(2))) == 2.0);
    expect(that % next(core::AllOf(core::EverySteps(1), at_times)) == 2.5);
    expect(that % next(core::AllOf(at_times, EverySecondQuestion{.next = 1})) == 2.5);
    expect(that % next(core::AllOf(core::AtTimes{0}, core::AtTimes{1})) == infinity);
  };

  tag("fn:ansatz::core::ask") / "answers both questions, for any schedule"_test = [] {
    const TimeStatistics statistics{.time = 1, .step = 1};
    const auto check = [&](auto schedule, bool is_due, double next_time) {
      const core::ScheduleAnswer answer = core::ask(schedule, statistics);
      expect(that % answer.is_due == is_due);
      expect(that % answer.next_time == next_time);
    };
    check(core::AtTimes{1, 2}, true, 2);
    check(core::EveryInterval(3), false, 3);
    check(core::EverySteps(1), true, infinity);
    check(EverySecondQuestion{.next = 0.5}, false, infinity);
    check(EverySecondQuestion{.next = 1}, false, infinity);
    check(EverySecondQuestion{.next = nan}, false, infinity);
    core::EverySteps for_solvers(2);
    expect(core::ask(for_solvers, SolverStatistics{.step = 4}).is_due);
  };
};
}  // namespace

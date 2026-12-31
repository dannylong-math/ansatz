#include <boost/ut.hpp>
#include <ansatz/core/for_each.hpp>
#include <ansatz/core/reduce.hpp>

#include "backend_checks.hpp"
#include "child_process.hpp"

#include <functional>
#include <list>
#include <source_location>
#include <span>
#include <string_view>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::EvaluationError;
using core::LocalIndex;

// Whether core::for_each takes this container and this function.
template <class Elements, class Body>
concept Loops = requires(const core::Context<>& context, Elements elements, Body body) {
  core::for_each(context, elements, body);
};
using ReadsNumber = EvaluationError (*)(const int&);
using WritesNumber = EvaluationError (*)(int&);
static_assert(Loops<std::vector<int>&, WritesNumber>);
static_assert(Loops<const std::vector<int>&, ReadsNumber>);
static_assert(not Loops<const std::vector<int>&, WritesNumber>);
static_assert(Loops<std::span<int>, WritesNumber>);
static_assert(Loops<std::vector<int>&, EvaluationError (*)(int)>);
static_assert(not Loops<std::vector<int>&, void (*)(int&)>); // no error code
static_assert(not Loops<std::list<int>&, WritesNumber>);     // not next to each other in memory

const suite<"for_each"> for_each_suite = [] {
  add_loop_tests<core::backend::Serial, Backward>();

  tag("fn:ansatz::core::for_each") / "a failure names the place of the call"_test = [] {
    const core::Context context;
    const auto line = std::source_location::current().line() + 1;
    const auto result = core::for_each(context, {.begin = 0, .end = 10}, fail_at_3_and_7);
    expect(not result) << fatal;
    expect(that % result.error().where.line() == line);
    expect(that % std::string_view{result.error().where.file_name()} == std::string_view{__FILE__});
  };

  tag("fn:ansatz::core::for_each") /
      "a failure of an element names the place of the call"_test = [] {
    const core::Context context;
    const std::vector numbers{1, 2};
    const auto fail = [](int) { return EvaluationError::other; };
    const auto line = std::source_location::current().line() + 1;
    const auto result = core::for_each(context, numbers, fail);
    expect(not result) << fatal;
    expect(that % result.error().where.line() == line);
  };

  tag("fn:ansatz::core::for_each") / "succeeds on an empty container"_test = [] {
    const core::Context context;
    std::vector<int> none;
    const auto fail = [](int) { return EvaluationError::other; };
    expect(static_cast<bool>(core::for_each(context, none, fail)));
  };

  tag("fn:ansatz::core::for_each") / "an unnoticed success names the place of the call"_test = [] {
    const auto line = std::source_location::current().line() + 4;
    expect_caught(line, [] {
      const core::Context context;
      const auto succeed = [](LocalIndex) { return EvaluationError::none; };
      const auto result = core::for_each(context, {.begin = 0, .end = 3}, succeed);
    });
  };

  tag("fn:ansatz::core::for_each") / "a reversed range is caught by an assertion"_test = [] {
    const auto [died, output] = run_in_child([] {
      const core::Context context;
      core::for_each(context, {.begin = 3, .end = 0}, fail_at_3_and_7).ignore();
    });
    expect(that % died == has_assertions);
    expect(that % output.contains("range.begin <= range.end") == has_assertions) << output;
  };

  tag("fn:ansatz::core::reduce") / "a reversed range is caught by an assertion"_test = [] {
    const auto [died, output] = run_in_child([] {
      const core::Context context;
      const auto one = [](LocalIndex) { return 1; };
      std::ignore = core::reduce(context, {.begin = 3, .end = 0}, 0, std::plus<>(), one);
    });
    expect(that % died == has_assertions);
    expect(that % output.contains("range.begin <= range.end") == has_assertions) << output;
  };
};
}  // namespace

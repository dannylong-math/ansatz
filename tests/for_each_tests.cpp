#include <boost/ut.hpp>
#include <ansatz/core/for_each.hpp>

#include "backend_checks.hpp"
#include "child_process.hpp"

#include <source_location>
#include <string_view>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::EvaluationError;
using core::LocalIndex;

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
};
}  // namespace

// CMakeLists.txt compiles this file without -fno-elide-constructors, as other projects may do.
// The chaining functions must then still give a result that nobody has inspected.
#include <boost/ut.hpp>
#include <ansatz/core/result.hpp>

#include "child_process.hpp"

#include <source_location>
#include <utility>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::EvaluationError;
using Number = core::Result<int, EvaluationError>;

const suite<"result with elided moves"> result_elision_suite = [] {
  tag("fn:ansatz::core::Result::and_then") / "gives a result to be inspected"_test = [] {
    const auto line = std::source_location::current().line();
    const auto next = [](int value) -> Number { return value; };
    expect_caught(line + 1, [&] { const Number success = Number(6).and_then(next); });
    expect_caught(line + 4, [&] {
      Number failure = core::recoverable(EvaluationError::other, "");
      const Number result = std::move(failure).and_then(next);
    });
  };

  tag("fn:ansatz::core::Result::or_else") / "gives a result to be inspected"_test = [] {
    const auto line = std::source_location::current().line();
    const auto recover = [](const auto&) -> Number { return 7; };
    expect_caught(line + 1, [&] {
      const Number recovered = Number(core::recoverable(EvaluationError::other, "")).or_else(recover);
    });
    expect_caught(line + 6, [&] {
      Number success = 6;
      const Number untouched = std::move(success).or_else(recover);
    });
  };
};
}  // namespace

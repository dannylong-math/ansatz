#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>

#include <array>
#include <cstdint>
#include <source_location>
#include <string>
#include <string_view>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
using core::EvaluationError;

enum class SolveError : std::uint8_t { breakdown };

const suite<"error"> error_suite = [] {
  tag("fn:ansatz::core::recoverable") / "keeps the code, the message and the place"_test = [] {
    const auto line = std::source_location::current().line() + 1;
    const auto failure = core::recoverable(SolveError::breakdown, "division by zero");

    expect(failure.error_code == SolveError::breakdown);
    expect(that % failure.message == "division by zero"sv);
    expect(that % failure.where.line() == line);
    expect(that % std::string_view{failure.where.file_name()} == std::string_view{__FILE__});
  };

  tag("fn:ansatz::core::fatal") / "throws the message and the place"_test = [] {
    const auto line = std::source_location::current().line() + 2;
    try {
      core::fatal("out of memory");
    } catch (const core::FatalError& error) {
      expect(that % error.message() == "out of memory"sv);
      expect(that % error.where().line() == line);
      expect(that % error.rank() == 0);
      expect(that % std::string_view{error.what()} ==
             std::string{__FILE__} + ":" + std::to_string(line) + ": out of memory");
      return;
    }
    expect(false) << "nothing was thrown";
  };

  tag("fn:ansatz::core::to_string") / "names every evaluation error"_test = [] {
    struct Case {
      EvaluationError error;
      std::string_view name;
    };
    constexpr std::array cases{
        Case{.error = EvaluationError::none, .name = "none"},
        Case{.error = EvaluationError::invalid_state, .name = "invalid_state"},
        Case{.error = EvaluationError::inner_solve_failed, .name = "inner_solve_failed"},
        Case{.error = EvaluationError::other, .name = "other"},
    };
    for (const auto& [error, name] : cases) { expect(that % to_string(error) == name); }
  };

  tag("fn:ansatz::core::EvaluationError") / "is none when value-initialized"_test = [] {
    expect(EvaluationError{} == EvaluationError::none);
  };
};
}  // namespace

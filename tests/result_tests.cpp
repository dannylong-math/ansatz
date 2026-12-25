#include <boost/ut.hpp>
#include <ansatz/core/result.hpp>

#include <cstdint>
#include <expected>
#include <memory>
#include <source_location>
#include <string>
#include <string_view>
#include <utility>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
using core::EvaluationError;
using core::Result;

enum class SolveError : std::uint8_t { evaluation_failed, max_iterations };

using Status = Result<void, EvaluationError>;
using Number = Result<int, EvaluationError>;

Status check_density(double density) {
  if (density < 0) { return core::recoverable(EvaluationError::invalid_state, "negative density"); }
  return core::ok();
}

Number half(int number) {
  if (number % 2 != 0) { return core::recoverable(EvaluationError::other, "odd number"); }
  return number / 2;
}

Number half_if_dense(int number, double density) {
  if (auto checked = check_density(density); not checked) { return checked.error(); }
  if (auto halved = half(number); not halved) { return halved; }
  return number / 2;
}

const suite<"result"> result_suite = [] {
  tag("fn:ansatz::core::ok") / "is a success"_test = [] {
    const Status result = check_density(1.0);
    expect(static_cast<bool>(result));
  };

  tag("fn:ansatz::core::Result") / "holds the failure with the place of its creation"_test = [] {
    const auto line = std::source_location::current().line() + 1;
    const Status result = core::recoverable(EvaluationError::invalid_state, "negative density");
    expect(not result) << fatal;
    expect(result.error().error_code == EvaluationError::invalid_state);
    expect(that % result.error().message == "negative density"sv);
    expect(that % result.error().where.line() == line);
  };

  tag("fn:ansatz::core::Result::value") / "gives the value of a success"_test = [] {
    Number result = half(6);
    expect(static_cast<bool>(result)) << fatal;
    expect(that % result.value() == 3);
    result.value() = 4;
    expect(that % result.value() == 4);
  };

  tag("fn:ansatz::core::Result::value") / "gives up a value that can only be moved"_test = [] {
    Result<std::unique_ptr<int>, EvaluationError> result = std::make_unique<int>(3);
    expect(static_cast<bool>(result)) << fatal;
    const std::unique_ptr<int> value = std::move(result).value();
    expect(that % *value == 3);
  };

  tag("fn:ansatz::core::Result::value") / "of a failure is a fatal error"_test = [] {
    const Number result = half(3);
    try {
      expect(that % result.value() == 0) << "not reached";
    } catch (const core::FatalError& error) {
      expect(not result) << fatal;
      expect(that % error.message() == "odd number"sv);
      expect(that % error.where().line() == result.error().where.line());
    }
  };

  tag("fn:ansatz::core::Result") / "a truth value is not mistaken for success"_test = [] {
    const Result<bool, EvaluationError> result = false;
    expect(static_cast<bool>(result)) << fatal;
    expect(not result.value());
  };

  tag("fn:ansatz::core::Result") / "can be assigned again once it was tested"_test = [] {
    Status result = check_density(1.0);
    expect(static_cast<bool>(result));
    result = check_density(-1.0);
    expect(not result);
  };

  tag("fn:ansatz::core::Result::and_then") / "continues only after a success"_test = [] {
    const Number twice = half(12).and_then(half);
    expect(static_cast<bool>(twice)) << fatal;
    expect(that % twice.value() == 3);

    const auto unreachable = [](int) -> Number {
      expect(false) << "called after a failure";
      return 0;
    };
    const Number failed = half(3).and_then(unreachable);
    expect(not failed) << fatal;
    expect(that % failed.error().message == "odd number"sv);
  };

  tag("fn:ansatz::core::Result::and_then") / "goes between results with and without a value"_test = [] {
    const Status status = half(6).and_then([](int number) { return check_density(number); });
    expect(static_cast<bool>(status));
    const Number number = check_density(1.0).and_then([] { return half(4); });
    expect(static_cast<bool>(number)) << fatal;
    expect(that % number.value() == 2);
  };

  tag("fn:ansatz::core::Result::or_else") / "recovers only from a failure"_test = [] {
    const auto recover = [](const core::Failure<EvaluationError>& failure) -> Number {
      expect(failure.error_code == EvaluationError::other);
      return 7;
    };
    const Number recovered = half(3).or_else(recover);
    expect(static_cast<bool>(recovered)) << fatal;
    expect(that % recovered.value() == 7);
    const Number untouched = half(6).or_else(recover);
    expect(static_cast<bool>(untouched)) << fatal;
    expect(that % untouched.value() == 3);
  };

  tag("fn:ansatz::core::Result::transform") / "changes the value and its type"_test = [] {
    const Result<std::string, EvaluationError> text =
        half(6).transform([](int number) { return std::to_string(number); });
    expect(static_cast<bool>(text)) << fatal;
    expect(that % text.value() == "3"sv);

    const Status failed = half(3).transform([](int) {});
    expect(not failed) << fatal;
    expect(that % failed.error().message == "odd number"sv);
  };

  tag("fn:ansatz::core::Result::transform_error") /
      "translates the code and keeps the message and the place"_test = [] {
    const Number original = half(3);
    const Result<int, SolveError> translated = original.transform_error([](EvaluationError error) {
      expect(error == EvaluationError::other);
      return SolveError::evaluation_failed;
    });
    expect(not original) << fatal;
    expect(not translated) << fatal;
    expect(translated.error().error_code == SolveError::evaluation_failed);
    expect(that % translated.error().message == "odd number"sv);
    expect(that % translated.error().where.line() == original.error().where.line());

    const Result<int, SolveError> success =
        half(6).transform_error([](EvaluationError) { return SolveError::max_iterations; });
    expect(static_cast<bool>(success)) << fatal;
    expect(that % success.value() == 3);
  };

  // In what follows, a chaining function that copied instead of moving would not compile.
  tag("fn:ansatz::core::Result::and_then") / tag("fn:ansatz::core::Result::or_else") /
      tag("fn:ansatz::core::Result::transform") / tag("fn:ansatz::core::Result::transform_error") /
      "moves a value that cannot be copied"_test = [] {
    using Pointer = std::unique_ptr<int>;
    using Owner = Result<Pointer, EvaluationError>;
    const auto result =
        Owner(std::make_unique<int>(3))
            .and_then([](Pointer value) -> Owner { return value; })
            .or_else([](core::Failure<EvaluationError>&& failure) -> Owner { return std::move(failure); })
            .transform([](Pointer value) { return value; })
            .transform_error([](EvaluationError) { return SolveError::evaluation_failed; });
    expect(static_cast<bool>(result)) << fatal;
    expect(that % *result.value() == 3);
  };

  tag("fn:ansatz::core::Result::and_then") / tag("fn:ansatz::core::Result::or_else") /
      tag("fn:ansatz::core::Result::transform") / tag("fn:ansatz::core::Result::transform_error") /
      "moves the message of a failure"_test = [] {
    Number first = core::recoverable(EvaluationError::other, std::string(100, 'x'));
    expect(not first) << fatal;
    const char* message = first.error().message.data();
    const auto last =
        std::move(first)
            .and_then(half)
            .or_else([](core::Failure<EvaluationError>&& failure) -> Number { return std::move(failure); })
            .transform([](int value) { return value; })
            .transform_error([](EvaluationError) { return SolveError::evaluation_failed; });
    expect(not last) << fatal;
    expect(last.error().message.data() == message);
  };

  tag("fn:ansatz::core::Result") / "a failure is passed upward with a plain if"_test = [] {
    const Number other_type = half_if_dense(6, -1.0);
    expect(not other_type) << fatal;
    expect(that % other_type.error().message == "negative density"sv);
    const Number same_type = half_if_dense(3, 1.0);
    expect(not same_type) << fatal;
    expect(that % same_type.error().message == "odd number"sv);
    const Number success = half_if_dense(6, 1.0);
    expect(static_cast<bool>(success)) << fatal;
    expect(that % success.value() == 3);
  };
};
}  // namespace

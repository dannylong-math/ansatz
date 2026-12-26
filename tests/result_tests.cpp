#include <boost/ut.hpp>
#include <ansatz/core/result.hpp>

#include "child_process.hpp"

#include <cstdint>
#include <expected>
#include <memory>
#include <source_location>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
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

  tag("fn:ansatz::core::Result::and_also") / "runs each step and keeps the first failure"_test = [] {
    int steps = 0;
    const auto step = [&](double density) {
      return [&steps, density] {
        ++steps;
        return check_density(density);
      };
    };
    const auto fail = [&]() -> Status {
      ++steps;
      return core::recoverable(EvaluationError::other, "second");
    };
    const Status good = check_density(1).and_also(step(2)).and_also(step(3));
    expect(static_cast<bool>(good));
    expect(that % steps == 2);

    const Status first = check_density(-1).and_also(fail).and_also(step(3));
    expect(not first) << fatal;
    expect(that % first.error().message == "negative density"sv);
    expect(that % steps == 4);

    const Status later = check_density(1).and_also(fail).and_also(step(-1));
    expect(not later) << fatal;
    expect(that % later.error().message == "second"sv);
    expect(that % steps == 6);
  };

  tag("fn:ansatz::core::Result::and_also") / "its result has to be inspected"_test = [] {
    expect_asserts("was never inspected", [] {
      const Status dropped = check_density(-1).and_also([] { return check_density(-1); });
    });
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

  tag("fn:ansatz::core::Result") / "can be tested by several threads"_test = [] {
    const Number result = 1;
    bool first = false;
    bool second = false;
    {
      const std::jthread one([&] { first = static_cast<bool>(result); });
      const std::jthread two([&] { second = static_cast<bool>(result); });
    }
    expect(first);
    expect(second);
  };

  tag("fn:ansatz::core::Result") / "is moved but not copied"_test = [] {
    expect(constant<not std::is_copy_constructible_v<Number>>);
    expect(constant<std::is_nothrow_move_constructible_v<Number>>);
  };
};

const suite<"uninspected result"> uninspected_suite = [] {
  tag("fn:ansatz::core::Result") / "ends the program when nobody inspects it"_test = [] {
    const auto line = std::source_location::current().line();
    expect_caught(line + 1, [] { const Status success = core::ok(); });
    expect_caught(line + 2, [] { const Number success = 1; });
    expect_caught(line + 3, [] { const Status f = core::recoverable(EvaluationError::other, ""); });
  };

  tag("fn:ansatz::core::Result") / "ends the program when it is overwritten uninspected"_test = [] {
    const auto line = std::source_location::current().line() + 2;
    expect_caught(line, [] {
      Status result = core::ok();
      result = check_density(1.0);
      result.ignore();
    });
  };

  tag("fn:ansatz::core::Result") / "has to be inspected again by whoever receives it"_test = [] {
    const auto line = std::source_location::current().line() + 2;
    expect_caught(line, [] {
      Status first = core::ok();
      if (not first) { return; }
      const Status second = std::move(first);
    });
  };

  tag("fn:ansatz::core::Result") / "has to be inspected again after an assignment"_test = [] {
    const auto line = std::source_location::current().line() + 5;
    expect_caught(line, [] {
      Status result = core::ok();
      result.ignore();
      // Inspected as well, which must not carry over.
      Status next = core::ok();
      next.ignore();
      result = std::move(next);
    });
  };

  tag("fn:ansatz::core::Result") / "has to be inspected in every round of a loop"_test = [] {
    const auto line = std::source_location::current().line() + 4;
    const auto loop = [](int rounds_tested) {
      Status result = core::ok();
      result.ignore();
      const auto step = [] { return Status(core::ok()); };
      for (int round = 0; round < 3; ++round) {
        result = step();
        if (round < rounds_tested and not result) { return; }
      }
    };
    expect_accepted([&] { loop(3); });
    expect_caught(line, [&] { loop(2); });
    expect_caught(line, [&] { loop(1); });
  };

  // The compiler could build these in the caller, where they would count as inspected.
  tag("fn:ansatz::core::Result") / "has to be inspected again by the caller of a function"_test = [] {
    const auto line = std::source_location::current().line();
    const auto fails = [] { return Status(core::recoverable(EvaluationError::other, "")); };
    const auto passes_up = [&]() -> Status {
      if (auto result = fails(); not result) { return result; }
      return core::ok();
    };
    const auto returns_local = []() -> Status {
      Status result = core::ok();
      if (not result) { std::perror("not reached"); }
      return result;
    };
    expect_caught(line + 1, [&] { const Status result = passes_up(); });
    expect_caught(line + 7, [&] { const Status result = returns_local(); });
  };

  tag("fn:ansatz::core::Result") / "chaining and translating do not count as the end"_test = [] {
    const auto line = std::source_location::current().line() + 2;
    expect_caught(line, [] {
      Number number = 1;
      const auto next = std::move(number).transform([](int value) { return value; });
    });
    expect_caught(line + 4, [] {
      Number number = 1;
      const auto next = number.transform_error([](EvaluationError) { return SolveError{}; });
    });
  };

  tag("fn:ansatz::core::Result::value") / "does not count as inspecting"_test = [] {
    const auto line = std::source_location::current().line() + 2;
    expect_caught(line, [] {
      const Number number = 1;
      static_cast<void>(number.value());
    });
  };

  tag("fn:ansatz::core::Result") / "is accepted after an inspection"_test = [] {
    expect_accepted([] {
      const Status tested = core::ok();
      if (not tested) { return; }
    });
    expect_accepted([] {
      const Status read = core::recoverable(EvaluationError::other, "");
      static_cast<void>(read.error());
    });
    expect_accepted([] {
      Status handed_on = core::ok();
      const Status received = std::move(handed_on);
      received.ignore();
    });
    expect_accepted([] {
      const Number chained = 6;
      chained.and_then(half).ignore();
      chained.or_else([](const auto&) { return half(2); }).ignore();
    });
  };

  tag("fn:ansatz::core::Result::value") / "of a failure needs no other inspection"_test = [] {
    expect_accepted([] {
      const Number number = core::recoverable(EvaluationError::other, "");
      try {
        static_cast<void>(number.value());
      } catch (const core::FatalError&) {
        return;
      }
    });
  };

  tag("fn:ansatz::core::Result::ignore") / "discards a result"_test = [] {
    expect_accepted([] { check_density(-1.0).ignore(); });
  };

  tag("fn:ansatz::core::Result") / "does not hide an exception that passes by"_test = [] {
    expect_accepted([] {
      try {
        const Status result = core::ok();
        core::fatal("out of memory");
      } catch (const core::FatalError&) {
        return;
      }
    });
  };

  tag("fn:ansatz::core::Result") / "takes no extra space without assertions"_test = [] {
    using Wrapped = std::expected<int, core::Failure<EvaluationError>>;
    expect(that % (sizeof(Number) == sizeof(Wrapped)) == not has_assertions);
  };

  tag("fn:ansatz::core::Result::error") / "of a success ends the program"_test = [] {
    if constexpr (has_assertions) {
      const auto [died, output] = run_in_child([] {
        const Status result = core::ok();
        static_cast<void>(result.error());
      });
      expect(died);
      expect(output.contains("Assertion")) << output;
    } else {
      expect(true) << "undefined without assertions";
    }
  };
};
}  // namespace

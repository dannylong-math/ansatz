#include <boost/ut.hpp>
#include <ansatz/core/result.hpp>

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

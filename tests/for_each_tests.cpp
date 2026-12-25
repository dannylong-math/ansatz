#include <boost/ut.hpp>
#include <ansatz/core/for_each.hpp>

#include "child_process.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <source_location>
#include <string_view>
#include <vector>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
using core::EvaluationError;
using core::LocalIndex;

// Runs every loop from the last index to the first, and combines results in that order. It
// has the five primitives of a backend and nothing else.
struct Backward {
  template <class T>
  [[nodiscard]] std::unique_ptr<T[]> allocate(std::size_t count) const {
    return std::make_unique<T[]>(count);
  }
  template <class T>
  void copy(const T* from, std::size_t count, T* to) const {
    std::copy_n(from, count, to);
  }
  template <class Body>
  void for_each(core::IndexRange range, const Body& body) const {
    for (LocalIndex i = range.end; i > range.begin; --i) { body(i - 1); }
  }
  template <class T, class Combine, class Transform>
  [[nodiscard]] T reduce(core::IndexRange range, T identity, const Combine& combine,
                         const Transform& transform) const {
    T result = identity;
    for_each(range, [&](LocalIndex i) { result = combine(result, transform(i)); });
    return result;
  }
  void wait() const {}
};

// Runs a test with the default backend and with one that runs in another order.
template <class Test>
void on_each_backend(Test test) {
  test(core::Context());
  test(core::Context(Backward()));
}

EvaluationError fail_at_3_and_7(LocalIndex i) {
  if (i == 3) { return EvaluationError::inner_solve_failed; }
  if (i == 7) { return EvaluationError::invalid_state; }
  return EvaluationError::none;
}

const suite<"for_each"> for_each_suite = [] {
  tag("fn:ansatz::core::for_each") / "runs the body once for each index"_test = [] {
    on_each_backend([](const auto& context) {
      std::vector<int> visits(5);
      int* const counts = visits.data();
      const auto result = core::for_each(context, {.begin = 1, .end = 4}, [=](LocalIndex i) {
        ++counts[i];
        return EvaluationError::none;
      });
      expect(static_cast<bool>(result));
      expect(that % visits == std::vector{0, 1, 1, 1, 0});
    });
  };

  tag("fn:ansatz::core::for_each") / "succeeds on an empty range"_test = [] {
    on_each_backend([](const auto& context) {
      const auto fail = [](LocalIndex) { return EvaluationError::other; };
      const auto result = core::for_each(context, {.begin = 2, .end = 2}, fail);
      expect(static_cast<bool>(result));
    });
  };

  tag("fn:ansatz::core::for_each") / "reports the smallest failing index and its code"_test = [] {
    on_each_backend([](const auto& context) {
      const auto both = core::for_each(context, {.begin = 0, .end = 10}, fail_at_3_and_7);
      expect(not both) << fatal;
      expect(both.error().error_code == EvaluationError::inner_solve_failed);
      expect(that % both.error().message == "inner_solve_failed at index 3"sv);

      const auto last = core::for_each(context, {.begin = 4, .end = 8}, fail_at_3_and_7);
      expect(not last) << fatal;
      expect(last.error().error_code == EvaluationError::invalid_state);
      expect(that % last.error().message == "invalid_state at index 7"sv);
    });
  };

  tag("fn:ansatz::core::for_each") / "goes on after a failure"_test = [] {
    on_each_backend([](const auto& context) {
      std::vector<int> visits(10);
      int* const counts = visits.data();
      core::for_each(context, {.begin = 0, .end = 10}, [=](LocalIndex i) {
        ++counts[i];
        return fail_at_3_and_7(i);
      }).ignore();
      expect(that % visits == std::vector<int>(10, 1));
    });
  };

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

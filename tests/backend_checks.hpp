// The tests that every backend has to pass. A test file names the backends:
//
//   const suite<"serial loops"> suite_name = [] {
//     add_backend_tests<core::backend::Serial>("ansatz::core::backend::Serial");
//     add_loop_tests<core::backend::Serial>();
//   };
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/for_each.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/reduce.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

// Runs every loop from the last index to the first, and combines results in that order. It
// has the five primitives of a backend and nothing else.
struct Backward {
  template <class T>
  [[nodiscard]] auto allocate(std::size_t count) const {
    return ansatz::core::backend::Serial().allocate<T>(count);
  }
  template <class T>
  void copy(const T* from, std::size_t count, T* to) const {
    std::copy_n(from, count, to);
  }
  template <class Body>
  void for_each(ansatz::core::IndexRange range, const Body& body) const {
    for (ansatz::core::LocalIndex i = range.end; i > range.begin; --i) { body(i - 1); }
  }
  template <class T, class Combine, class Transform>
  [[nodiscard]] T reduce(ansatz::core::IndexRange range, T identity, const Combine& combine,
                         const Transform& transform) const {
    T result = identity;
    for_each(range, [&](ansatz::core::LocalIndex i) { result = combine(result, transform(i)); });
    return result;
  }
  void wait() const {}
};

inline ansatz::core::EvaluationError fail_at_3_and_7(ansatz::core::LocalIndex i) {
  using ansatz::core::EvaluationError;
  if (i == 3) { return EvaluationError::inner_solve_failed; }
  if (i == 7) { return EvaluationError::invalid_state; }
  return EvaluationError::none;
}

// Tests of the primitives, as the concept Backend describes them. A backend may return from a
// loop early, so they wait before they look at what it wrote. The name is for the tags, such as
// "fn:ansatz::core::backend::Serial::copy".
template <ansatz::core::Backend Tested>
void add_backend_tests(const std::string& name) {
  using namespace boost::ut;
  namespace core = ansatz::core;
  using core::LocalIndex;
  const std::string allocate = "fn:" + name + "::allocate";
  const std::string copy = "fn:" + name + "::copy";
  const std::string for_each = "fn:" + name + "::for_each";
  const std::string reduce = "fn:" + name + "::reduce";
  const std::string wait = "fn:" + name + "::wait";

  tag(allocate) / "gives memory that can be written"_test = []<class B>() {
    const B backend;
    const auto numbers = backend.template allocate<double>(3);
    double* const number = numbers.get();
    expect(that % (reinterpret_cast<std::uintptr_t>(number) % 64) == 0U);
    backend.for_each({.begin = 0, .end = 3}, [=](LocalIndex i) { number[i] = 0.5 * i; });
    backend.wait();
    expect(that % number[0] == 0.0);
    expect(that % number[1] == 0.5);
    expect(that % number[2] == 1.0);
  } | std::tuple<Tested>{};

  tag(copy) / "copies the given count of numbers"_test = []<class B>() {
    const B backend;
    const std::array from{1.0, 2.0, 3.0};
    std::array to{0.0, 0.0, 0.0};
    backend.copy(from.data(), 2, to.data());
    backend.copy(from.data(), 0, to.data() + 2);
    backend.wait();
    expect(that % to[0] == 1.0);
    expect(that % to[1] == 2.0);
    expect(that % to[2] == 0.0);
  } | std::tuple<Tested>{};

  tag(for_each) / "visits each index once"_test = []<class B>() {
    const B backend;
    std::vector<int> visits(6);
    int* const counts = visits.data();
    const auto count = [=](LocalIndex i) { ++counts[i]; };
    backend.for_each({.begin = 2, .end = 5}, count);
    backend.for_each({.begin = 1, .end = 1}, count);
    backend.wait();
    expect(that % visits == std::vector{0, 0, 1, 1, 1, 0});
  } | std::tuple<Tested>{};

  tag(for_each) / "reaches the largest index"_test = []<class B>() {
    const B backend;
    constexpr LocalIndex max = std::numeric_limits<LocalIndex>::max();
    std::array<int, 3> visits{};
    int* const counts = visits.data();
    backend.for_each({.begin = max - 3, .end = max},
                     [=](LocalIndex i) { ++counts[i - (max - 3)]; });
    backend.wait();
    for (const int count : visits) { expect(that % count == 1); }
  } | std::tuple<Tested>{};

  tag(for_each) / tag(copy) / tag(reduce) /
      "keeps the order of loops and copies"_test = []<class B>() {
    const B backend;
    constexpr LocalIndex size = 1000;
    std::vector<LocalIndex> first(size);
    std::vector<LocalIndex> second(size);
    LocalIndex* const a = first.data();
    LocalIndex* const b = second.data();
    backend.for_each({.begin = 0, .end = size}, [=](LocalIndex i) { a[i] = i; });
    backend.copy(a, size, b);
    backend.for_each({.begin = 0, .end = size}, [=](LocalIndex i) { b[i] += 1; });
    // Not preceded by wait(), as reduce waits for everything before it.
    const auto sum = backend.reduce({.begin = 0, .end = size}, std::int64_t{0}, std::plus<>(),
                                    [=](LocalIndex i) { return std::int64_t{b[i]}; });
    expect(that % sum == 500'500);
  } | std::tuple<Tested>{};

  tag(for_each) / tag(wait) / "keeps the functions it is given"_test = []<class B>() {
    const B backend;
    std::vector<int> to(100);
    int* const target = to.data();
    {
      // Has to be copied with its copy constructor. It is gone before wait() is called.
      const std::vector<int> from(100, 7);
      const auto body = [from, target](LocalIndex i) {
        target[i] = from[static_cast<std::size_t>(i)];
      };
      backend.for_each({.begin = 0, .end = 100}, body);
    }
    backend.wait();
    expect(that % to == std::vector<int>(100, 7));
  } | std::tuple<Tested>{};

  tag(reduce) / "combines the values of all indices"_test = []<class B>() {
    const B backend;
    const auto larger = [](int a, int b) { return a > b ? a : b; };
    const auto value = [](LocalIndex i) {
      return std::array{4, 9, 7}.at(static_cast<std::size_t>(i));
    };
    expect(that % backend.reduce({.begin = 0, .end = 3}, 0, larger, value) == 9);
    expect(that % backend.reduce({.begin = 2, .end = 3}, 0, larger, value) == 7);
    expect(that % backend.reduce({.begin = 1, .end = 1}, -1, larger, value) == -1);
  } | std::tuple<Tested>{};
}

// Tests of core::for_each.
template <class... Backends>
void add_loop_tests() {
  using namespace boost::ut;
  using namespace std::string_view_literals;
  namespace core = ansatz::core;
  using core::EvaluationError;
  using core::LocalIndex;

  tag("fn:ansatz::core::for_each") / "runs the body once for each index"_test = []<class B>() {
    const core::Context context{B()};
    std::vector<int> visits(5);
    int* const counts = visits.data();
    const auto result = core::for_each(context, {.begin = 1, .end = 4}, [=](LocalIndex i) {
      ++counts[i];
      return EvaluationError::none;
    });
    expect(static_cast<bool>(result));
    expect(that % visits == std::vector{0, 1, 1, 1, 0});
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::for_each") / "succeeds on an empty range"_test = []<class B>() {
    const core::Context context{B()};
    const auto fail = [](LocalIndex) { return EvaluationError::other; };
    const auto result = core::for_each(context, {.begin = 2, .end = 2}, fail);
    expect(static_cast<bool>(result));
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::for_each") /
      "reports the smallest failing index and its code"_test = []<class B>() {
    const core::Context context{B()};
    const auto both = core::for_each(context, {.begin = 0, .end = 10}, fail_at_3_and_7);
    expect(not both) << fatal;
    expect(both.error().error_code == EvaluationError::inner_solve_failed);
    expect(that % both.error().message == "inner_solve_failed at index 3"sv);

    const auto last = core::for_each(context, {.begin = 4, .end = 8}, fail_at_3_and_7);
    expect(not last) << fatal;
    expect(last.error().error_code == EvaluationError::invalid_state);
    expect(that % last.error().message == "invalid_state at index 7"sv);
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::for_each") / "goes on after a failure"_test = []<class B>() {
    const core::Context context{B()};
    std::vector<int> visits(10);
    int* const counts = visits.data();
    core::for_each(context, {.begin = 0, .end = 10}, [=](LocalIndex i) {
      ++counts[i];
      return fail_at_3_and_7(i);
    }).ignore();
    expect(that % visits == std::vector<int>(10, 1));
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::for_each") /
      "runs the body once for each element of a container"_test = []<class B>() {
    const core::Context context{B()};
    std::vector<int> numbers{1, 2, 3};
    const auto result = core::for_each(context, numbers, [](int& number) {
      number *= 10;
      return EvaluationError::none;
    });
    expect(static_cast<bool>(result));
    expect(that % numbers == std::vector{10, 20, 30});
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::for_each") /
      "reports the index of the first failing element"_test = []<class B>() {
    const core::Context context{B()};
    const std::array numbers{4, -1, 6, -2};
    const auto result = core::for_each(context, numbers, [](const int& number) {
      return number < 0 ? EvaluationError::invalid_state : EvaluationError::none;
    });
    expect(not result) << fatal;
    expect(result.error().error_code == EvaluationError::invalid_state);
    expect(that % result.error().message == "invalid_state at index 1"sv);
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::reduce") / "combines the values of all indices"_test = []<class B>() {
    const core::Context context{B()};
    const auto square = [](LocalIndex i) { return i * i; };
    const auto larger = [](LocalIndex a, LocalIndex b) { return a > b ? a : b; };
    const LocalIndex zero = 0;
    expect(that % core::reduce(context, {.begin = 1, .end = 4}, zero, std::plus<>(), square) == 14);
    expect(that % core::reduce(context, {.begin = -3, .end = 2}, zero, larger, square) == 9);
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::reduce") / "gives the identity on an empty range"_test = []<class B>() {
    const core::Context context{B()};
    const auto value = [](LocalIndex) { return 5.0; };
    const double got = core::reduce(context, {.begin = 2, .end = 2}, -1.0, std::plus<>(), value);
    expect(that % got == -1.0);
  } | std::tuple<Backends...>{};
}

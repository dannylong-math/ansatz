/// @file
/// Loops that run on the backend of a context and report where they failed.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/result.hpp>

#include <cassert>
#include <concepts>
#include <ranges>
#include <source_location>
#include <string>
#include <type_traits>
#include <utility>

namespace ansatz::core {

namespace detail {

// The outcome of a loop: its smallest failing index, or the end of the range and no error.
struct FirstFailure {
  LocalIndex index;
  EvaluationError error;
};

// TODO: a simple loop whose body can fail does not vectorize, as the reduction works on a
// struct. Packing the index and the code into one std::int64_t did vectorize in a trial, but was
// slower on baseline x86-64 if the body always writes. The loop benchmarks are to decide.
template <Backend B, class Body>
[[nodiscard]] FirstFailure find_first_failure(const B& backend, IndexRange range,
                                              const Body& body) {
  assert(range.begin <= range.end);
  const FirstFailure no_failure{.index = range.end, .error = EvaluationError::none};
  return backend.reduce(
      range, no_failure,
      [] ANSATZ_FUNCTION(FirstFailure a, FirstFailure b) { return b.index < a.index ? b : a; },
      [no_failure, body] ANSATZ_FUNCTION(LocalIndex i) {
        const EvaluationError error = body(i);
        return error == EvaluationError::none ? no_failure
                                              : FirstFailure{.index = i, .error = error};
      });
}

} // namespace detail

/// Runs a function for each index of a range, on the backend of the context.
///
/// ```cpp
/// return core::for_each(context, {0, cells}, [=](core::LocalIndex i) {
///   if (density[i] <= 0) return core::EvaluationError::invalid_state;
///   velocity[i] = momentum[i] / density[i];
///   return core::EvaluationError::none;
/// });
/// ```
///
/// The function runs for every index, also after it failed for one. If it failed for several, the
/// smallest index is reported, so the result does not depend on the order in which they ran.
///
/// Only this rank is looked at; the other ranks do not know about a failure.
///
/// @param context Where to run.
/// @param range The indices.
/// @param body Called once with each index, in any order. Returns `EvaluationError::none` or
///   what went wrong. It is copied and called as `const`, so capture pointers to what it writes.
/// @param where Where the result was created. Leave it out to use the place of the call.
/// @return A success, or a failure with the code of the smallest failing index and a message that
///   names both.
/// @pre `body` does not throw.
template <Backend B, Communication C, std::copy_constructible Body>
  requires std::is_invocable_v<const Body&, LocalIndex> &&
           std::same_as<std::invoke_result_t<const Body&, LocalIndex>, EvaluationError>
Result<void, EvaluationError>
for_each(const Context<B, C>& context, IndexRange range, Body body,
         std::source_location where = std::source_location::current()) {
  const auto [index, error] = detail::find_first_failure(context.backend(), range, body);
  if (error == EvaluationError::none) return ok(where);
  return recoverable(error, std::string(to_string(error)) + " at index " + std::to_string(index),
                     where);
}

/// Runs a function for each element of a container, on the backend of the context.
///
/// ```cpp
/// std::vector<double> temperatures = read_temperatures();
/// return core::for_each(context, temperatures, [](double& T) {
///   if (T < 0) return core::EvaluationError::invalid_state;
///   T -= 273.15;
///   return core::EvaluationError::none;
/// });
/// ```
///
/// This is the loop over an `IndexRange` for functions that only need the element and not its
/// index. A failure is reported in the same way, with the position of the element as the index.
///
/// The container itself is not copied. On a backend with memory of its own, its elements have to
/// be in that memory.
///
/// @param context Where to run.
/// @param elements A container whose elements are next to each other in memory, such as a
///   `std::vector`, a `std::array` or a `std::span`.
/// @param body Called once with a reference to each element, in any order. Returns
///   `EvaluationError::none` or what went wrong. It is copied and called as `const`.
/// @param where Where the result was created. Leave it out to use the place of the call.
/// @return A success, or a failure with the code of the first failing element and a message that
///   names the code and the index of the element.
/// @pre The number of elements fits into a `LocalIndex`.
/// @pre `body` does not throw.
template <Backend B, Communication C, std::ranges::contiguous_range Elements,
          std::copy_constructible Body>
  requires std::ranges::sized_range<Elements> &&
           std::is_invocable_v<const Body&, std::ranges::range_reference_t<Elements>> &&
           std::same_as<
               std::invoke_result_t<const Body&, std::ranges::range_reference_t<Elements>>,
               EvaluationError>
Result<void, EvaluationError>
for_each(const Context<B, C>& context, Elements&& elements, Body body,
         std::source_location where = std::source_location::current()) {
  const auto size = std::ranges::size(elements);
  assert(std::in_range<LocalIndex>(size));
  auto* const first = std::ranges::data(elements);
  return for_each(
      context, IndexRange{.begin = 0, .end = static_cast<LocalIndex>(size)},
      [first, body] ANSATZ_FUNCTION(LocalIndex i) { return body(first[i]); }, where);
}

} // namespace ansatz::core

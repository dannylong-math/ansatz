/// @file
/// The return type of functions that can fail in a way the caller may recover from.
///
/// ```cpp
/// using core::EvaluationError;
///
/// core::Result<void, EvaluationError> residual(const State& u, State& out) {
///   if (u.density < 0)
///     return core::recoverable(EvaluationError::invalid_state, "negative density");
///   if (auto result = update_temperature(u); !result) return result;
///   return compute_fluxes(u, out).and_then([&] { return add_sources(u, out); });
/// }
/// ```
///
/// Such an early return is wrong between functions that exchange messages with other ranks, such as
/// passes over cells: only the rank with the failure would leave, and the others would wait for it
/// forever. Use `and_also` there, which runs each step.
#pragma once

#include <ansatz/core/error.hpp>

#include <atomic>
#include <cassert>
#include <concepts>
#include <cstdio>
#include <exception>
#include <expected>
#include <functional>
#include <source_location>
#include <type_traits>
#include <utility>

namespace ansatz::core {

template <class T, ErrorCode EC>
class Result;

namespace detail {

#ifndef NDEBUG
// Ends the program when it is destroyed or overwritten before anyone called inspect().
class InspectionCheck {
public:
  explicit InspectionCheck(std::source_location created) noexcept : created_(created) {}

  InspectionCheck(InspectionCheck&& other) noexcept : created_(other.created_) {
    other.inspect();
  }
  InspectionCheck& operator=(InspectionCheck&& other) noexcept {
    require_inspected();
    created_ = other.created_;
    inspected_.store(false, std::memory_order_relaxed);
    other.inspect();
    return *this;
  }
  InspectionCheck(const InspectionCheck&) = delete;
  InspectionCheck& operator=(const InspectionCheck&) = delete;

  ~InspectionCheck() { require_inspected(); }

  void inspect() const noexcept { inspected_.store(true, std::memory_order_relaxed); }

  // A new check for whoever receives the result, in place of this one.
  [[nodiscard]] InspectionCheck hand_on() const noexcept {
    inspect();
    return InspectionCheck(created_);
  }

private:
  void require_inspected() const noexcept {
    // An exception on its way skips the code that would have inspected the result.
    if (inspected_.load(std::memory_order_relaxed) || std::uncaught_exceptions() > 0) return;
    std::fprintf(stderr,
                 "%s:%u: the ansatz::core::Result created here was never inspected. Test it, "
                 "return it, or call ignore().\n",
                 created_.file_name(), static_cast<unsigned>(created_.line()));
    std::terminate();
  }

  std::source_location created_;
  // Atomic, as several threads may test the same result.
  mutable std::atomic<bool> inspected_ = false;
};
#else
class InspectionCheck {
public:
  explicit InspectionCheck(std::source_location /*created*/) noexcept {}
  // These stop copies, as in the class above.
  InspectionCheck(InspectionCheck&&) noexcept = default;
  InspectionCheck& operator=(InspectionCheck&&) noexcept = default;
  void inspect() const noexcept {}
  [[nodiscard]] InspectionCheck hand_on() const noexcept { return InspectionCheck({}); }
};
#endif

// What ok() returns.
struct Ok {
  std::source_location where;
};

template <class T>
inline constexpr bool is_outcome = std::is_same_v<T, Ok>;
template <ErrorCode EC>
inline constexpr bool is_outcome<Failure<EC>> = true;
template <class T, ErrorCode EC>
inline constexpr bool is_outcome<Result<T, EC>> = true;

template <class T> inline constexpr bool is_status = false;
template <ErrorCode EC> inline constexpr bool is_status<Result<void, EC>> = true;

// A Result without a value, with any error code.
template <class T>
concept Status = is_status<T>;

} // namespace detail

/// Either the value a function computed, or the `Failure` that kept it from doing so.
///
/// A failure cannot be ignored by accident:
///
/// - Dropping a returned result does not compile. To do it on purpose, call `ignore()`.
/// - In builds with assertions, a result that is destroyed or overwritten before anyone
///   inspected it ends the program, and names where it was created. Successes count as well, so
///   a missing check is found before anything fails. Testing a result, reading its error and
///   handing it on by a move or a chaining function count as inspecting; `value()` does not.
///   Whoever receives the result has to inspect it in turn.
///
/// Test each result where it is obtained. In `if (!a || !b)`, a failure of `a` leaves `b`
/// untested, which ends the program.
///
/// Compile with `-fno-elide-constructors` in builds with assertions. Without it, the compiler may
/// build a local result directly in the caller. After `if (auto r = f(); !r) return r;` the
/// caller then receives a result that already counts as inspected, and a missing check there goes
/// unnoticed. The builds of this library use the option, but do not pass it on to other projects.
///
/// It is a thin wrapper around `std::expected`, and can be moved but not copied.
///
/// All files of a program must agree on whether `NDEBUG` is defined, as it changes the size of
/// this class.
///
/// @tparam T Type of the value, or `void` for a function that only succeeds or fails.
/// @tparam EC Type of the error code.
template <class T, ErrorCode EC>
class [[nodiscard]] Result {
public:
  using value_type = T;           ///< Type of the value.
  using error_type = Failure<EC>; ///< Type of the failure.

  static_assert(!detail::is_outcome<std::remove_cv_t<T>>,
                "The value of a Result cannot be a Result, a Failure or ok(), as its failure would "
                "look like a success. To call a function that can fail, use and_then.");

  /// A success with a value. Implicit, so that a function can return the value itself.
  ///
  /// @tparam U Type that converts to `T`.
  /// @param value The value.
  /// @param created Where the result was created. Leave it out to use the place of the call.
  template <class U = T>
    requires(!std::is_void_v<T> && std::convertible_to<U, T>)
  Result(U&& value, std::source_location created = std::source_location::current())
      : expected_(std::in_place, std::forward<U>(value)), check_(created) {}

  /// A success without a value, from `ok()`.
  ///
  /// @param success What `ok()` returned.
  template <std::same_as<detail::Ok> Success>
    requires std::is_void_v<T>
  Result(Success success) noexcept : check_(success.where) {}

  /// A failure, from `recoverable()` or from the `error()` of another result.
  ///
  /// @param failure The failure.
  Result(error_type failure) noexcept
      : expected_(std::unexpect, std::move(failure)), check_(expected_.error().where) {}

  /// Whether the function succeeded. Counts as inspecting the result.
  ///
  /// @return `true` for a success, whatever its value is.
  [[nodiscard]] explicit operator bool() const noexcept {
    check_.inspect();
    return expected_.has_value();
  }

  /// The value. Test the result first, as this does not count as inspecting it.
  ///
  /// @param self This result.
  /// @return A reference to the value, which can be moved from if the result can.
  /// @throws FatalError if this is a failure, with its message and place.
  template <class Self>
    requires(!std::is_void_v<T>)
  [[nodiscard]] auto&& value(this Self&& self) {
    if (!self.expected_) {
      self.check_.inspect();
      fatal(self.expected_.error().message, self.expected_.error().where);
    }
    return *std::forward<Self>(self).expected_;
  }

  /// The failure. Counts as inspecting the result.
  ///
  /// @param self This result.
  /// @return A reference to the failure, which can be moved from if the result can.
  /// @pre This is a failure.
  template <class Self>
  [[nodiscard]] auto&& error(this Self&& self) noexcept {
    assert(!self.expected_.has_value());
    self.check_.inspect();
    return std::forward<Self>(self).expected_.error();
  }

  /// Discards the result on purpose, whether it is a success or a failure.
  void ignore() const noexcept { check_.inspect(); }

  /// Continues after a success with another function that can fail.
  ///
  /// @param self This result.
  /// @param next Called with the value, if there is one. Returns a result with the same type of
  ///   error code; use `transform_error` first if it differs.
  /// @return The result of `next`, or this failure.
  template <class Self, class F>
  auto and_then(this Self&& self, F&& next) {
    const auto call = [&]() {
      if constexpr (std::is_void_v<T>) {
        return std::invoke(std::forward<F>(next));
      } else {
        return std::invoke(std::forward<F>(next), *std::forward<Self>(self).expected_);
      }
    };
    using Next = decltype(call());
    static_assert(std::same_as<typename Next::error_type, error_type>,
                  "and_then keeps the type of the error code; translate it with transform_error");
    if (!self) return Next(std::forward<Self>(self).error());
    return call();
  }

  /// Runs another function that can fail, also after a failure.
  ///
  /// This is for functions that all ranks run together, such as passes over cells. Only the rank
  /// on which one failed knows about it, so it has to take part in the following ones too. Then
  /// let the ranks agree, see `agree_on_failure`.
  ///
  /// ```cpp
  /// return add_fluxes(u, out).and_also([&] { return add_sources(u, out); });
  /// ```
  ///
  /// After a failure, `next` may find incomplete numbers.
  ///
  /// @param self This result.
  /// @param next Always called, without arguments. Returns a result of the same type.
  /// @return This failure, or else the result of `next`.
  template <class Self, class F>
    requires std::is_void_v<T>
  Result and_also(this Self&& self, F&& next) {
    static_assert(std::same_as<std::invoke_result_t<F>, Result>,
                  "The function given to and_also has to return a Result of the same type");
    Result second = std::invoke(std::forward<F>(next));
    if (self) return second;
    second.ignore();
    return Result(std::forward<Self>(self).error());
  }

  /// Tries to recover from a failure.
  ///
  /// @param self This result.
  /// @param recover Called with the failure. Returns a result of the same type as this one, or a
  ///   failure.
  /// @return This success, or the result of `recover`.
  template <class Self, class F>
  Result or_else(this Self&& self, F&& recover) {
    using Recovered =
        std::remove_cvref_t<std::invoke_result_t<F, decltype(std::forward<Self>(self).error())>>;
    static_assert(std::same_as<Recovered, Result> || std::same_as<Recovered, error_type>,
                  "The function given to or_else has to return a Result of the same type, or a "
                  "Failure. Declare its return type.");
    if (!self) return std::invoke(std::forward<F>(recover), std::forward<Self>(self).error());
    auto check = self.check_.hand_on();
    return Result(std::forward<Self>(self).expected_, std::move(check));
  }

  /// Computes something from the value of a success with a function that cannot fail.
  ///
  /// @param self This result.
  /// @param function Called with the value, if there is one. If it can fail, use `and_then`.
  /// @return A success with what `function` returned, or this failure.
  template <class Self, class F>
  auto transform(this Self&& self, F&& function) {
    auto check = self.check_.hand_on();
    auto next = std::forward<Self>(self).expected_.transform(std::forward<F>(function));
    using Value = std::remove_cv_t<typename decltype(next)::value_type>;
    static_assert(!std::same_as<Value, EC> && !std::same_as<Value, EvaluationError>,
                  "The function given to transform returns an error code, which would look like a "
                  "success. If it can fail, return a Result from it and use and_then.");
    return Result<typename decltype(next)::value_type, EC>(std::move(next), std::move(check));
  }

  /// Translates the error code of a failure, for example into the one of the calling library.
  /// The message and the place stay the same.
  ///
  /// @param self This result.
  /// @param translate Called with the error code. Returns the new one, which can have another
  ///   type.
  /// @return This success, or the failure with the new error code.
  template <class Self, class F>
  auto transform_error(this Self&& self, F&& translate) {
    using NextCode = std::remove_cvref_t<std::invoke_result_t<F, EC>>;
    auto check = self.check_.hand_on();
    auto next = std::forward<Self>(self).expected_.transform_error([&](auto&& failure) {
      const EC error_code = failure.error_code;
      const std::source_location where = failure.where;
      return Failure<NextCode>{
          .message = std::forward<decltype(failure)>(failure).message,
          .where = where,
          .error_code = std::invoke(std::forward<F>(translate), error_code)};
    });
    return Result<T, NextCode>(std::move(next), std::move(check));
  }

private:
  template <class, ErrorCode>
  friend class Result;

  /// Takes over what another result held, and the duty to inspect it.
  ///
  /// @param expected The value or the failure.
  /// @param check The check handed on by the other result.
  Result(std::expected<T, error_type> expected, detail::InspectionCheck check) noexcept
      : expected_(std::move(expected)), check_(std::move(check)) {}

  std::expected<T, error_type> expected_;               ///< The value or the failure.
  [[no_unique_address]] detail::InspectionCheck check_; ///< Whether someone inspected it.
};

/// Reports the success of a function that has no value to return.
///
/// @param where Where the result was created. Leave it out to use the place of the call.
/// @return A success that converts to `Result<void, EC>` for every error code `EC`.
[[nodiscard]] inline detail::Ok
ok(std::source_location where = std::source_location::current()) noexcept {
  return {.where = where};
}

} // namespace ansatz::core

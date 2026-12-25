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
#pragma once

#include <ansatz/core/error.hpp>

#include <cassert>
#include <concepts>
#include <expected>
#include <functional>
#include <source_location>
#include <type_traits>
#include <utility>

namespace ansatz::core {

template <class T, ErrorCode EC>
class Result;

namespace detail {

// What ok() returns.
struct Ok {};

template <class T>
inline constexpr bool is_outcome = std::is_same_v<T, Ok>;
template <ErrorCode EC>
inline constexpr bool is_outcome<Failure<EC>> = true;
template <class T, ErrorCode EC>
inline constexpr bool is_outcome<Result<T, EC>> = true;

} // namespace detail

/// Either the value a function computed, or the `Failure` that kept it from doing so.
///
/// Dropping a returned result does not compile. To do it on purpose, call `ignore()`.
///
/// It is a thin wrapper around `std::expected`.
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
  template <class U = T>
    requires(!std::is_void_v<T> && std::convertible_to<U, T>)
  Result(U&& value) : expected_(std::in_place, std::forward<U>(value)) {}

  /// A success without a value, from `ok()`.
  template <std::same_as<detail::Ok> Success>
    requires std::is_void_v<T>
  Result(Success /*success*/) noexcept {}

  /// A failure, from `recoverable()` or from the `error()` of another result.
  ///
  /// @param failure The failure.
  Result(error_type failure) noexcept : expected_(std::unexpect, std::move(failure)) {}

  /// Whether the function succeeded.
  ///
  /// @return `true` for a success, whatever its value is.
  [[nodiscard]] explicit operator bool() const noexcept { return expected_.has_value(); }

  /// The value. Test the result first.
  ///
  /// @param self This result.
  /// @return A reference to the value, which can be moved from if the result can.
  /// @throws FatalError if this is a failure, with its message and place.
  template <class Self>
    requires(!std::is_void_v<T>)
  [[nodiscard]] auto&& value(this Self&& self) {
    if (!self.expected_) fatal(self.expected_.error().message, self.expected_.error().where);
    return *std::forward<Self>(self).expected_;
  }

  /// The failure.
  ///
  /// @param self This result.
  /// @return A reference to the failure, which can be moved from if the result can.
  /// @pre This is a failure.
  template <class Self>
  [[nodiscard]] auto&& error(this Self&& self) noexcept {
    assert(!self.expected_.has_value());
    return std::forward<Self>(self).expected_.error();
  }

  /// Discards the result on purpose, whether it is a success or a failure.
  void ignore() const noexcept {}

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
    return Result(std::forward<Self>(self).expected_);
  }

  /// Computes something from the value of a success with a function that cannot fail.
  ///
  /// @param self This result.
  /// @param function Called with the value, if there is one. If it can fail, use `and_then`.
  /// @return A success with what `function` returned, or this failure.
  template <class Self, class F>
  auto transform(this Self&& self, F&& function) {
    auto next = std::forward<Self>(self).expected_.transform(std::forward<F>(function));
    using Value = std::remove_cv_t<typename decltype(next)::value_type>;
    static_assert(!std::same_as<Value, EC> && !std::same_as<Value, EvaluationError>,
                  "The function given to transform returns an error code, which would look like a "
                  "success. If it can fail, return a Result from it and use and_then.");
    return Result<typename decltype(next)::value_type, EC>(std::move(next));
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
    auto next = std::forward<Self>(self).expected_.transform_error([&](auto&& failure) {
      const EC error_code = failure.error_code;
      const std::source_location where = failure.where;
      return Failure<NextCode>{
          .message = std::forward<decltype(failure)>(failure).message,
          .where = where,
          .error_code = std::invoke(std::forward<F>(translate), error_code)};
    });
    return Result<T, NextCode>(std::move(next));
  }

private:
  template <class, ErrorCode>
  friend class Result;

  /// Takes over what another result held.
  ///
  /// @param expected The value or the failure.
  explicit Result(std::expected<T, error_type> expected) noexcept
      : expected_(std::move(expected)) {}

  std::expected<T, error_type> expected_; ///< The value or the failure.
};

/// Reports the success of a function that has no value to return.
///
/// @return A success that converts to `Result<void, EC>` for every error code `EC`.
[[nodiscard]] inline detail::Ok ok() noexcept { return {}; }

} // namespace ansatz::core

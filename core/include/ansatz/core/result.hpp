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
///   return compute_fluxes(u, out);
/// }
/// ```
#pragma once

#include <ansatz/core/error.hpp>

#include <cassert>
#include <concepts>
#include <expected>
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
                "look like a success.");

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

private:
  std::expected<T, error_type> expected_; ///< The value or the failure.
};

/// Reports the success of a function that has no value to return.
///
/// @return A success that converts to `Result<void, EC>` for every error code `EC`.
[[nodiscard]] inline detail::Ok ok() noexcept { return {}; }

} // namespace ansatz::core

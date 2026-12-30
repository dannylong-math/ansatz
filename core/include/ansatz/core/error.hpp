/// @file
/// The two ways to report that something failed.
///
/// - A *recoverable* failure is returned. The caller may have a strategy for it, such as a
///   smaller time step. See `ansatz::core::recoverable`.
/// - A *fatal* error is thrown and ends the run. See `ansatz::core::fatal`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace ansatz::core {

/// A type that tells a program what went wrong: an `enum class`.
///
/// Each library defines its own for its operations, over the smallest integer type that fits,
/// and a `to_string` for logs. Declare it `enum class [[nodiscard]]`, so that the compiler
/// reports a code that a function returns and nobody looks at.
template <class EC>
concept ErrorCode = std::is_scoped_enum_v<EC>;

/// A failure that the caller may be able to recover from.
///
/// Decisions are made on `error_code` alone. The message is never inspected by code.
///
/// @tparam EC Type of the error code.
template <ErrorCode EC>
struct Failure {
  std::string message;        ///< What happened, for a person who reads a log.
  std::source_location where; ///< Where the failure was created.
  EC error_code;              ///< What happened, for code that decides what to do.
};

/// Why a function supplied by the user, such as a residual, could not be evaluated.
///
/// Kernels return it on its own, as they cannot hold a message.
enum class [[nodiscard]] EvaluationError : std::uint8_t {
  none,               ///< No failure. Only for kernels, never to be passed to `recoverable`.
  invalid_state,      ///< The state has no physical meaning, such as a negative density.
  inner_solve_failed, ///< A solve inside the function failed, such as one for the temperature.
  other,              ///< Any other failure.
};

/// Name of an error, for logs.
///
/// @param error The error to name.
/// @return The name of the enumerator.
[[nodiscard]] constexpr std::string_view to_string(EvaluationError error) noexcept {
  switch (error) {
  case EvaluationError::none: return "none";
  case EvaluationError::invalid_state: return "invalid_state";
  case EvaluationError::inner_solve_failed: return "inner_solve_failed";
  case EvaluationError::other: return "other";
  }
  std::unreachable();
}

/// Reports a failure that the caller may be able to recover from.
///
/// @tparam EC Type of the error code.
/// @param error_code What happened, for code.
/// @param message What happened, for people.
/// @param where Where the failure was created. Leave it out to use the place of the call.
/// @return The failure, to be returned from the calling function.
template <ErrorCode EC>
[[nodiscard]] Failure<EC>
recoverable(EC error_code, std::string message,
            std::source_location where = std::source_location::current()) {
  return Failure<EC>(std::move(message), where, error_code);
}

namespace detail {

// The number of this rank, set by Context. A function that throws knows no communication.
inline constinit int this_rank = 0;

} // namespace detail

/// A problem that ends the run. The libraries throw it and never catch it.
class FatalError : public std::runtime_error {
public:
  /// Creates the error without throwing it; `fatal` does both.
  ///
  /// @param message What happened, for people.
  /// @param where Where it happened. Leave it out to use the place of the call.
  explicit FatalError(const std::string& message,
                      std::source_location where = std::source_location::current())
      : FatalError(std::string(where.file_name()) + ":" + std::to_string(where.line()) + ": ",
                   message, where) {}

  /// What happened, without the place that `what()` puts in front of it.
  ///
  /// @return The message, valid as long as this object.
  [[nodiscard]] std::string_view message() const noexcept {
    return what() + message_start_;
  }

  /// Where it happened.
  ///
  /// @return The place in the source code.
  [[nodiscard]] const std::source_location& where() const noexcept { return where_; }

  /// The rank on which it happened.
  ///
  /// @return The number of the rank, or 0 if the error is older than the first `Context`.
  [[nodiscard]] int rank() const noexcept { return rank_; }

private:
  /// Puts the place in front of the message.
  ///
  /// @param place Text that names `where`.
  /// @param message What happened, for people.
  /// @param where Where it happened.
  FatalError(const std::string& place, const std::string& message, std::source_location where)
      : std::runtime_error(place + message), where_(where), message_start_(place.size()) {}

  std::source_location where_; ///< Where it happened.
  std::size_t message_start_;  ///< Where the message starts in `what()`.
  int rank_ = detail::this_rank; ///< Where it happened, among the ranks.
};

/// Ends the run because of a problem that no caller can recover from.
///
/// @param message What happened, for people.
/// @param where Where it happened. Leave it out to use the place of the call.
/// @throws FatalError Always.
[[noreturn]] inline void fatal(const std::string& message,
                               std::source_location where = std::source_location::current()) {
  throw FatalError(message, where);
}

} // namespace ansatz::core

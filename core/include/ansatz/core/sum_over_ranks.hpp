/// @file
/// Sums over all ranks that share one message, such as dot products and norms.
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/ranks_in_step.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>

namespace ansatz::core {

/// What this rank adds to a result that needs a sum over all ranks.
///
/// `part.numbers` is a `std::array<double, n>`, and `P::result(sums)` turns the sums of these
/// numbers over all ranks into the result. `LocalSum`, `LocalNorm` and `LocalRootMeanSquare` are
/// such types.
template <class P>
concept LocalPart = requires(const P& part) {
  typename std::integral_constant<std::size_t, std::tuple_size<decltype(P::numbers)>::value>;
  requires std::same_as<decltype(P::numbers),
                        std::array<double, std::tuple_size<decltype(P::numbers)>::value>>;
  P::result(part.numbers);
};

/// The part of this rank in a sum.
///
/// @tparam T Type of the sum. The ranks add in `double`, which holds integers up to
///   \f$2^{53}\f$ exactly.
template <comm::Reducible T>
struct LocalSum {
  std::array<double, 1> numbers; ///< The sum on this rank.

  /// The sum over all ranks.
  /// @param sums The numbers, added over all ranks.
  /// @return The sum.
  [[nodiscard]] static T result(const std::array<double, 1>& sums) {
    return static_cast<T>(sums[0]);
  }
};

/// The part of this rank in a 2-norm.
///
/// @tparam T Type of the norm.
template <std::floating_point T>
struct LocalNorm {
  std::array<double, 1> numbers; ///< The sum of the squares on this rank.

  /// The norm over all ranks.
  /// @param sums The numbers, added over all ranks.
  /// @return The square root of the sum.
  [[nodiscard]] static T result(const std::array<double, 1>& sums) {
    return static_cast<T>(std::sqrt(sums[0]));
  }
};

/// The part of this rank in a root mean square.
///
/// @tparam T Type of the result.
template <std::floating_point T>
struct LocalRootMeanSquare {
  std::array<double, 2> numbers; ///< The sum of the squares on this rank, and how many there are.

  /// The root mean square over all ranks.
  /// @param sums The numbers, added over all ranks.
  /// @return The square root of the mean, or 0 if there are no values.
  [[nodiscard]] static T result(const std::array<double, 2>& sums) {
    return static_cast<T>(std::sqrt(sums[0] / std::max(sums[1], 1.0)));
  }
};

/// The part of this rank in the number of ranks for which something holds, such as a failure.
///
/// @param holds Whether it holds on this rank.
/// @return What to give to `sum_over_ranks`.
[[nodiscard]] constexpr LocalSum<std::int64_t> local_count(bool holds) noexcept {
  return {{holds ? 1.0 : 0.0}};
}

namespace detail {

// The numbers of several parts behind each other, as one message.
template <LocalPart... P>
class SharedSum {
public:
  using Results = std::tuple<decltype(P::result(P::numbers))...>;

  explicit SharedSum(const P&... parts) {
    auto next = numbers.begin();
    ((next = std::ranges::copy(parts.numbers, next).out), ...);
  }

  [[nodiscard]] Results results() const {
    auto next = numbers.begin();
    const auto take = [&next]<class Q>(std::type_identity<Q>) {
      decltype(Q::numbers) sums;
      std::copy_n(next, sums.size(), sums.begin());
      next += sums.size();
      return Q::result(sums);
    };
    return Results{take(std::type_identity<P>())...}; // braces keep the order
  }

  std::array<double, (std::tuple_size_v<decltype(P::numbers)> + ...)> numbers;
};

} // namespace detail

/// Sums over all ranks that were started, and may not be there yet.
///
/// `start_sum_over_ranks` returns one. It can be moved, for example into a member of a solver. If
/// nobody asks for the results, its destructor waits for them.
///
/// @tparam C Type of the communication.
/// @tparam P Types of the parts.
template <Communication C, LocalPart... P>
class [[nodiscard]] PendingSum {
public:
  /// Starts the sums. Programs call `start_sum_over_ranks` instead.
  ///
  /// @param communication Connects the ranks.
  /// @param parts What this rank adds.
  explicit PendingSum(const C& communication, const P&... parts)
      : sum_(std::make_unique<Sum>(parts...)), pending_(communication.start_sum(sum_->numbers)) {}

  /// Takes over what the other object waits for.
  PendingSum(PendingSum&&) noexcept = default;
  PendingSum& operator=(PendingSum&&) = delete;

  /// Waits for the sums if nobody did.
  ~PendingSum() = default;

  /// Waits for the sums. Calling it again gives the same results.
  ///
  /// @return A `std::tuple` with the result of each part.
  /// @pre The object was not moved from.
  [[nodiscard]] auto wait() {
    assert(sum_ != nullptr && "a sum was used after it was moved from");
    pending_.wait();
    return sum_->results();
  }

private:
  using Sum = detail::SharedSum<P...>; ///< The message.
  /// What the communication returns.
  using Pending = decltype(std::declval<const C&>().start_sum(std::declval<Sum&>().numbers));

  std::unique_ptr<Sum> sum_; ///< Stays in place when this object moves, as MPI writes to it.
  Pending pending_;          ///< Waits when it ends, so it has to end before the message.
};

/// Adds the parts of all ranks. All results travel in one message.
///
/// ```cpp
/// const auto [product, length, failures] = core::sum_over_ranks(
///     context, x.local_dot(y), x.local_norm(), core::local_count(failed));
/// ```
///
/// All ranks call it together, with parts of the same types, and all get the same results. These
/// are also the same in every run with the same number of ranks, as far as the MPI library follows
/// the recommendation of the MPI standard. The same sum in another message, or started with
/// `start_sum_over_ranks`, can differ in rounding, as the ranks may be added in another order.
///
/// @param context Connects the ranks.
/// @param parts What this rank adds.
/// @return A `std::tuple` with the result of each part.
template <Backend B, Communication C, LocalPart... P>
  requires(sizeof...(P) > 0)
[[nodiscard]] auto sum_over_ranks(const Context<B, C>& context, const P&... parts) {
  detail::SharedSum<P...> sum(parts...);
  detail::check_in_step(context.communication(), detail::Step::sum);
  context.communication().sum(sum.numbers);
  return sum.results();
}

/// Starts what `sum_over_ranks` does, and returns without waiting, so that other work can be done
/// while the message travels.
///
/// All ranks start their sums in the same order.
///
/// @param context Connects the ranks.
/// @param parts What this rank adds. They are copied.
/// @return Its function `wait()` returns the results.
template <Backend B, Communication C, LocalPart... P>
  requires(sizeof...(P) > 0)
[[nodiscard]] PendingSum<C, P...> start_sum_over_ranks(const Context<B, C>& context,
                                                       const P&... parts) {
  detail::check_in_step(context.communication(), detail::Step::deferred_sum);
  return PendingSum<C, P...>(context.communication(), parts...);
}

} // namespace ansatz::core

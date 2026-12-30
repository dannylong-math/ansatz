/// @file
/// How all ranks learn why a function failed on one of them.
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/ranks_in_step.hpp>
#include <ansatz/core/result.hpp>

#include <array>
#include <cstdint>
#include <source_location>
#include <string>
#include <type_traits>
#include <utility>

namespace ansatz::core {

/// Turns the results of all ranks into failures with the same error code if one of them failed.
///
/// A failure on one rank is a success on the others, and they must not go separate ways, as each
/// would wait for messages of the other. All ranks call this together, and it sends one message.
/// Where a sum over all ranks is needed anyway, count the failures there, and call it only if
/// there are any:
///
/// ```cpp
/// auto result = core::run_pass(context, batches, kernel, reads, write);
/// const auto [norm, failures] = core::sum_over_ranks(
///     context, residual.local_norm(), core::local_count(!result));
/// if (failures > 0) return core::agree_on_failure(context, std::move(result));
/// ```
///
/// If several ranks failed, the one with the smallest number decides. It keeps its failure. The
/// others get its error code, and a message that names the code and the rank.
///
/// @tparam T Type of the value.
/// @tparam EC Type of the error code, of at most 32 bits. There is a function `to_string` for it.
/// @param context Connects the ranks.
/// @param result What happened on this rank.
/// @param where The place in the failures of the other ranks. Leave it out to use the place of the
///   call.
/// @return The result of this rank if no rank failed, and otherwise a failure on every rank.
template <Backend B, Communication C, class T, ErrorCode EC>
Result<T, EC> agree_on_failure(const Context<B, C>& context, Result<T, EC> result,
                               std::source_location where = std::source_location::current()) {
  using Code = std::underlying_type_t<EC>;
  static_assert(sizeof(Code) <= sizeof(std::uint32_t), "an error code has at most 32 bits");
  constexpr int code_bits = 32;

  // One number holds the rank and, below it, the error code. The first rank gives the largest one,
  // and a success gives 0.
  const C& communication = context.communication();
  detail::check_in_step(communication, detail::Step::agreement, where);
  std::array<std::int64_t, 1> number{0};
  if (!result) {
    const auto code = static_cast<std::uint32_t>(std::to_underlying(result.error().error_code));
    const std::int64_t ranks_from_here = communication.size() - communication.rank();
    number[0] = (ranks_from_here << code_bits) | code;
  }
  communication.max(number);

  if (number[0] == 0) return result;
  const int rank = communication.size() - static_cast<int>(number[0] >> code_bits);
  if (rank == communication.rank()) return result;
  const auto error = static_cast<EC>(static_cast<Code>(static_cast<std::uint32_t>(number[0])));
  return recoverable(error, std::string(to_string(error)) + " on rank " + std::to_string(rank),
                     where);
}

} // namespace ansatz::core

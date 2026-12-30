/// @file
/// A check, in builds with assertions, that all ranks do the same next.
#pragma once

#include <ansatz/core/communication.hpp>
#include <ansatz/core/error.hpp>

#include <array>
#include <cstdint>
#include <source_location>
#include <string>
#include <string_view>
#include <utility>

namespace ansatz::core::detail {

// What all ranks start together. Not the exchanges of a Communication, which only pairs of ranks
// have to agree on.
enum class Step : std::uint8_t {
  layout,
  pass,
  refresh,
  combine,
  sum,
  deferred_sum, // has to differ from sum, as MPI does not match the two
  maximum,
  agreement,
  memory,
};

[[nodiscard]] constexpr std::string_view to_string(Step step) noexcept {
  switch (step) {
  case Step::layout: return "a layout with neighbors";
  case Step::pass: return "a pass over cells";
  case Step::refresh: return "a refresh of ghost values";
  case Step::combine: return "a combination of ghost values";
  case Step::sum: return "a sum over all ranks";
  case Step::deferred_sum: return "a sum over all ranks without waiting for it";
  case Step::maximum: return "a maximum over all ranks";
  case Step::agreement: return "agree_on_failure";
  case Step::memory: return "a layout with shared memory, or an allocation";
  }
  std::unreachable();
}

// The message of the check. Tests that count messages recognize it by this type.
using StepNumbers = std::array<std::int32_t, 2>;

// Call it before the first message of a step. If a rank went another way, for example with an early
// return after a failure, all ranks end with a fatal error instead of waiting forever. A rank that
// starts nothing anymore is not noticed. Does nothing in builds without assertions.
template <Communication C>
void check_in_step([[maybe_unused]] const C& communication, [[maybe_unused]] Step step,
                   [[maybe_unused]] std::source_location where = std::source_location::current()) {
#ifndef NDEBUG
  if (communication.size() == 1) return;
  const auto number = static_cast<std::int32_t>(step);
  StepNumbers numbers{number, -number}; // the largest and, with its sign changed, the smallest
  communication.max(numbers);
  if (numbers[0] == -numbers[1]) return;
  fatal("the ranks went separate ways: this one starts " + std::string(to_string(step)) +
            ", and another one something else",
        where);
#endif
}

} // namespace ansatz::core::detail

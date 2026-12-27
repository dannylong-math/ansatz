// Every way in which ranks on the same computer can exchange ghost values.
#pragma once

#include <ansatz/core/memory.hpp>

#include <array>

constexpr ansatz::core::LayoutOptions sends_messages{};
constexpr ansatz::core::LayoutOptions copies_with_barrier{
    .sharing = ansatz::core::Sharing::shared_copy};
constexpr ansatz::core::LayoutOptions copies_with_counters{
    .sharing = ansatz::core::Sharing::shared_copy,
    .synchronization = ansatz::core::Synchronization::counters};
constexpr ansatz::core::LayoutOptions in_place_with_barrier{
    .sharing = ansatz::core::Sharing::in_place};
constexpr ansatz::core::LayoutOptions in_place_with_counters{
    .sharing = ansatz::core::Sharing::in_place,
    .synchronization = ansatz::core::Synchronization::counters};

constexpr std::array ways_with_shared_memory{copies_with_barrier, copies_with_counters,
                                             in_place_with_barrier, in_place_with_counters};
constexpr std::array every_way{sends_messages, copies_with_barrier, copies_with_counters,
                               in_place_with_barrier, in_place_with_counters};

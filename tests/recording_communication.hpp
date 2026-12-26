// A communication that counts what is sent, for tests of how many messages an algorithm needs.
#pragma once

#include <ansatz/core/communication.hpp>
#include <ansatz/core/ranks_in_step.hpp>

#include <concepts>
#include <cstddef>
#include <memory>
#include <optional>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

template <ansatz::core::Communication C = ansatz::core::comm::Single>
class RecordingCommunication {
 public:
  struct Log {
    std::vector<std::size_t> reductions;  // how many numbers each one combined
    int waited_for = 0;                   // how many of the reductions did not return at once
    int exchanges = 0;
  };
  std::shared_ptr<Log> log = std::make_shared<Log>();

  RecordingCommunication() = default;
  // Reports another number of ranks, for checks that send no messages.
  explicit RecordingCommunication(int pretended_size) : pretended_size_(pretended_size) {}

  [[nodiscard]] int rank() const { return communication_.rank(); }
  [[nodiscard]] int size() const { return pretended_size_.value_or(communication_.size()); }
  template <class R>
  void sum(R&& numbers) const {
    record(numbers);
    ++log->waited_for;
    communication_.sum(std::forward<R>(numbers));
  }
  template <class R>
  void max(R&& numbers) const {
    // Only builds with assertions send these.
    if constexpr (not std::same_as<std::remove_cvref_t<R>, ansatz::core::detail::StepNumbers>) {
      record(numbers);
      ++log->waited_for;
    }
    communication_.max(std::forward<R>(numbers));
  }
  template <class R>
  [[nodiscard]] auto start_sum(R&& numbers) const {
    record(numbers);
    return communication_.start_sum(std::forward<R>(numbers));
  }
  template <class R>
  [[nodiscard]] auto start_max(R&& numbers) const {
    record(numbers);
    return communication_.start_max(std::forward<R>(numbers));
  }
  template <class R>
  [[nodiscard]] auto start_exchange(const R& neighbors) const {
    ++log->exchanges;
    return communication_.start_exchange(neighbors);
  }
  static void end_run() noexcept { C::end_run(); }

 private:
  void record(const auto& numbers) const { log->reductions.push_back(std::ranges::size(numbers)); }

  C communication_;
  std::optional<int> pretended_size_;
};

// A backend that records what is allocated, for tests of memory.
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>

#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

struct RecordingBackend {
  struct Log {
    std::vector<std::size_t> allocated;                                // the size of each array in bytes
    std::size_t limit = std::numeric_limits<std::size_t>::max();       // of one array in bytes
    int loops = 0;                                                     // how many were started
    int finished_loops = 0;                                            // how many were waited for
    int copies = 0;                                                    // how many were started
    int finished_copies = 0;                                           // how many were waited for
    std::optional<std::size_t> available;                              // in bytes, if known
  };
  std::shared_ptr<Log> log = std::make_shared<Log>();
  ansatz::core::backend::Serial serial{};

  [[nodiscard]] std::optional<std::size_t> available_memory() const { return log->available; }

  // The memory is not zero, as it may happen to be otherwise.
  template <class T>
  [[nodiscard]] auto allocate(std::size_t count) const {
    if (count * sizeof(T) > log->limit) { ansatz::core::fatal("the limit is reached"); }
    log->allocated.push_back(count * sizeof(T));
    auto numbers = serial.allocate<T>(count);
    for (std::size_t i = 0; i < count; ++i) { numbers[i] = T(7); }
    return numbers;
  }
  template <class T>
  void copy(const T* from, std::size_t count, T* to) const {
    ++log->copies;
    serial.copy(from, count, to);
  }
  template <class Body>
  void for_each(ansatz::core::IndexRange range, const Body& body) const {
    ++log->loops;
    serial.for_each(range, body);
  }
  template <class T, class Combine, class Transform>
  [[nodiscard]] T reduce(ansatz::core::IndexRange range, T identity, const Combine& combine,
                         const Transform& transform) const {
    return serial.reduce(range, identity, combine, transform);
  }
  void wait() const {
    log->finished_loops = log->loops;
    log->finished_copies = log->copies;
  }
};

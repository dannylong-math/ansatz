// A backend that shows a missing wait() every time, if a test gets there with a loop that was started
// and not waited for.
#pragma once

#include <ansatz/core/alpaka.hpp>
#include <ansatz/core/index.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <semaphore>
#include <type_traits>
#include <utility>

// Runs loops on the second thread of alpaka, but holds them back until somebody waits. With alpaka
// alone, a loop is often done by the time at which it is missed. Here, code that does not wait
// always finds the values from before the loop.
class HeldAlpaka {
 public:
  template <class T>
    requires std::is_trivially_copyable_v<T>
  [[nodiscard]] auto allocate(std::size_t count) const {
    return queue_->alpaka.allocate<T>(count);
  }
  [[nodiscard]] static std::optional<std::size_t> available_memory() {
    return Alpaka::available_memory();
  }
  template <class T>
    requires std::is_trivially_copyable_v<T>
  void copy(const T* from, std::size_t count, T* to) const {
    queue_->hold();
    queue_->alpaka.copy(from, count, to);
  }
  template <class Body>
  void for_each(ansatz::core::IndexRange range, const Body& body) const {
    queue_->hold();
    queue_->alpaka.for_each(range, body);
  }
  template <class T, class Combine, class Transform>
  [[nodiscard]] T reduce(ansatz::core::IndexRange range, T identity, const Combine& combine,
                         const Transform& transform) const {
    queue_->release();
    return queue_->alpaka.reduce(range, std::move(identity), combine, transform);
  }
  void wait() const {
    queue_->release();
    queue_->alpaka.wait();
  }

 private:
  using Alpaka = ansatz::core::backend::Alpaka<alpaka::queueKind::NonBlocking>;

  // Shared by all copies, as they share the queue of alpaka.
  struct Queue {
    Alpaka alpaka;
    std::binary_semaphore gate{0};
    bool is_held = false;

    Queue() = default;
    Queue(const Queue&) = delete;
    Queue& operator=(const Queue&) = delete;
    ~Queue() {
      release();
      alpaka.wait();
    }

    // Makes the thread wait in front of all that comes next.
    void hold() {
      if (std::exchange(is_held, true)) { return; }
      alpaka.for_each({.begin = 0, .end = 1},
                      [this](ansatz::core::LocalIndex /*i*/) { gate.acquire(); });
    }
    void release() {
      if (std::exchange(is_held, false)) { gate.release(); }
    }
  };
  std::shared_ptr<Queue> queue_ = std::make_shared<Queue>();
};

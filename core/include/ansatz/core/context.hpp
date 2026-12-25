/// @file
/// The object that says where a program computes and how its ranks communicate.
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <utility>

namespace ansatz::core {

namespace detail {

// The ranks that the handler below ends. 0 as long as it is not installed.
inline constinit int ranks_to_end = 0;

// Prints in one piece, as other ranks may write at the same time.
inline void print_fatal_error(const char* what) noexcept {
  if (ranks_to_end > 1) {
    std::fprintf(stderr, "fatal error on rank %d: %s\n", this_rank, what);
  } else {
    std::fprintf(stderr, "fatal error: %s\n", what);
  }
}

// Called by std::terminate. The stack is still that of the error, so a debugger shows its place.
template <Communication C>
[[noreturn]] void end_after_error() noexcept {
  if (const std::exception_ptr error = std::current_exception()) {
    try {
      std::rethrow_exception(error);
    } catch (const std::exception& exception) {
      print_fatal_error(exception.what());
    } catch (...) {
      print_fatal_error("an exception of unknown type");
    }
  } else {
    print_fatal_error("std::terminate was called");
  }
  C::end_run();
  std::abort(); // in case it returned, which the concept cannot rule out
}

} // namespace detail

/// Where a program computes, and how its ranks communicate.
///
/// ```cpp
/// const core::Context context; // one process, ordinary loops
/// ```
///
/// Create it at the start of `main` and pass it on by reference. It is never global, and cannot
/// be copied or moved, so that other objects can refer to it.
///
/// It also makes sure that an error on one rank does not leave the others waiting: from its
/// creation until the end of the program, an exception that nobody catches, such as
/// `FatalError`, is printed with the number of the rank and ends all ranks. This replaces the
/// handler of `std::terminate`. If a program creates several contexts, in any order, the
/// communication with the most ranks ends the run.
///
/// @warning Do not catch such an error while the context exists, unless the handler then calls
/// `end_run()` of the communication. The other ranks may be waiting for this one, and destroying
/// the context waits for them.
///
/// @tparam B Type of the backend.
/// @tparam C Type of the communication.
template <Backend B = backend::Serial, Communication C = comm::Single>
class Context {
public:
  /// Takes over the backend and the communication, and installs the handler for errors.
  ///
  /// @param backend Runs the loops.
  /// @param communication Connects the ranks.
  explicit Context(B backend = B(), C communication = C())
      : backend_(std::move(backend)), communication_(std::move(communication)) {
    if (communication_.size() < detail::ranks_to_end) return; // the handler reaches more ranks
    detail::ranks_to_end = communication_.size();
    detail::this_rank = communication_.rank();
    std::set_terminate(detail::end_after_error<C>);
  }

  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  /// What runs the loops.
  ///
  /// @return The backend, valid as long as this object.
  [[nodiscard]] const B& backend() const noexcept { return backend_; }

  /// What connects the ranks.
  ///
  /// @return The communication, valid as long as this object.
  [[nodiscard]] const C& communication() const noexcept { return communication_; }

private:
  [[no_unique_address]] B backend_;       ///< Runs the loops.
  [[no_unique_address]] C communication_; ///< Connects the ranks.
};

} // namespace ansatz::core

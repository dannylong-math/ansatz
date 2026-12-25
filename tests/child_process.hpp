// Runs code that may end the program, in a copy of the test program.
#pragma once

#include <boost/ut.hpp>

#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <string>

// Writes the coverage counters, which a process that ends early would lose. Null in every
// other build.
[[gnu::weak]] int write_coverage() asm("__llvm_profile_write_file");

[[noreturn]] inline void end_child(int status) {
  if (write_coverage != nullptr) { write_coverage(); }
  _exit(status);  // without running the remaining tests or flushing the parent's output
}

struct ChildProcess {
  bool died;           // it did not get to the end of the code
  std::string output;  // what it wrote to stderr
};

template <class Body>
ChildProcess run_in_child(Body body) {
  std::array<int, 2> ends{};
  if (pipe(ends.data()) != 0) {
    std::perror("pipe");
    std::abort();
  }
  const pid_t child = fork();
  if (child < 0) {
    std::perror("fork");
    std::abort();
  }
  if (child == 0) {
    dup2(ends[1], STDERR_FILENO);
    close(ends[0]);
    close(ends[1]);
    std::signal(SIGABRT, [](int) { end_child(1); });  // faster than a core dump
    body();
    end_child(0);
  }
  close(ends[1]);
  std::string output;
  std::array<char, 256> buffer{};
  for (ssize_t count = 0; (count = read(ends[0], buffer.data(), buffer.size())) > 0;) {
    output.append(buffer.data(), static_cast<std::size_t>(count));
  }
  close(ends[0]);
  int status = 0;
  waitpid(child, &status, 0);
  return {.died = status != 0, .output = output};
}

#ifdef NDEBUG
inline constexpr bool has_assertions = false;
#else
inline constexpr bool has_assertions = true;
#endif

// Expects the end of the program, naming the line of the creation. Without assertions
// nothing is checked, and the code runs to its end.
template <class Body>
void expect_caught(std::uint_least32_t created, Body body,
                   std::source_location caller = std::source_location::current()) {
  const auto [died, output] = run_in_child(body);
  const std::string place = std::string{caller.file_name()} + ":" + std::to_string(created) + ": ";
  boost::ut::expect(boost::ut::that % died == has_assertions, caller);
  boost::ut::expect(boost::ut::that % output.contains(place) == has_assertions, caller) << output;
}

template <class Body>
void expect_accepted(Body body, std::source_location caller = std::source_location::current()) {
  const auto [died, output] = run_in_child(body);
  boost::ut::expect(not died, caller) << output;
}

// Expects that an assertion with this message ends the program. Without assertions the code is
// not run, as its behavior is undefined.
template <class Body>
void expect_asserts(const std::string& message, Body body,
                    std::source_location caller = std::source_location::current()) {
  if (not has_assertions) {
    boost::ut::expect(true, caller);  // a test without any expectation counts as failed
    return;
  }
  const auto [died, output] = run_in_child(body);
  boost::ut::expect(died, caller);
  boost::ut::expect(output.contains(message), caller) << output;
}

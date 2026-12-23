// Selects tests by tag for ut. CMakeLists.txt includes this file at the top of
// every test file, so tests only need <boost/ut.hpp>.
//
// UT_TAGS holds tags separated by ";". A test runs if it has one of them and
// none of those marked with "!". Without a tag to select, every test qualifies.
// "*" matches any text and "?" any one character:
//
//   UT_TAGS='fn:a::f;fn:a::g'    either tag
//   UT_TAGS='fn:a::*;!slow'      everything in a that is not slow
//   UT_TAGS='!slow;!io'          everything that is neither slow nor io
#pragma once

#include <boost/ut.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

namespace ut_tags {
namespace ut = boost::ut;

// CTest shows a test that returns this as skipped, see CMakeLists.txt.
inline constexpr int exit_skipped = 77;

class runner : public ut::runner<ut::reporter_junit<ut::printer>> {
  using base = ut::runner<ut::reporter_junit<ut::printer>>;

 public:
  runner() {
    const char* env = std::getenv("UT_TAGS");
    std::string_view rest = env != nullptr ? env : "";
    while (not rest.empty()) {
      const auto end = std::min(rest.find(';'), rest.size());
      const auto tag = rest.substr(0, end);
      if (tag.starts_with('!')) {
        excluded_.push_back(tag.substr(1));
      } else if (not tag.empty()) {
        selected_.push_back(tag);
      }
      rest.remove_prefix(std::min(end + 1, rest.size()));
    }
  }

  // ut calls on() for everything that happens. Events without an overload below
  // go straight to its own runner.
  template <class TEvent>
  auto on(TEvent event) {
    return base::on(event);
  }

  template <class... Ts>
  void on(ut::events::test<Ts...> test) {
    // Sections belong to the test around them. Names and options given on the
    // command line are for ut to handle.
    if (level_ > 0 or uses_command_line()) {
      base::on(test);
      return;
    }
    if (not selects(test.tag)) {
      on(ut::events::skip<>{.type = test.type, .name = test.name});
      return;
    }
    ++ran_;
    const auto asserts_before = asserts_;
    const auto fails_before = fails_;
    base::on(test);
    if (asserts_ == asserts_before and fails_ == fails_before) {
      std::cerr << "\nTest \"" << test.name << "\" has no asserts\n";
      ++without_asserts_;
    }
  }

  template <class... Ts>
  void on(ut::events::skip<Ts...> test) {
    ++skipped_;
    base::on(test);
  }

  template <class TExpr>
  [[nodiscard]] auto on(ut::events::assertion<TExpr> assertion) -> bool {
    ++asserts_;
    return base::on(assertion);
  }

  // Runs the tests and returns the exit code for main.
  [[nodiscard]] auto run_all(int argc, const char** argv) -> int {
    tag_ = {"*"};  // ut skips tagged tests by default; selects() decides instead
    const bool failed = base::run({.report_errors = true, .argc = argc, .argv = argv});
    if (failed or without_asserts_ > 0) { return EXIT_FAILURE; }
    if (ran_ > 0 or uses_command_line()) { return EXIT_SUCCESS; }
    if (skipped_ > 0) { return exit_skipped; }
    std::cerr << "\nThis file has no tests\n";
    return EXIT_FAILURE;
  }

 private:
  [[nodiscard]] static auto uses_command_line() -> bool {
    using options = ut::detail::cfg;
    return not options::query_pattern.empty() or options::show_tests or options::show_test_names or
           options::list_tags;
  }

  [[nodiscard]] auto selects(const std::vector<std::string_view>& tags) const -> bool {
    const auto has_any = [&tags](const std::vector<std::string_view>& patterns) {
      return std::ranges::any_of(patterns, [&tags](std::string_view pattern) {
        return std::ranges::any_of(tags, [pattern](std::string_view tag) {
          return ut::utility::is_match(tag, pattern);
        });
      });
    };
    const bool disabled = std::ranges::find(tags, "skip") != tags.end();  // ut's own skip tag
    return not disabled and not has_any(excluded_) and (selected_.empty() or has_any(selected_));
  }

  std::vector<std::string_view> selected_{};
  std::vector<std::string_view> excluded_{};
  std::size_t ran_{};
  std::size_t skipped_{};
  std::size_t asserts_{};
  std::size_t without_asserts_{};
};

// What ut talks to. Suites register while static variables are initialised, and
// not every compiler has constructed the runner by then, so create it on first use.
struct runner_access {
  template <class TEvent>
  auto on(TEvent event) {
    return get().on(static_cast<TEvent&&>(event));
  }

  [[nodiscard]] auto run_all(int argc, const char** argv) -> int { return get().run_all(argc, argv); }

 private:
  [[nodiscard]] static auto get() -> runner& {
    static runner instance;
    return instance;
  }
};
inline runner_access access{};
}  // namespace ut_tags

// A reference, because MSVC does not link an object defined here directly.
template <>
inline auto& boost::ut::cfg<boost::ut::override> = ut_tags::access;

#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>

#include "child_process.hpp"

#include <cstdio>
#include <exception>
#include <source_location>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;

static_assert(core::Communication<core::comm::Single>);
static_assert(not core::Communication<int>);
static_assert(std::is_same_v<decltype(core::Context()),
                             core::Context<core::backend::Serial, core::comm::Single>>);

// Ends the run in a way that a test can tell from std::abort.
struct Recorded {
  [[nodiscard]] static int rank() noexcept { return 0; }
  [[nodiscard]] static int size() noexcept { return 1; }
  [[noreturn]] static void end_run() noexcept {
    std::fputs("ended by the communication\n", stderr);
    end_child(3);
  }
};

// Does not end the run, against the rules.
struct Returning {
  [[nodiscard]] static int rank() noexcept { return 0; }
  [[nodiscard]] static int size() noexcept { return 1; }
  static void end_run() noexcept { std::fputs("returned\n", stderr); }
};

// Runs the code as if it were main: ut does not get to catch its exceptions.
template <class Body>
ChildProcess run_as_main(Body body) {
  return run_in_child([&]() noexcept { body(); });
}

const suite<"context"> context_suite = [] {
  tag("fn:ansatz::core::Context") / "is a run with one rank by default"_test = [] {
    const core::Context context;
    expect(that % context.communication().rank() == 0);
    expect(that % context.communication().size() == 1);
  };

  tag("fn:ansatz::core::Context") / "a fatal error is printed and ends the program"_test = [] {
    const auto line = std::source_location::current().line() + 3;
    const auto [died, output] = run_as_main([] {
      const core::Context context;
      core::fatal("out of memory");
    });
    expect(died);
    expect(that % output ==
           "fatal error: " + std::string{__FILE__} + ":" + std::to_string(line) + ": out of memory\n");
  };

  tag("fn:ansatz::core::Context") / "handles errors after its own end"_test = [] {
    const auto [died, output] = run_as_main([] {
      { const core::Context context; }
      throw std::runtime_error("disk full");
    });
    expect(died);
    expect(that % output == std::string{"fatal error: disk full\n"});
  };

  tag("fn:ansatz::core::Context") / "reports what is not a standard exception"_test = [] {
    const auto unknown = run_as_main([] {
      const core::Context context;
      throw 3;
    });
    expect(unknown.died);
    expect(that % unknown.output == std::string{"fatal error: an exception of unknown type\n"});

    const auto terminated = run_as_main([] {
      const core::Context context;
      std::terminate();
    });
    expect(terminated.died);
    expect(that % terminated.output == std::string{"fatal error: std::terminate was called\n"});
  };

  tag("fn:ansatz::core::Context") / "ends the run through its communication"_test = [] {
    const auto [died, output] = run_as_main([] {
      const core::Context context{core::backend::Serial(), Recorded()};
      core::fatal("out of memory");
    });
    expect(died);
    expect(output.ends_with("out of memory\nended by the communication\n")) << output;
  };

  tag("fn:ansatz::core::Context") / "ends the program if the communication does not"_test = [] {
    const auto [died, output] = run_as_main([] {
      const core::Context context{core::backend::Serial(), Returning()};
      core::fatal("out of memory");
    });
    expect(died);
    expect(output.ends_with("out of memory\nreturned\n")) << output;
  };
};
}  // namespace

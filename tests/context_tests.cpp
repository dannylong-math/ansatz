#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>

#include "child_process.hpp"

#include <cstdio>
#include <exception>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;

static_assert(core::Communication<core::comm::Single>);
static_assert(not core::Communication<int>);
static_assert(std::is_same_v<decltype(core::Context()),
                             core::Context<core::backend::Serial, core::comm::Single>>);

// What a communication needs besides the functions that matter here.
struct Reductions {
  using Done = core::comm::Single::Done;
  static void sum(std::span<double> /*numbers*/) {}
  static void max(std::span<double> /*numbers*/) {}
  static Done start_sum(std::span<double> /*numbers*/) { return {}; }
  static Done start_max(std::span<double> /*numbers*/) { return {}; }
  static Done start_exchange(std::span<const core::comm::Neighbor<double>> /*neighbors*/) {
    return {};
  }
};

// Ends the run in a way that a test can tell from std::abort.
struct Recorded : Reductions {
  [[nodiscard]] static int rank() noexcept { return 0; }
  [[nodiscard]] static int size() noexcept { return 1; }
  [[noreturn]] static void end_run() noexcept {
    std::fputs("ended by the communication\n", stderr);
    end_child(3);
  }
};

// Rank 2 of 4, without the other ranks.
struct OneOfFour : Reductions {
  [[nodiscard]] static int rank() noexcept { return 2; }
  [[nodiscard]] static int size() noexcept { return 4; }
  [[noreturn]] static void end_run() noexcept {
    std::fputs("ended all four\n", stderr);
    end_child(3);
  }
};

// Does not end the run, against the rules.
struct Returning : Reductions {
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

  tag("fn:ansatz::core::Context") / "names the rank of an error if there are several"_test = [] {
    const auto fatal = run_as_main([] {
      const core::Context context{core::backend::Serial(), OneOfFour()};
      core::fatal("out of memory");
    });
    expect(fatal.output.starts_with("fatal error on rank 2: "sv)) << fatal.output;
    expect(fatal.output.ends_with(": out of memory\nended all four\n"sv)) << fatal.output;

    const auto other = run_as_main([] {
      const core::Context context{core::backend::Serial(), OneOfFour()};
      throw std::runtime_error("disk full");
    });
    expect(that % other.output == "fatal error on rank 2: disk full\nended all four\n"sv);
  };

  tag("fn:ansatz::core::Context") / tag("fn:ansatz::core::FatalError::rank") /
      "tells a fatal error its rank"_test = [] {
    const auto [died, output] = run_in_child([] {
      const core::Context context{core::backend::Serial(), OneOfFour()};
      std::fprintf(stderr, "%d", core::FatalError("out of memory").rank());
    });
    expect(not died);
    expect(that % output == "2"sv);
  };

  // A program may use a context of its own process beside that of the run.
  tag("fn:ansatz::core::Context") / "ends all ranks, whichever context came last"_test = [] {
    const auto single_last = run_as_main([] {
      const core::Context run{core::backend::Serial(), OneOfFour()};
      const core::Context own;
      throw std::runtime_error("disk full");
    });
    expect(that % single_last.output == "fatal error on rank 2: disk full\nended all four\n"sv);

    const auto single_first = run_as_main([] {
      const core::Context own;
      const core::Context run{core::backend::Serial(), OneOfFour()};
      throw std::runtime_error("disk full");
    });
    expect(that % single_first.output == "fatal error on rank 2: disk full\nended all four\n"sv);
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

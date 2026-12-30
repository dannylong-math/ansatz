#include <boost/ut.hpp>
#include <ansatz/core/run_pass.hpp>

#include "backend_checks.hpp"
#include "child_process.hpp"
#include "pass_checks.hpp"
#include "recording_backend.hpp"

#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::CellBatches;
using core::Combine;
using core::EvaluationError;

static_assert(core::CellMap<Line>);
static_assert(not core::CellMap<int>);

// Part of the numbers that another object holds.
struct View {
  std::span<double> numbers;
  std::span<double> values() const { return numbers; }
};

// Three values of its own and a copy of another one.
struct FieldWithCopies {
  struct Refresh {
    void wait() const {}
  };
  std::vector<double> numbers{1, 2, 3, 4};
  [[nodiscard]] std::span<const double> values() const { return numbers; }
  [[nodiscard]] std::span<const double> owned_values() const { return values().first(3); }
  [[nodiscard]] Refresh start_refresh_ghosts() const { return {}; }
};

template <class Field>
concept CanBeWritten =
    requires(Field& field) { core::scatter_into<Combine::add>(field, PerCell()); };
static_assert(CanBeWritten<Numbers<double>>);
static_assert(CanBeWritten<const View>);
static_assert(not CanBeWritten<const Numbers<double>>);

// 64 bytes is what every backend aligns to.
template <std::size_t Alignment>
struct Aligned {
  struct alignas(Alignment) Scratch {
    double number;
  };
};
static_assert(core::KernelWithScratch<Aligned<64>>);
static_assert(not core::KernelWithScratch<Aligned<128>>);

// Calls a function in each batch, and returns what it returns.
struct Call {
  using Scratch = std::array<double, 1>;
  const std::function<EvaluationError()>* function;
  EvaluationError operator()(const auto& /*batch*/, const auto& /*in*/, Scratch& /*scratch*/,
                             auto& /*out*/) const {
    return (*function)();
  }
};

struct ThreeFloats {
  using Scratch = std::array<float, 3>;
};

// An object that runs a pass, and gets its scratch memory from the registry.
struct Operator {
  std::optional<core::KernelScratch<Square, RecordingBackend>> scratch;

  void create_storage(core::MemoryRegistry<RecordingBackend>& registry) { scratch.emplace(registry); }
};

const suite<"run_pass"> run_pass_suite = [] {
  add_pass_tests<core::backend::Serial, Backward>();

  tag("fn:ansatz::core::run_pass") / "a failure names the place of the call"_test = [] {
    const core::Context context;
    const Numbers<double> in{{-1}};
    Numbers<double> out{{0}};
    const std::tuple reads{core::gather_from(in, PerCell())};
    const auto write = core::scatter_into<Combine::add>(out, PerCell());
    const CellBatches<4> batches({.begin = 0, .end = 1});
    const auto line = std::source_location::current().line() + 1;
    const auto result = core::run_pass(context, batches, CopyPositive(), reads, write);
    expect(not result) << fatal;
    expect(that % result.error().where.line() == line);
    expect(that % std::string_view{result.error().where.file_name()} == std::string_view{__FILE__});
  };

  tag("fn:ansatz::core::run_pass") / "a place outside of a field is caught"_test = [] {
    const core::Context context;
    const CellBatches<4> batches({.begin = 0, .end = 3});
    const Numbers<double> three{{1, 1, 1}};
    const Numbers<double> two{{1, 1}};
    expect_asserts("a map leads outside of a field that a pass reads", [&] {
      Numbers<double> out = three;
      core::run_pass(context, batches, CopyPositive(), std::tuple{core::gather_from(two, PerCell())},
                     core::scatter_into<Combine::add>(out, PerCell())).ignore();
    });
    expect_asserts("a map leads outside of the field that a pass writes", [&] {
      Numbers<double> out = two;
      core::run_pass(context, batches, CopyPositive(), std::tuple{core::gather_from(three, PerCell())},
                     core::scatter_into<Combine::add>(out, PerCell())).ignore();
    });
  };

  tag("fn:ansatz::core::run_pass") / "a ghost value in an interior batch is caught"_test = [] {
    const core::Context context;
    constexpr std::array<core::LocalIndex, 4> cells{0, 1, 2, 3};
    const auto run = [&](const auto& field, core::LocalIndex interior_cells) {
      Numbers<double> out{std::vector<double>(4)};
      return core::run_pass(context, core::ListedCellBatches<1>(cells, interior_cells), CopyPositive(),
                            std::tuple{core::gather_from(field, PerCell())},
                            core::scatter_into<Combine::add>(out, PerCell()));
    };
    // Both have three values of their own.
    const FieldInPlace elsewhere;
    const FieldWithCopies copies;
    expect(static_cast<bool>(run(elsewhere, 3)));
    expect(static_cast<bool>(run(copies, 3)));
    const std::string message = "or to a ghost value in an interior batch";
    expect_asserts(message, [&] { run(elsewhere, 4).ignore(); });
    expect_asserts(message, [&] { run(copies, 4).ignore(); });
  };

  tag("fn:ansatz::core::run_pass") / "writing a field that it reads is caught"_test = [] {
    expect_asserts("a pass writes a field that it reads", [] {
      const core::Context context;
      Numbers<double> u{{1, 1}};
      core::run_pass(context, CellBatches<4>({.begin = 0, .end = 2}), CopyPositive(),
                     std::tuple{core::gather_from(u, PerCell())},
                     core::scatter_into<Combine::add>(u, PerCell())).ignore();
    });
  };

  tag("fn:ansatz::core::run_pass") / "fields may share an array, but no numbers"_test = [] {
    const core::Context context;
    std::vector<double> numbers{1, 2, 3, 0, 0, 0};
    const std::span<double> all = numbers;
    const auto copy = [&](const View& from, const View& to, core::LocalIndex cells = 3) {
      return core::run_pass(context, CellBatches<4>({.begin = 0, .end = cells}), CopyPositive(),
                            std::tuple{core::gather_from(from, PerCell())},
                            core::scatter_into<Combine::add>(to, PerCell()));
    };
    expect(static_cast<bool>(copy({all.first(3)}, {all.last(3)})));
    expect(that % numbers == std::vector<double>{1, 2, 3, 1, 2, 3});
    expect(static_cast<bool>(copy({all}, {all.subspan(2, 0)}, 0))) << "no numbers to share";
    const std::string message = "a pass writes a field that it reads";
    expect_asserts(message, [&] { copy({all.first(4)}, {all.last(3)}).ignore(); });
    expect_asserts(message, [&] { copy({all.last(3)}, {all.first(4)}).ignore(); });
  };

  tag("fn:ansatz::core::KernelScratch") / "is allocated once and reported"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    Operator squares;
    registry.connect(squares, "squares");
    const auto report = registry.allocate();
    const std::vector<std::size_t> one_allocation{96};  // 3 Simd of 32 bytes
    expect(that % report.clients.size() == 1U) << fatal;
    expect(that % report.clients[0].client == std::string("squares"));
    expect(that % report.clients[0].arrays == 1U);
    expect(that % report.clients[0].scratch == 96U);
    expect(that % report.clients[0].persistent == 0U);

    const Numbers<double> in{std::vector<double>(9, 3.0)};
    Numbers<double> out{std::vector<double>(9)};
    for (int pass = 0; pass < 2; ++pass) {
      const auto result = core::run_pass(context, CellBatches<4>({.begin = 0, .end = 9}), Square(),
                                         *squares.scratch, std::tuple{core::gather_from(in, PerCell())},
                                         core::scatter_into<Combine::add>(out, PerCell()));
      expect(static_cast<bool>(result));
    }
    expect(that % out.numbers == std::vector<double>(9, 18.0));
    expect(that % context.backend().log->allocated == one_allocation);
  };

  tag("fn:ansatz::core::KernelScratch") / "has room for a size that is no multiple of 8"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const core::KernelScratch<ThreeFloats> scratch(registry);
    expect(that % registry.report().bytes() == 16U);
  };

  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::KernelScratch") /
      "scratch memory serves one pass at a time"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    core::KernelScratch<Call> scratch(registry);
    registry.allocate();
    Numbers<double> out{{0}};
    const auto run = [&](const std::function<EvaluationError()>& function) {
      return core::run_pass(context, CellBatches<4>({.begin = 0, .end = 1}), Call{&function},
                            scratch, std::tuple{}, core::scatter_into<Combine::add>(out, PerCell()));
    };
    const auto succeed = [] { return EvaluationError::none; };
    expect_asserts("two passes use the same scratch memory", [&] {
      run([&] {
        run(succeed).ignore();
        return EvaluationError::none;
      }).ignore();
    });
    // It is free again after a pass that failed, and after one that threw.
    expect(not run([] { return EvaluationError::other; }));
    expect(static_cast<bool>(run(succeed)));
    expect(throws<core::FatalError>([&] { run([]() -> EvaluationError { core::fatal("thrown"); }).ignore(); }));
    expect(static_cast<bool>(run(succeed)));
  };

  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::KernelScratch") /
      "a failure with scratch memory names the place of the call"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    core::KernelScratch<Call> scratch(registry);
    registry.allocate();
    Numbers<double> out{{0}};
    const std::function<EvaluationError()> fail = [] { return EvaluationError::other; };
    const auto write = core::scatter_into<Combine::add>(out, PerCell());
    const CellBatches<4> batches({.begin = 0, .end = 1});
    const auto line = std::source_location::current().line() + 1;
    const auto result = core::run_pass(context, batches, Call{&fail}, scratch, std::tuple{}, write);
    expect(not result) << fatal;
    expect(that % result.error().where.line() == line);
    expect(that % std::string_view{result.error().where.file_name()} == std::string_view{__FILE__});
  };
};
}  // namespace

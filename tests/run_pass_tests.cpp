#include <boost/ut.hpp>
#include <ansatz/core/run_pass.hpp>

#include "backend_checks.hpp"
#include "child_process.hpp"
#include "pass_checks.hpp"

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

static_assert(core::CellMap<Line>);
static_assert(not core::CellMap<int>);

// Part of the numbers that another object holds.
struct View {
  std::span<double> numbers;
  std::span<double> values() const { return numbers; }
};

template <class Field>
concept CanBeWritten =
    requires(Field& field) { core::scatter_into<Combine::add>(field, PerCell()); };
static_assert(CanBeWritten<Numbers<double>>);
static_assert(CanBeWritten<const View>);
static_assert(not CanBeWritten<const Numbers<double>>);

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
};
}  // namespace

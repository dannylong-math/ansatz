#include <boost/ut.hpp>
#include <ansatz/core/run_pass.hpp>

#include "backend_checks.hpp"
#include "pass_checks.hpp"

#include <source_location>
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
};
}  // namespace

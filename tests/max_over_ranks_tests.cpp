#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/max_over_ranks.hpp>
#include <ansatz/core/mpi.hpp>

#include "recording_communication.hpp"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using Recording = RecordingCommunication<core::comm::Mpi>;
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

const suite<"max over ranks"> max_over_ranks_suite = [] {
  tag("fn:ansatz::core::max_over_ranks") / "finds the largest with one message"_test = [] {
    const core::Context context{core::backend::Serial(), Recording()};
    const Recording& communication = context.communication();
    const auto of_rank = core::LocalMaxNorm<float>::of(communication.rank() + 0.5);
    const auto largest = core::max_over_ranks(context, of_rank);
    static_assert(std::same_as<decltype(largest), const float>);
    expect(that % largest == static_cast<float>(communication.size()) - 0.5F);
    expect(that % communication.log->reductions == std::vector<std::size_t>{2});
  };

  tag("fn:ansatz::core::max_over_ranks") / "a NaN on any rank reaches all of them"_test = [](int rank_with_nan) {
    const core::Context context{core::backend::Serial(), core::comm::Mpi()};
    const core::comm::Mpi& communication = context.communication();
    const double number = communication.rank() == rank_with_nan ? nan : 7;
    const double largest = core::max_over_ranks(context, core::LocalMaxNorm<double>::of(number));
    expect(that % std::isnan(largest) == (rank_with_nan < communication.size()));
  } | std::vector{0, 1, 3};

  tag("fn:ansatz::core::LocalMaxNorm::include") / "combines the parts of several vectors"_test = [] {
    const core::Context context;
    const auto combined = [&](double a, double b) {
      auto part = core::LocalMaxNorm<double>::of(a);
      part.include(core::LocalMaxNorm<double>::of(b));
      return core::max_over_ranks(context, part);
    };
    expect(that % combined(2, 3) == 3.0);
    expect(that % combined(3, 2) == 3.0);
    expect(std::isnan(combined(nan, 1)));
    expect(std::isnan(combined(1, nan)));
  };
};
}  // namespace

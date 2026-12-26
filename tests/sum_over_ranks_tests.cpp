#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/sum_over_ranks.hpp>

#include "recording_communication.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using Recording = RecordingCommunication<core::comm::Mpi>;
using Context = core::Context<core::backend::Serial, Recording>;

const suite<"sum over ranks"> sum_over_ranks_suite = [] {
  // Rank r holds r + 1 values, each of them 2. So 4 ranks hold 10 values.
  const Context context{core::backend::Serial(), Recording()};
  const Recording& communication = context.communication();
  const int size = communication.size();
  const double local = communication.rank() + 1;
  const double count = size * (size + 1) / 2.0;
  const core::LocalSum<float> sum{{2 * local}};
  const core::LocalNorm<double> norm{{36 * local * count}};  // chosen for a root without rounding
  const core::LocalRootMeanSquare<double> mean{{4 * local, local}};
  const bool failed = communication.rank() == 0 or communication.rank() == 2;
  const std::int64_t failures = size > 2 ? 2 : 1;

  tag("fn:ansatz::core::sum_over_ranks") / "several results and a count share one message"_test =
      [&] {
        communication.log->reductions.clear();
        const auto [total, length, average, failed_ranks] =
            core::sum_over_ranks(context, sum, norm, mean, core::local_count(failed));
        static_assert(std::is_same_v<decltype(total), const float>);
        static_assert(std::is_same_v<decltype(failed_ranks), const std::int64_t>);
        expect(that % total == static_cast<float>(2 * count));
        expect(that % length == 6 * count);
        expect(that % average == 2.0);
        expect(that % failed_ranks == failures);
        expect(that % communication.log->reductions == std::vector<std::size_t>{5});
      };

  tag("fn:ansatz::core::LocalRootMeanSquare") / "no values on any rank give 0"_test = [&] {
    const auto [average] =
        core::sum_over_ranks(context, core::LocalRootMeanSquare<double>{{0, 0}});
    expect(that % average == 0.0);
  };

  tag("fn:ansatz::core::start_sum_over_ranks") / "results can be collected later"_test = [&] {
    communication.log->reductions.clear();
    communication.log->waited_for = 0;
    auto first = core::start_sum_over_ranks(context, sum, core::local_count(failed));
    auto second = core::start_sum_over_ranks(context, norm);
    expect(that % communication.log->reductions == std::vector<std::size_t>{2, 1});
    // Solvers keep it in a member, so MPI must not write to where it was before.
    std::optional kept(std::move(first));
    expect(that % std::get<0>(second.wait()) == 6 * count);
    const auto [total, failed_ranks] = kept->wait();
    expect(that % total == static_cast<float>(2 * count));
    expect(that % failed_ranks == failures);
    expect(that % std::get<0>(kept->wait()) == total) << "asking again gives the same";
    expect(that % communication.log->waited_for == 0);
  };

  tag("fn:ansatz::core::start_sum_over_ranks") / "results that nobody collects do no harm"_test =
      [&] {
        { const auto dropped = core::start_sum_over_ranks(context, sum, norm); }
        expect(that % std::get<0>(core::sum_over_ranks(context, sum)) ==
               static_cast<float>(2 * count));
      };
};
}  // namespace

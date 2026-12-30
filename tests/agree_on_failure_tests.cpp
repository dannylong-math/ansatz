#include <boost/ut.hpp>
#include <ansatz/core/agree_on_failure.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/result.hpp>

#include <cstdint>
#include <source_location>
#include <string>
#include <string_view>

namespace solver {
// Codes that need all bits, as a library may choose any.
enum class [[nodiscard]] Error : std::int32_t { lowest = -2'147'483'647 - 1, minus_one = -1, one = 1 };
static std::string_view to_string(Error error) { return error == Error::one ? "one" : "negative"; }
}  // namespace solver

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
using core::EvaluationError;

const suite<"agree on failure"> agree_on_failure_suite = [] {
  const core::Context context{core::backend::Serial(), core::comm::Mpi()};
  const int rank = context.communication().rank();
  const int size = context.communication().size();

  tag("fn:ansatz::core::agree_on_failure") / "keeps the value of each rank if none failed"_test = [&] {
    const auto result = core::agree_on_failure(context, core::Result<int, EvaluationError>(rank));
    expect(static_cast<bool>(result)) << fatal;
    expect(that % result.value() == rank);
  };

  tag("fn:ansatz::core::agree_on_failure") / "all ranks fail if one did"_test = [&] {
    for (int failing = 0; failing < size; ++failing) {
      const auto compute = [&]() -> core::Result<int, EvaluationError> {
        if (rank == failing) return core::recoverable(EvaluationError::inner_solve_failed, "no root");
        return 1;
      };
      const auto line = static_cast<int>(std::source_location::current().line()) + 1;
      const auto result = core::agree_on_failure(context, compute());
      expect(not result) << fatal;
      expect(result.error().error_code == EvaluationError::inner_solve_failed);
      if (rank == failing) {
        expect(that % result.error().message == "no root"sv);
      } else {
        expect(that % result.error().message ==
               "inner_solve_failed on rank " + std::to_string(failing));
        expect(that % static_cast<int>(result.error().where.line()) == line);
      }
    }
  };

  tag("fn:ansatz::core::agree_on_failure") / "the first failing rank decides"_test = [&] {
    // Every rank but the first fails, or the only one.
    const int first = size > 1 ? 1 : 0;
    for (const solver::Error code : {solver::Error::lowest, solver::Error::minus_one}) {
      const auto compute = [&]() -> core::Result<void, solver::Error> {
        if (rank < first) return core::ok();
        return core::recoverable(rank == first ? code : solver::Error::one, "mine");
      };
      const auto result = core::agree_on_failure(context, compute());
      expect(not result) << fatal;
      expect(result.error().error_code == code);
      const std::string other = "negative on rank " + std::to_string(first);
      expect(that % result.error().message == (rank == first ? "mine" : other));
    }
  };
};
}  // namespace

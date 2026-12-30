// The code with MPI shown in website/src/content/docs/guides/core.mdx, between the markers
// //! [tag].

#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/mpi.hpp>

#include <string_view>

namespace core = ansatz::core;

//! [sum]
#include <ansatz/core/result.hpp>

#include <array>

// Adds the masses that the ranks computed, unless the computation failed on one of them.
template <class Context>
core::Result<double, core::EvaluationError> total_mass(const Context& context, double mass,
                                                       bool failed) {
  std::array numbers{mass, failed ? 1.0 : 0.0};
  context.communication().sum(numbers);
  if (numbers[1] > 0) {
    return core::recoverable(core::EvaluationError::other, "no mass on some ranks");
  }
  return numbers[0];
}
//! [sum]

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;

const suite<"core guide with MPI"> core_mpi_guide_suite = [] {
  tag("fn:ansatz::core::comm::Mpi") / "all ranks get the sum, or learn of a failure"_test = [] {
    //! [mpi-context]
    const core::Context context{core::backend::Serial(), core::comm::Mpi()};
    //! [mpi-context]
    const int size = context.communication().size();
    const auto good = total_mass(context, 0.5, false);
    expect(static_cast<bool>(good)) << fatal;
    expect(that % good.value() == 0.5 * size);
    const auto bad = total_mass(context, 0.5, context.communication().rank() == 0);
    expect(not bad) << fatal;
    expect(that % bad.error().message == "no mass on some ranks"sv);
  };
};
}  // namespace

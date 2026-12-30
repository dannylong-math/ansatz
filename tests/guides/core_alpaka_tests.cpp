// The code with alpaka shown in website/src/content/docs/guides/core.mdx, between the markers
// //! [tag].

#include <boost/ut.hpp>

#include "core_loop.hpp"

#include <vector>
//! [alpaka]
#include <ansatz/core/alpaka.hpp>

void double_with_alpaka(std::vector<double>& numbers) {
  const ansatz::core::Context context{ansatz::core::backend::Alpaka()};
  double_all(context, numbers);
}
//! [alpaka]

namespace {
using namespace boost::ut;

const suite<"core guide with alpaka"> core_alpaka_guide_suite = [] {
  tag("fn:ansatz::core::backend::Alpaka") / "the same loop runs on alpaka"_test = [] {
    std::vector numbers{1.0, 2.0, 3.0};
    double_with_alpaka(numbers);
    expect(that % numbers == std::vector{2.0, 4.0, 6.0});
  };
};
}  // namespace

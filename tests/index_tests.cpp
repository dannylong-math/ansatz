#include <boost/ut.hpp>
#include <ansatz/core/index.hpp>

#include <limits>
#include <tuple>

namespace {
using namespace boost::ut;
using ansatz::core::GlobalIndex;
using ansatz::core::LocalIndex;

// The sizes are build settings, so these hold for every choice of them. The tests named
// index_sizes_* check the settings themselves.
const suite<"index"> index_suite = [] {
  tag("fn:ansatz::core::GlobalIndex") / "holds every local index"_test = [] {
    const GlobalIndex largest = std::numeric_limits<LocalIndex>::max();
    const GlobalIndex smallest = std::numeric_limits<LocalIndex>::min();
    expect(that % static_cast<LocalIndex>(largest) == std::numeric_limits<LocalIndex>::max());
    expect(that % static_cast<LocalIndex>(smallest) == std::numeric_limits<LocalIndex>::min());
  };

  tag("fn:ansatz::core::GlobalIndex") / tag("fn:ansatz::core::LocalIndex") /
      "differences can be negative"_test = []<class Index>() {
    const Index first = 2;
    const Index second = 5;
    expect(that % (first - second) == -3);
  } | std::tuple<GlobalIndex, LocalIndex>{};
};
}  // namespace

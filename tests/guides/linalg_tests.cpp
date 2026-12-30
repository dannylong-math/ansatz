// The code shown in website/src/content/docs/guides/linalg.mdx, between the markers //! [tag].

#include <boost/ut.hpp>

#include "../vector_archetypes.hpp"

#include <algorithm>
#include <cstdio>
#include <span>
#include <string>
#include <utility>
//! [client]
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/vector.hpp>

#include <vector>

namespace core = ansatz::core;
namespace linalg = ansatz::linalg;

// Needs one work vector for each stage of a time step.
class Stepper {
public:
  Stepper(int stages, linalg::Layout<> layout) : stages_(stages), layout_(std::move(layout)) {}

  void create_storage(core::MemoryRegistry<>& /*registry*/) {
    for (int i = 0; i < stages_; ++i) {
      work_.push_back(layout_.create_vector<double>(core::Lifetime::scratch));
    }
  }

private:
  int stages_;
  linalg::Layout<> layout_;
  std::vector<linalg::Vector<double>> work_;
};
//! [client]

//! [algebra]
// Continues a series of solutions in a straight line. Returns the distance to the last one.
template <core::Vector V>
typename V::value_type extrapolate(const V& before_last, const V& last, V& next) {
  next = last - before_last;
  const auto distance = next.norm();
  next += last;
  return distance;
}
//! [algebra]

namespace {
using namespace boost::ut;

const suite<"linalg guide"> linalg_guide_suite = [] {
  tag("fn:ansatz::core::MemoryRegistry") / "all memory comes from one place"_test = [] {
    //! [allocate]
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 100'000, .components = 5}));

    auto u = layout.create_vector<double>(core::Lifetime::persistent);
    Stepper stepper(3, layout);
    registry.connect(stepper, "stepper");

    const core::MemoryReport report = registry.allocate();
    std::puts(to_string(report).c_str());

    for (double& value : u.owned_values()) value = 1.0;
    //! [allocate]
    expect(that % to_string(report) ==
           std::string{"22.9 MiB in total\n"
                       "  (no client): 4.6 MiB persistent, 0.0 MiB scratch, arrays: 1\n"
                       "  stepper: 0.0 MiB persistent, 13.7 MiB scratch, arrays: 3\n"
                       "  spare arrays for changes of size: 4.6 MiB"});
    expect(that % u.values().back() == 1.0);
  };

  tag("fn:ansatz::linalg::Vector") / "a solution is extrapolated"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 4}));
    auto before_last = layout.create_vector<double>(core::Lifetime::persistent);
    auto last = layout.create_vector<double>(core::Lifetime::persistent);
    auto next = layout.create_vector<double>(core::Lifetime::persistent);
    registry.allocate();
    for (double& value : before_last.owned_values()) value = 1.0;
    for (double& value : last.owned_values()) value = 3.0;
    expect(that % extrapolate(before_last, last, next) == 4.0) << "2 in each of 4 values";
    expect(that % next.values()[3] == 5.0);

    const archetype::Vector a({1, 1, 1, 1});  // of another type
    const archetype::Vector b({3, 3, 3, 3});
    archetype::Vector c({0, 0, 0, 0});
    expect(that % extrapolate(a, b, c) == 4.0);
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "the size can change during a run"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 10}));
    auto u = layout.create_vector<double>(core::Lifetime::persistent);
    registry.allocate();
    for (double& value : u.owned_values()) value = 1.0;
    //! [resize]
    // One cell is added at the end, with the value of its neighbor.
    const auto transfer = []<class T>(std::span<const T> from, std::span<T> to) {
      std::ranges::copy(from, to.begin());
      to.back() = from.back();
    };
    registry.resize(layout, {.owned = layout.shape().owned + 1}, transfer);
    //! [resize]
    expect(that % u.owned_values().size() == 11U);
    expect(that % u.owned_values().back() == 1.0);
  };
};
}  // namespace

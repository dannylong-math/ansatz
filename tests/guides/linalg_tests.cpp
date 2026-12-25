// The code shown in website/src/content/docs/guides/linalg.mdx, between the markers //! [tag].

#include <boost/ut.hpp>

#include <cstdio>
#include <string>
#include <utility>
//! [client]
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
           std::string{"15.3 MiB in total\n"
                       "  (no client): 3.8 MiB persistent, 0.0 MiB scratch, arrays: 1\n"
                       "  stepper: 0.0 MiB persistent, 11.4 MiB scratch, arrays: 3"});
    expect(that % u.values().back() == 1.0);
  };
};
}  // namespace

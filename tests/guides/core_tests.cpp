// The code shown in website/src/content/docs/guides/core.mdx, between the markers //! [tag].

#include <boost/ut.hpp>
//! [index-types]
#include <ansatz/core/index.hpp>

#include <cstddef>
#include <vector>

using ansatz::core::GlobalIndex;
using ansatz::core::LocalIndex;

// Translates what this rank calls 0, 1, 2, ... to numbers that are unique across all ranks.
GlobalIndex to_global(const std::vector<GlobalIndex>& index_map, LocalIndex local) {
  return index_map[static_cast<std::size_t>(local)];
}
//! [index-types]

namespace {
using namespace boost::ut;

const suite<"core guide"> core_guide_suite = [] {
  tag("fn:ansatz::core::GlobalIndex") / tag("fn:ansatz::core::LocalIndex") /
      "an index map translates local indices to global ones"_test = [] {
    const std::vector<GlobalIndex> index_map{40, 41, 7};
    expect(that % to_global(index_map, 0) == 40);
    expect(that % to_global(index_map, 2) == 7);
  };
};
}  // namespace

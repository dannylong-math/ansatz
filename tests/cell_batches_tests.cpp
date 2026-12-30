#include <boost/ut.hpp>
#include <ansatz/core/cell_batches.hpp>

#include "child_process.hpp"

#include <limits>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::CellBatches;
using core::LocalIndex;

static_assert(core::CellBatchList<CellBatches<4>>);
static_assert(core::CellBatch<CellBatches<4>::Batch>);
static_assert(not core::CellBatchList<int>);

const suite<"cell_batches"> cell_batches_suite = [] {
  tag("fn:ansatz::core::CellBatches") / "has as many batches as the cells need"_test = [] {
    expect(that % CellBatches<4>({.begin = 0, .end = 0}).size() == 0);
    expect(that % CellBatches<4>({.begin = 0, .end = 1}).size() == 1);
    expect(that % CellBatches<4>({.begin = 2, .end = 10}).size() == 2);
    expect(that % CellBatches<4>({.begin = 0, .end = 9}).size() == 3);
    expect(that % CellBatches<1>({.begin = 0, .end = 9}).size() == 9);
  };

  tag("fn:ansatz::core::CellBatches") / "covers a range up to the largest index"_test = [] {
    constexpr LocalIndex max = std::numeric_limits<LocalIndex>::max();
    const CellBatches<4> batches({.begin = max - 6, .end = max});
    expect(that % batches.size() == 2);
    expect(that % batches[0].size() == 4);
    expect(that % batches[0][3] == max - 3);
    expect(that % batches[1].size() == 2);
    expect(that % batches[1][0] == max - 2);
    expect(that % batches[1][1] == max - 1);
    expect(that % batches[1][3] == max - 1) << "a lane without a cell repeats the last one";
  };

  tag("fn:ansatz::core::CellBatches") / "wrong arguments are caught"_test = [] {
    expect_asserts("cells.begin <= cells.end", [] { const CellBatches<4> batches({.begin = 3, .end = 0}); });
    expect_asserts("batch >= 0 && batch < size()", [] {
      const auto batch = CellBatches<4>({.begin = 0, .end = 4})[1];
      static_cast<void>(batch.size());
    });
  };
};
}  // namespace

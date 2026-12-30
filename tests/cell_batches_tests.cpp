#include <boost/ut.hpp>
#include <ansatz/core/cell_batches.hpp>

#include "child_process.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <span>
#include <string>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::CellBatches;
using core::ListedCellBatches;
using core::LocalIndex;

static_assert(core::CellBatchList<CellBatches<4>>);
static_assert(core::CellBatch<CellBatches<4>::Batch>);
static_assert(not core::CellBatchList<int>);

static_assert(core::CellBatch<ListedCellBatches<4>::Batch>);
static_assert(core::InteriorFirstBatchList<ListedCellBatches<4>>);
static_assert(not core::InteriorFirstBatchList<CellBatches<4>>);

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

  tag("fn:ansatz::core::ListedCellBatches") / "takes the cells in the order of the list"_test = [] {
    constexpr std::array<LocalIndex, 6> cells{7, 3, 4, 0, 9, 1};
    const ListedCellBatches<4> batches(cells, 0);
    expect(that % batches.size() == 2) << fatal;
    expect(that % batches[0].size() == 4);
    expect(that % batches[0][0] == 7);
    expect(that % batches[0][3] == 0);
    expect(that % batches[1].size() == 2);
    expect(that % batches[1][0] == 9);
    expect(that % batches[1][1] == 1);
    expect(that % batches[1][3] == 1) << "a lane without a cell repeats the last one";
    expect(that % ListedCellBatches<4>({}, 0).size() == 0);
  };

  tag("fn:ansatz::core::ListedCellBatches") / "a batch is interior if all of its cells are"_test = [] {
    struct Case {
      std::size_t cells;
      LocalIndex interior_cells;
      LocalIndex want;
    };
    constexpr std::array cases{Case{0, 0, 0}, Case{10, 0, 0}, Case{10, 3, 0},  Case{10, 4, 1},
                               Case{10, 7, 1}, Case{10, 9, 2}, Case{10, 10, 3}, Case{8, 8, 2}};
    constexpr std::array<LocalIndex, 10> list{};
    for (const auto& [cells, interior_cells, want] : cases) {
      const ListedCellBatches<4> batches(std::span(list).first(cells), interior_cells);
      expect(that % batches.interior_size() == want) << interior_cells << "of" << cells;
    }
  };

  tag("fn:ansatz::core::ListedCellBatches") / "wrong arguments for a list are caught"_test = [] {
    static constexpr std::array<LocalIndex, 4> cells{0, 1, 2, 3};
    const std::string message = "interior_cells >= 0";
    expect_asserts(message, [] { const ListedCellBatches<4> batches(cells, 5); });
    expect_asserts(message, [] { const ListedCellBatches<4> batches(cells, -1); });
    expect_asserts("batch >= 0 && batch < size()", [] {
      static_cast<void>(ListedCellBatches<4>(cells, 0)[1].size());
    });
  };
};
}  // namespace

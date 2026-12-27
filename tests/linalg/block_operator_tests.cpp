#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/block_operator.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/composed_operators.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../child_process.hpp"
#include "block_problems.hpp"
#include "krylov_problems.hpp"

#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::Lifetime;
using linalg::BlockRow;
using linalg::ZeroBlock;
using Vector = linalg::Vector<double>;
using BlockVector = linalg::BlockVector<Vector>;

// Vectors with a block of 2 values and one of 3.
struct Blocks {
  core::Context<> context;
  core::MemoryRegistry<> registry{context};
  linalg::Layout<> two{registry.create_layout({.owned = 2})};
  linalg::Layout<> three{registry.create_layout({.owned = 3})};
  linalg::BlockLayout<linalg::Layout<>> layout{std::vector{two, three}};
  BlockVector x = layout.create_vector<double>(Lifetime::persistent);
  BlockVector y = layout.create_vector<double>(Lifetime::persistent);

  Blocks() {
    registry.allocate();
    set_numbers(x, std::vector<double>{1, 10, 100, 1000, 10000});
    set_numbers(y, std::vector<double>{7, 7, 7, 7, 7});  // must not matter
  }
};

// The parts of a matrix with 5 rows and columns, and all of it. Digits show where a number is from.
Matrix upper_left() { return {{{1, 2}, {3, 4}}}; }
Matrix upper_right() { return {{{5, 6, 7}, {8, 9, 1}}}; }
Matrix lower_left() { return {{{2, 3}, {4, 5}, {6, 7}}}; }
Matrix lower_right() { return {{{8, 9, 1}, {2, 3, 4}, {5, 6, 7}}}; }
Matrix whole() {
  return {{{1, 2, 5, 6, 7}, {3, 4, 8, 9, 1}, {2, 3, 8, 9, 1}, {4, 5, 2, 3, 4}, {6, 7, 5, 6, 7}}};
}

// Fails, but counts how often it is applied.
struct Failing {
  std::string message;
  int applications = 0;
  template <class V>
  Evaluation apply(const V& /*x*/, V& y) {
    ++applications;
    y.zero();
    return core::recoverable(core::EvaluationError::invalid_state, message);
  }
};

template <class A>
concept HasAfterResize = requires(A& a) { a.after_resize(); };
static_assert(HasAfterResize<linalg::BlockOperator<Vector, BlockRow<Matrix, CountsResizes>>>);
static_assert(not HasAfterResize<linalg::BlockOperator<Vector, BlockRow<Matrix, CountsResizes&>>>);

const suite<"block operator"> block_operator_suite = [] {
  tag("fn:ansatz::linalg::BlockOperator::apply") / "is the matrix that consists of the blocks"_test = [] {
    Blocks v;
    Matrix a = upper_left();
    linalg::BlockOperator grid(v.layout, BlockRow(a, upper_right()), BlockRow(lower_left(), lower_right()));
    v.registry.connect(grid);
    expect(bool(grid.apply(v.x, v.y)));
    expect(that % numbers_of(v.y) == product(whole(), numbers_of(v.x)));
    expect(that % numbers_of(v.y).front() == 76521.0);
    expect(that % a.applications == 1) << "it refers to the matrix instead of a copy";
  };

  tag("fn:ansatz::linalg::ZeroBlock") / "can stand anywhere, also in a whole row"_test = [] {
    Blocks v;
    linalg::BlockOperator lower(v.layout, BlockRow(upper_left(), ZeroBlock()), BlockRow(lower_left(), lower_right()));
    linalg::BlockOperator right(v.layout, BlockRow(ZeroBlock(), upper_right()), BlockRow(ZeroBlock(), ZeroBlock()));
    v.registry.connect(lower);
    v.registry.connect(right);
    expect(bool(lower.apply(v.x, v.y)));
    expect(that % numbers_of(v.y) == std::vector{21.0, 43.0, 19832.0, 43254.0, 76576.0});
    expect(bool(right.apply(v.x, v.y)));
    expect(that % numbers_of(v.y) == std::vector{76500.0, 19800.0, 0.0, 0.0, 0.0});
  };

  tag("fn:ansatz::linalg::BlockOperator::apply") / "a sum can follow a row of the same size without one"_test = [] {
    Blocks v;
    const linalg::BlockLayout twice(v.two, 2);
    auto x = twice.create_vector<double>(Lifetime::scratch);
    auto y = twice.create_vector<double>(Lifetime::scratch);
    linalg::BlockOperator grid(twice, BlockRow(upper_left(), ZeroBlock()), BlockRow(upper_left(), upper_left()));
    v.registry.connect(grid);
    set_numbers(x, std::vector{1.0, 10.0, 100.0, 1000.0});
    expect(bool(grid.apply(x, y)));
    expect(that % numbers_of(y) == std::vector{21.0, 43.0, 2121.0, 4343.0});
  };

  tag("fn:ansatz::linalg::BlockOperator::apply") / "can map to another number of blocks"_test = [] {
    Blocks v;
    const linalg::BlockLayout one(v.three, 1);
    auto y = one.create_vector<double>(Lifetime::scratch);
    linalg::BlockOperator wide(one, BlockRow(lower_left(), lower_right()));
    v.registry.connect(wide);
    expect(bool(wide.apply(v.x, y)));
    expect(that % numbers_of(y) == std::vector{19832.0, 43254.0, 76576.0});
    linalg::BlockOperator tall(v.layout, BlockRow(upper_right()), BlockRow(lower_right()));
    v.registry.connect(tall);
    set_numbers(y, std::vector{1.0, 0.0, 0.0});
    expect(bool(tall.apply(y, v.y)));
    expect(that % numbers_of(v.y) == std::vector{5.0, 8.0, 8.0, 2.0, 5.0});
  };

  tag("fn:ansatz::linalg::BlockOperator::create_storage") / "needs a work vector only for sums"_test = [] {
    Blocks v;
    const linalg::BlockLayout three_equal(v.two, 3);
    const auto arrays_of = [&](auto operator_, const std::string& name) {
      v.registry.connect(operator_, name);
      const auto clients = v.registry.report().clients;
      return clients.back().client == name ? clients.back().arrays : 0;
    };
    const auto a = [] { return upper_left(); };
    expect(that % arrays_of(linalg::BlockOperator(v.layout, BlockRow(a(), ZeroBlock()), BlockRow(ZeroBlock(), a())),
                            "diagonal") == 0U);
    expect(that % arrays_of(linalg::BlockOperator(v.layout, BlockRow(a(), a()), BlockRow(a(), a())), "full") == 2U)
        << "one for each size";
    expect(that % arrays_of(linalg::BlockOperator(three_equal, BlockRow(a(), a()), BlockRow(a(), a()),
                                                  BlockRow(a(), a())), "equal") == 1U);
  };

  tag("fn:ansatz::linalg::BlockOperator") / "temporary parts are owned, connected and told of a resize"_test = [] {
    Blocks v;
    int owned = 0;
    int named = 0;
    CountsResizes part{&named};
    linalg::BlockOperator grid(
        v.layout,
        BlockRow(linalg::SumOperator(CountsResizes{&owned}, part, v.two), ZeroBlock()),
        BlockRow(ZeroBlock(), linalg::ScaledOperator(3, CountsResizes{&owned})));
    v.registry.connect(grid, "grid");
    expect(that % v.registry.report().clients.back().arrays == 1U) << "that of the sum";
    v.registry.resize(v.two, {.owned = 100}, []<class T>(std::span<const T>, std::span<T> to) {
      for (T& value : to) { value = 5; }
    });
    expect(that % owned == 2);
    expect(that % named == 0) << "the program connects it";
    expect(bool(grid.apply(v.x, v.y)));
    expect(that % v.y[0].values()[99] == 10.0);
    expect(that % v.y[1].values()[2] == 30000.0);
  };

  tag("fn:ansatz::linalg::BlockOperator::apply") / "all blocks are applied after a failure"_test = [] {
    Blocks v;
    Failing first{"first"};
    Failing second{"second"};
    Failing third{"third"};
    CountsResizes identity{nullptr};
    linalg::BlockOperator grid(linalg::BlockLayout(v.two, 2), BlockRow(identity, first), BlockRow(second, third));
    v.registry.connect(grid);
    const linalg::BlockLayout layout(v.two, 2);
    const auto x = layout.create_vector<double>(Lifetime::scratch);
    auto y = layout.create_vector<double>(Lifetime::scratch);
    const auto result = grid.apply(x, y);
    expect(not result) << fatal;
    expect(that % result.error().message == std::string("first"));
    expect(that % (first.applications + second.applications + third.applications) == 3);
  };

  tag("fn:ansatz::linalg::BlockOperator") / "says what is wrong"_test = [] {
    Blocks v;
    const auto a = [] { return upper_left(); };
    linalg::BlockOperator unconnected(v.layout, BlockRow(a(), a()), BlockRow(a(), a()));
    expect(throws<core::FatalError>([&] { unconnected.apply(v.x, v.y).ignore(); }));
    expect(throws<core::FatalError>([&] {
      const linalg::BlockOperator too_few_rows(v.layout, BlockRow(a(), a()));
    }));
    expect_asserts("as many blocks as", [a] {
      Blocks w;
      linalg::BlockOperator narrow(w.layout, BlockRow(a()), BlockRow(a()));
      narrow.apply(w.x, w.y).ignore();
    });
  };
};
}  // namespace

#include <boost/ut.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/linalg/block_basis.hpp>
#include <ansatz/linalg/block_operator.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/composed_operators.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/inner_solve.hpp>
#include <ansatz/linalg/kronecker_operator.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/precision_cast.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/nonlin/nonlinear_solver.hpp>

#include "../recording_communication.hpp"
#include "../ways_to_share.hpp"
#include "ring.hpp"
#include "ring_operators.hpp"
#include "ring_pass.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <span>
#include <thread>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace nonlin = ansatz::nonlin;
using core::Lifetime;
using core::Sharing;
using linalg::BlockRow;
using Evaluation = core::Result<void, core::EvaluationError>;
using Serial = core::backend::Serial;
using Recording = RecordingCommunication<core::comm::Mpi>;
using Two = linalg::SmallMatrix<double, 2, 2>;
using BlockVector = linalg::BlockVector<Ring::Vector<double>>;

// How the ranks are divided, and how they exchange ghost values.
struct Case {
  bool some_ranks_empty;
  core::LayoutOptions options;
  int nodes;
};
constexpr std::array cases{Case{false, sends_messages, 1},         Case{true, sends_messages, 1},
                           Case{false, copies_with_barrier, 1},    Case{true, copies_with_barrier, 2},
                           Case{false, copies_with_counters, 1},   Case{true, copies_with_counters, 2},
                           Case{false, in_place_with_barrier, 1},  Case{true, in_place_with_barrier, 2},
                           Case{false, in_place_with_counters, 1}, Case{true, in_place_with_counters, 2}};

// What entry i of a block holds, in both components.
double number(std::size_t block, std::size_t entry) {
  const auto i = static_cast<double>(entry);
  return block == 0 ? i * i : 5 - i;
}
std::vector<double> all_entries(std::size_t block) {
  std::vector<double> x(Ring::entries);
  for (std::size_t i = 0; i < x.size(); ++i) { x[i] = number(block, i); }
  return x;
}

// Two blocks over the entries of a ring.
struct Slab {
  explicit Slab(const Case& setup) : ring(setup.some_ranks_empty, setup.options, setup.nodes) {
    for (std::size_t k = 0; k < 2; ++k) { set(x[k], all_entries(k)); }
  }

  void set(auto& block, const std::vector<double>& numbers) const {
    const std::vector<int> own = ring.owned(ring.rank());
    for (std::size_t i = 0; i < 2 * own.size(); ++i) {
      block.values()[i] = numbers[static_cast<std::size_t>(own[i / 2])];
    }
  }
  // Compares what this rank owns with the numbers of all entries.
  void expect_near(const auto& block, const std::vector<double>& numbers, double tolerance) const {
    const std::vector<int> own = ring.owned(ring.rank());
    for (std::size_t i = 0; i < 2 * own.size(); ++i) {
      expect(approx(block.values()[i], numbers[static_cast<std::size_t>(own[i / 2])], tolerance)) << "i=" << i;
    }
  }
  [[nodiscard]] bool is_last_rank() const { return ring.rank() + 1 == ring.size(); }

  Ring ring;
  linalg::BlockLayout<Ring::Layout> layout{ring.layout(), 2};
  BlockVector x = layout.create_vector<double>(Lifetime::persistent);
  BlockVector y = layout.create_vector<double>(Lifetime::persistent);
};

// a x + b A y for numbers of all entries, where A is the matrix of RingTransport.
std::vector<double> combined(double a, const std::vector<double>& x, double b, const std::vector<double>& y) {
  std::vector<double> sum = ring_transport(y);
  for (std::size_t i = 0; i < sum.size(); ++i) { sum[i] = a * x[i] + b * sum[i]; }
  return sum;
}

// (T x A) u + u^3 = f, with the solution x of a Slab. It can fail on the last rank.
struct Reaction {
  linalg::KroneckerOperator<Two, RingTransport&, Ring::Vector<double>>& a;
  const BlockVector& solution;
  BlockVector right{solution.layout().create_vector<double>(Lifetime::scratch)};
  BlockVector squares{solution.layout().create_vector<double>(Lifetime::scratch)};
  BlockVector cubes{solution.layout().create_vector<double>(Lifetime::scratch)};

  Evaluation left(const BlockVector& u, BlockVector& out) {
    auto result = a.apply(u, out);
    squares.set_product(u, u);
    cubes.set_product(squares, u);
    out += cubes;
    return result;
  }
  Evaluation residual(const BlockVector& u, BlockVector& out) {
    auto result = left(u, out);
    out -= right;
    return result;
  }
  Evaluation jvp_setup(const BlockVector& u) {
    squares.set_product(u, u);
    return core::ok();
  }
  Evaluation jvp(const BlockVector& /*u*/, const BlockVector& v, BlockVector& out) {
    auto result = a.apply(v, out);
    cubes.set_product(squares, v);
    out += 3 * cubes;
    return result;
  }
};

const suite<"blocks on several ranks"> block_ranks_suite = [] {
  tag("fn:ansatz::linalg::BlockVector::dot") / "one message covers all blocks and ranks"_test = [] {
    const core::Context context{Serial(), Recording()};
    core::MemoryRegistry registry(context);
    const int rank = context.communication().rank();
    const int size = context.communication().size();
    // Rank 1 has no entries. All others have one in the first block, and two in the second.
    const linalg::BlockLayout layout(
        std::vector{linalg::Layout(registry.create_layout({.owned = rank == 1 ? 0 : 1, .ghost = 1})),
                    linalg::Layout(registry.create_layout({.owned = rank == 1 ? 0 : 2}))});
    auto x = layout.create_vector<double>(Lifetime::scratch);
    auto w = layout.create_vector<double>(Lifetime::scratch);
    linalg::BlockBasis basis = layout.create_basis<float>(3);
    registry.allocate();
    std::ranges::fill(x[0].values(), 3);
    std::ranges::fill(x[1].values(), -rank - 1);
    std::ranges::fill(w[0].values(), 1);
    std::ranges::fill(w[1].values(), 2);
    basis.set(2, 2, x);
    double squares = 0;
    double weighted = 0;
    int ranks = 0;
    for (int other = 0; other < size; ++other) {
      if (other == 1) { continue; }
      ++ranks;
      squares += 9 + 2 * (other + 1) * (other + 1);
      weighted += 9 + 8 * (other + 1) * (other + 1);
    }
    auto& reductions = context.communication().log->reductions;
    reductions.clear();
    expect(that % x.dot(x) == squares);
    expect(that % x.norm() == std::sqrt(squares));
    expect(that % x.wrms_norm(w) == std::sqrt(weighted / (3 * ranks)));
    expect(that % x.max_norm() == std::max(3.0, size == 2 ? 1.0 : static_cast<double>(size)));
    expect(that % x.weighted_max_norm(w) == std::max(3.0, size == 2 ? 2.0 : 2.0 * size));
    expect(that % reductions.size() == 5U) << "one for each";
    std::array products{-1.0, -1.0, -1.0};
    basis.multi_dot(x, products);
    expect(that % products == std::array{0.0, 0.0, 2 * squares});
    expect(that % reductions.size() == 6U);
  };

  tag("fn:ansatz::linalg::BlockVector::refresh_ghosts") / tag("fn:ansatz::linalg::BlockVector::combine_ghosts") /
      "every block has ghost values of its own"_test = [] {
    for (const Case& setup : cases) {
      Slab v(setup);
      linalg::BlockBasis basis = v.layout.create_basis<float>(2);
      basis.set(1, 2, v.x);
      v.x.refresh_ghosts();
      basis[1].refresh_ghosts();
      const std::vector<int> ghosts = v.ring.ghosts(v.ring.rank());
      const std::size_t owned = v.x[0].owned_values().size();
      for (std::size_t k = 0; k < 2; ++k) {
        for (std::size_t i = 0; i < ghosts.size(); ++i) {
          const double expected = number(k, static_cast<std::size_t>(ghosts[i]));
          expect(that % v.x[k].values()[owned + 2 * i] == expected) << "k=" << k << "i=" << i;
          expect(that % basis[1][k].values()[owned + 2 * i] == static_cast<float>(2 * expected));
        }
      }
      // Each ghost adds 1 in the first block and 10 in the second, so an entry gains that for each
      // rank that has it as a ghost.
      std::vector<double> gains(Ring::entries);
      for (int other = 0; other < v.ring.size(); ++other) {
        for (const int ghost : v.ring.ghosts(other)) { gains[static_cast<std::size_t>(ghost)] += 1; }
      }
      v.y.zero();
      std::ranges::fill(v.y[0].values().subspan(owned), 1);
      std::ranges::fill(v.y[1].values().subspan(owned), 10);
      v.y.combine_ghosts(core::Combine::add);
      v.expect_near(v.y[0], gains, 1e-15);
      for (double& gain : gains) { gain *= 10; }
      v.expect_near(v.y[1], gains, 1e-15);
    }
  };

  tag("fn:ansatz::linalg::BlockVector") / tag("fn:ansatz::core::run_pass") /
      "blocks can change as soon as a pass has read them"_test = [] {
    for (const Case& setup : cases) {
      Slab v(setup);
      const RingCells cells(v.ring);
      LocalResults out(v.ring);
      const std::vector<int> own = v.ring.owned(v.ring.rank());
      // The last rank is slow, so it may still read the blocks in place when others are done.
      const auto slowly = [&] {
        if (v.is_last_rank()) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
      };
      for (const double factor : {1.0, 2.0, 4.0}) {
        expect(bool(cells.combine_two(v.x[0], v.x[1], out, slowly)));
        v.x *= 2;
        for (std::size_t i = 0; i < out.numbers.size(); ++i) {
          const int entry = own[i / 2];
          const auto before = static_cast<std::size_t>((entry + Ring::entries - 1) % Ring::entries);
          const auto behind = static_cast<std::size_t>((entry + 1) % Ring::entries);
          expect(that % out.numbers[i] == factor * (number(0, before) + 100 * number(1, behind)));
        }
      }
    }
  };

  tag("fn:ansatz::linalg::KroneckerOperator::apply") / tag("fn:ansatz::linalg::BlockOperator::apply") /
      "each block gets the ghost values that it needs"_test = [] {
    for (const Case& setup : cases) {
      Slab v(setup);
      RingTransport a(v.ring);
      const std::vector<double> x0 = all_entries(0);
      const std::vector<double> x1 = all_entries(1);
      const std::vector<double> none(Ring::entries);
      linalg::KroneckerOperator kronecker(Two({{2, 1}, {0, 1}}), a, v.ring.layout());
      v.ring.connect(kronecker);
      expect(bool(kronecker.apply(v.x, v.y)));
      std::vector<double> sum(Ring::entries);
      for (std::size_t i = 0; i < sum.size(); ++i) { sum[i] = 2 * x0[i] + x1[i]; }
      v.expect_near(v.y[0], ring_transport(sum), 1e-12);
      v.expect_near(v.y[1], ring_transport(x1), 1e-12);

      linalg::BlockOperator grid(v.layout, BlockRow(linalg::IdentityOperator(), linalg::ScaledOperator(3, a)),
                                 BlockRow(a, linalg::ZeroBlock()));
      v.ring.connect(grid);
      expect(bool(grid.apply(v.x, v.y)));
      v.expect_near(v.y[0], combined(1, x0, 3, x1), 1e-12);
      v.expect_near(v.y[1], combined(0, none, 1, x0), 1e-12);
    }
  };

  tag("fn:ansatz::linalg::KroneckerOperator::apply") / tag("fn:ansatz::linalg::BlockOperator::apply") /
      "a rank goes on after a failure, and only it reports one"_test = [](int failing) {
    Slab v(cases[0]);
    const auto expect_in_step = [&](auto& product, RingTransport& a, int applications) {
      v.ring.connect(product);
      expect(that % bool(product.apply(v.x, v.y)) == not v.is_last_rank());
      expect(that % a.applications == applications) << "the other ranks wait for the messages of each";
      expect(bool(product.apply(v.x, v.y))) << "the ranks are still in step";
    };
    RingTransport a(v.ring, failing);
    linalg::KroneckerOperator kronecker(Two({{2, 1}, {0, 1}}), a, v.ring.layout());
    expect_in_step(kronecker, a, 2);
    RingTransport b(v.ring, failing);
    linalg::BlockOperator grid(v.layout, BlockRow(b, b), BlockRow(b, b));
    expect_in_step(grid, b, 4);
  } | std::vector{1, 2};

  tag("fn:ansatz::linalg::Gmres::solve") / tag("fn:ansatz::linalg::PrecisionCast::apply") /
      tag("fn:ansatz::linalg::BlockVector") / "a system of blocks is solved"_test = [] {
    std::vector<double> first;  // what this rank got in the first of two cases that must not differ
    for (const Case& setup : cases) {
      Slab v(setup);
      RingTransport a(v.ring);
      // T x I + I x A
      linalg::SumOperator system(
          linalg::KroneckerOperator(Two({{3, 1}, {-1, 2}}), linalg::IdentityOperator(), v.ring.layout()),
          linalg::KroneckerOperator(Two({{1, 0}, {0, 1}}), a, v.ring.layout()), v.layout);
      linalg::SumOperator<linalg::KroneckerOperator<Two, linalg::IdentityOperator, Ring::Vector<float>>,
                          linalg::KroneckerOperator<Two, RingTransport&, Ring::Vector<float>>,
                          linalg::BlockVector<Ring::Vector<float>>>
          single({Two({{3, 1}, {-1, 2}}), linalg::IdentityOperator(), v.ring.layout()},
                 {Two({{1, 0}, {0, 1}}), a, v.ring.layout()}, v.layout);
      linalg::Gmres outer({}, v.layout);
      linalg::Gmres<linalg::BlockVector<Ring::Vector<float>>> inner({.start_from_zero = true}, v.layout);
      linalg::PrecisionCast preconditioner(linalg::InnerSolve({.relative_tolerance = 1e-3}, inner, single), v.layout);
      v.ring.connect(system);
      v.ring.connect(single);
      v.ring.connect(outer);
      v.ring.connect(inner);
      v.ring.connect(preconditioner);
      auto b = v.layout.create_vector<double>(Lifetime::persistent);
      expect(bool(system.apply(v.x, b)));
      expect(bool(outer.solve(system, preconditioner, b, v.y, 1e-11)));
      expect(that % outer.last_statistics().step <= 6) << "each step gains a factor of about 1000";
      for (std::size_t k = 0; k < 2; ++k) { v.expect_near(v.y[k], all_entries(k), 1e-10); }

      std::vector<double> numbers;
      for (const auto& block : v.y.blocks()) { numbers.append_range(block.owned_values()); }
      if (setup.some_ranks_empty) { continue; }
      if (first.empty()) { first = numbers; }
      expect(numbers == first) << "messages and shared memory give the same bits";
    }
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / tag("fn:ansatz::linalg::BlockVector") /
      "all ranks solve a nonlinear system, or fail together"_test = [](int failing) {
    Slab v(cases[0]);
    for (auto& block : v.x.blocks()) { block *= 0.1; }
    RingTransport exact(v.ring);
    RingTransport a(v.ring, failing);
    const Two t({{2, 1}, {-1, 2}});
    linalg::KroneckerOperator<Two, RingTransport&, Ring::Vector<double>> reference(t, exact, v.ring.layout());
    linalg::KroneckerOperator<Two, RingTransport&, Ring::Vector<double>> product(t, a, v.ring.layout());
    v.ring.connect(reference);
    v.ring.connect(product);
    Reaction equation{.a = reference, .solution = v.x};
    Reaction tested{.a = product, .solution = v.x};
    expect(bool(equation.left(v.x, tested.right)));
    linalg::Gmres gmres({.start_from_zero = true}, v.layout);
    // The default is too short from a guess of 0.
    nonlin::NewtonSolver solver({.residual_tolerance = 1e-10, .max_step_length = 1e3}, v.layout);
    solver.add_linear_solver(gmres);
    v.ring.connect(gmres);
    v.ring.connect(solver);
    const auto result = solver.solve(tested, v.y);
    expect(that % bool(result) == (failing == 0));
    if (not result) {
      expect(result.error().error_code == nonlin::SolveError::evaluation_failed);
      v.y.zero();
      expect(bool(solver.solve(tested, v.y))) << "the ranks are still in step";
    }
    v.y -= v.x;
    expect(that % v.y.max_norm() < 1e-9);
  } | std::vector{0, 2, 7};

  tag("fn:ansatz::linalg::BlockVector") / "blocks in shared memory can change their size"_test = [] {
    const core::Context context{Serial(), core::comm::Mpi()};
    core::MemoryRegistry registry(context);
    const int rank = context.communication().rank();
    const linalg::Layout one(registry.create_layout({.owned = 2 + rank}, {.sharing = Sharing::shared_copy}));
    const linalg::BlockLayout layout(one, 3);
    auto u = layout.create_vector<double>(Lifetime::persistent);
    linalg::BlockBasis basis = layout.create_basis<double>(2);
    registry.allocate();
    for (auto& block : u.blocks()) { std::ranges::fill(block.values(), 1); }
    registry.resize(one, {.owned = 5000}, []<class T>(std::span<const T> from, std::span<T> to) {
      std::ranges::fill(to, 2 * from.front());
    });
    const double values = 15000.0 * context.communication().size();
    expect(that % u.dot(u) == 4 * values);
    basis.set(1, 0.5, u);
    std::array products{0.0, 0.0};
    basis.multi_dot(u, products);
    expect(that % products[1] == 2 * values);
  };
};
}  // namespace

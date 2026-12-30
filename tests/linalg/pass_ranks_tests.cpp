#include <boost/ut.hpp>
#include <ansatz/core/agree_on_failure.hpp>
#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/core/sum_over_ranks.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>

#include "../child_process.hpp"
#include "../pass_checks.hpp"
#include "../pretended_nodes.hpp"
#include "../recording_communication.hpp"
#include "../tested_backend.hpp"
#include "../ways_to_share.hpp"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::Combine;
using core::EvaluationError;
using core::backend::Serial;
using core::comm::Mpi;
using core::comm::Single;

using Box = std::array<core::GlobalIndex, 2>;
// With the second one, some of 3 or 4 ranks have no cells.
constexpr Box large{7, 5};
constexpr Box tiny{2, 1};

// The first of the two values at each node.
template <class Nodes>
struct FirstValue {
  static constexpr int size = 1;
  Nodes nodes;
  core::LocalIndex operator()(core::LocalIndex cell, int i) const { return 2 * nodes(cell, i); }
};

// Which cells a rank computes.
enum class Cells { all, interior, others };

// A periodic box of square cells. The node at the lower corner of a cell has the number of the cell.
template <core::Communication C, core::Backend B = TestedBackend>
class Grid {
 public:
  template <class T>
  using Vector = linalg::Vector<T, B, C>;

  explicit Grid(const Box& cells, const core::LayoutOptions& options = {}, C communication = C())
      : context_(B(), std::move(communication)),
        mesh_(context_.communication(), {.cells = cells}),
        nodes_(registry_.create_layout(shape(2), options), neighbors()),
        cells_(registry_.create_layout(shape(1), options), neighbors()) {
    registry_.allocate();
    for (core::LocalIndex cell = 0; cell < mesh_.owned_cells().end; ++cell) {
      for (const int y : {0, 1}) {
        for (const int x : {0, 1}) {
          const core::LocalIndex node = mesh_.neighbor(cell, {x, y});
          corners_.push_back(2 * node);
          corners_.push_back((2 * node) + 1);
        }
      }
      before_.push_back(mesh_.neighbor(cell, {-1, -1}));
    }
    const core::LocalIndex owned = mesh_.owned_cells().end;
    const auto is_interior = [&](core::LocalIndex cell) {
      return before()(cell, 0) < owned and
             std::ranges::all_of(std::views::iota(0, 8),
                                 [&](int i) { return corners()(cell, i) < 2 * owned; });
    };
    for (core::LocalIndex cell = 0; cell < owned; ++cell) { interior_first_.push_back(cell); }
    const auto rest = std::ranges::stable_partition(interior_first_, is_interior);
    interior_cells_ = owned - static_cast<core::LocalIndex>(rest.size());
  }

  [[nodiscard]] const core::Context<B, C>& context() const { return context_; }
  template <int Lanes = 4>
  [[nodiscard]] core::CellBatches<Lanes> batches() const {
    return core::CellBatches<Lanes>(mesh_.owned_cells());
  }
  // The same cells, but first those that read no ghosts through corners() and before().
  template <int Lanes = 4>
  [[nodiscard]] core::ListedCellBatches<Lanes> interior_first(Cells which = Cells::all) const {
    const std::span<const core::LocalIndex> all = interior_first_;
    const auto interior = static_cast<std::size_t>(interior_cells_);
    if (which == Cells::interior) { return {all.first(interior), interior_cells_}; }
    if (which == Cells::others) { return {all.subspan(interior), 0}; }
    return {all, interior_cells_};
  }
  [[nodiscard]] core::LocalIndex owned_cells() const { return mesh_.owned_cells().end; }
  [[nodiscard]] std::vector<int> neighbor_ranks() const {
    std::vector<int> ranks;
    for (const auto& neighbor : mesh_.neighbor_ranks()) { ranks.push_back(neighbor.rank); }
    return ranks;
  }
  // Two values at each of the four corners of a cell.
  [[nodiscard]] Table<8> corners() const { return {corners_.data()}; }
  // The cell diagonally below, or its node.
  [[nodiscard]] Table<1> before() const { return {before_.data()}; }

  // Two values for each node, from the global number of the value. Ghosts get a wrong value.
  template <class Values>
  [[nodiscard]] Vector<double> on_nodes(const Values& values) const {
    return create<double>(nodes_, values);
  }
  // One value for each cell.
  template <class Values>
  [[nodiscard]] Vector<float> on_cells(const Values& values) const {
    return create<float>(cells_, values);
  }

  // The values of all ranks, in the order of their global numbers.
  [[nodiscard]] std::vector<double> collect(const Vector<double>& v) const {
    const Box& cells = mesh_.box().cells;
    std::vector<double> all(static_cast<std::size_t>(2 * cells[0] * cells[1]));
    for (std::size_t i = 0; i < v.owned_values().size(); ++i) {
      all[static_cast<std::size_t>(global(i, 2))] = v.owned_values()[i];
    }
    context_.communication().sum(all);
    return all;
  }

 private:
  [[nodiscard]] core::Shape shape(core::LocalIndex components) const {
    return {.owned = mesh_.owned_cells().end,
            .ghost = mesh_.ghost_cells().end - mesh_.ghost_cells().begin,
            .components = components};
  }

  [[nodiscard]] std::vector<linalg::GhostNeighbor> neighbors() const {
    std::vector<linalg::GhostNeighbor> result;
    for (const auto& [rank, send, receive] : mesh_.neighbor_ranks()) {
      result.push_back({.rank = rank, .send = send, .receive = receive});
    }
    return result;
  }

  [[nodiscard]] core::GlobalIndex global(std::size_t value, std::size_t components) const {
    const auto entry = static_cast<core::LocalIndex>(value / components);
    return (mesh_.global_index(entry) * static_cast<core::GlobalIndex>(components)) +
           static_cast<core::GlobalIndex>(value % components);
  }

  template <class T, class Values>
  [[nodiscard]] Vector<T> create(const linalg::Layout<B, C>& layout,
                                 const Values& values) const {
    auto v = layout.template create_vector<T>(core::Lifetime::persistent);
    std::ranges::fill(v.values(), T(1000));
    const std::span<T> owned = v.owned_values();
    for (std::size_t i = 0; i < owned.size(); ++i) {
      owned[i] = static_cast<T>(values(
          global(i, static_cast<std::size_t>(layout.shape().components))));
    }
    return v;
  }

  core::Context<B, C> context_;
  ansatz::mesh::CartesianMesh<2> mesh_;
  core::MemoryRegistry<B, C> registry_{context_};
  linalg::Layout<B, C> nodes_;
  linalg::Layout<B, C> cells_;
  std::vector<core::LocalIndex> corners_;
  std::vector<core::LocalIndex> before_;
  std::vector<core::LocalIndex> interior_first_;
  core::LocalIndex interior_cells_ = 0;
};

double wave(core::GlobalIndex i) { return std::sin(1.7 * static_cast<double>(i)); }
double conductivity(core::GlobalIndex i) { return 1.0 + (0.25 * static_cast<double>(i % 3)); }
double zero(core::GlobalIndex /*i*/) { return 0; }

// Differences to the mean of the cell, times a coefficient that depends on the solution.
struct Diffusion {
  EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& out) const {
    const auto& [u, before, w, k_float] = in;
    const core::Simd<double, 4> k([&](int lane) { return k_float[0][lane]; });
    for (std::size_t c = 0; c < 2; ++c) {
      const auto mean = 0.25 * (u[c] + u[c + 2] + u[c + 4] + u[c + 6]);
      for (std::size_t i = c; i < 8; i += 2) {
        out[i] = k * (w[0] + before[0] * before[0]) * (u[i] - mean);
      }
    }
    return EvaluationError::none;
  }
};

// Two steps of an explicit method, so that the second one reads values that the first one changed.
template <core::Communication C, core::Backend B = TestedBackend>
std::vector<double> diffuse(const Box& cells, const core::LayoutOptions& options = {},
                            C communication = C(), core::PassOptions pass = {},
                            Cells which = Cells::all) {
  const Grid<C, B> grid(cells, options, std::move(communication));
  auto u = grid.on_nodes(wave);
  const auto w = grid.on_nodes(conductivity);  // of the same type as u, but another field
  const auto k = grid.on_cells(conductivity);
  auto residual = grid.on_nodes(zero);
  for (int step = 0; step < 2; ++step) {
    residual.zero();
    const auto result = core::run_pass(
        grid.context(), grid.interior_first(which), Diffusion(),
        std::tuple{core::gather_from(u, grid.corners()), core::gather_from(u, FirstValue{grid.before()}),
                   core::gather_from(w, FirstValue{grid.before()}),
                   core::gather_from(k, grid.before())},
        core::scatter_into<Combine::add>(residual, grid.corners()), pass);
    expect(static_cast<bool>(result));
    u += -0.1 * residual;
  }
  return grid.collect(u);
}

// The largest value that a cell gives to each node, where one is not a number.
template <core::Communication C, core::Backend B = TestedBackend>
std::vector<double> find_largest(const Box& cells, const core::LayoutOptions& options = {},
                                 C communication = C()) {
  const Grid<C, B> grid(cells, options, std::move(communication));
  const auto u = grid.on_nodes([](core::GlobalIndex i) {
    return i == 24 ? std::numeric_limits<double>::quiet_NaN() : wave(i) - 2;
  });
  auto result = grid.on_nodes([](core::GlobalIndex i) { return i % 5 == 0 ? -1.5 : -9.0; });
  const auto copy = [](const auto& /*batch*/, const auto& in, auto& out) {
    out.fill(std::get<0>(in)[0]);
    return EvaluationError::none;
  };
  // Two passes, as the second one must not find the results of the first one in the ghosts.
  for (int pass = 0; pass < 2; ++pass) {
    expect(static_cast<bool>(core::run_pass(
        grid.context(), grid.batches(), copy,
        std::tuple{core::gather_from(u, FirstValue{PerCell()})},
        core::scatter_into<Combine::max>(result, grid.corners()))));
  }
  return grid.collect(result);
}

const suite<"passes on several ranks"> pass_ranks_suite = [] {
  tag("fn:ansatz::core::run_pass") / "a sum is the same as on one rank"_test = [] {
    constexpr double tolerance = 1e-14;
    for (const Box& cells : {large, tiny}) {
      const std::vector<double> got = diffuse<Mpi>(cells);
      const std::vector<double> want = diffuse<Single>(cells);
      for (std::size_t i = 0; i < want.size(); ++i) {
        expect(approx(got[i], want[i], tolerance)) << "value" << i << "of" << want.size();
      }
    }
  };

  tag("fn:ansatz::core::run_pass") / "a largest value is the same as on one rank, also NaN"_test = [] {
    for (const Box& cells : {large, tiny}) {
      const std::vector<double> got = find_largest<Mpi>(cells);
      const std::vector<double> want = find_largest<Single>(cells);
      expect(that % std::ranges::count_if(want, [](double v) { return std::isnan(v); }) ==
             (cells == large ? 8 : 0));
      for (std::size_t i = 0; i < want.size(); ++i) {
        expect(got[i] == want[i] or (std::isnan(got[i]) and std::isnan(want[i])))
            << "value" << i << "is" << got[i] << "instead of" << want[i];
      }
    }
  };

  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::Sharing") /
      "results do not depend on how ranks share, bit by bit"_test = [](const core::LayoutOptions& shared) {
    const auto expect_same = [](const std::vector<double>& got, const std::vector<double>& want,
                                int nodes) {
      const auto bits = [](double value) { return std::bit_cast<std::uint64_t>(value); };
      expect(std::ranges::equal(got, want, {}, bits, bits)) << "nodes=" << nodes;
    };
    for (const Box& cells : {large, tiny}) {
      // The same bits also if other loops run than those of the serial backend.
      const std::vector<double> diffused = diffuse<Mpi, Serial>(cells);
      const std::vector<double> largest = find_largest<Mpi, Serial>(cells);
      expect_same(diffuse<Mpi>(cells), diffused, 0);
      expect_same(find_largest<Mpi>(cells), largest, 0);
      expect_same(diffuse<Mpi>(cells, shared), diffused, 0);
      for (const int nodes : {1, 2, 4}) {
        expect_same(diffuse(cells, shared, PretendedNodes(nodes)), diffused, nodes);
        expect_same(find_largest(cells, shared, PretendedNodes(nodes)), largest, nodes);
      }
      // Without MPI, nobody can share, and nothing else changes.
      expect_same(diffuse<Single>(cells, shared), diffuse<Single, Serial>(cells), 0);
    }
  } | ways_with_shared_memory;

  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::PassOptions") /
      "results do not depend on when ranks wait, bit by bit"_test = [](const core::LayoutOptions& options) {
    constexpr core::PassOptions wait_first{.compute_while_waiting = false};
    const auto bits = [](double value) { return std::bit_cast<std::uint64_t>(value); };
    const int rank = Mpi().rank();
    for (const Box& cells : {large, tiny, Box{16, 16}}) {
      // Some ranks compute only one kind of cells, starting with another rank each time.
      for (const int first : {-1, 0, 1, 2}) {
        const Cells which = first < 0 ? Cells::all : static_cast<Cells>((rank + first) % 3);
        const std::vector<double> want =
            diffuse(cells, {}, PretendedNodes(1), wait_first, which);
        for (const int nodes : {1, 2}) {
          // One of the ranks may also wait first when the others do not.
          for (const int waiting : {-1, 0}) {
            const std::vector<double> got =
                diffuse(cells, options, PretendedNodes(nodes),
                        rank == waiting ? wait_first : core::PassOptions(), which);
            expect(std::ranges::equal(got, want, {}, bits, bits))
                << cells[0] << "x" << cells[1] << "first=" << first << "nodes=" << nodes;
          }
        }
      }
    }
  } | every_way;

  // One rank starts the pass only once all others have computed a batch, so they cannot have its
  // values. Builds with assertions wait for each other at the start of a pass.
  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::PassOptions") /
      "interior batches run before the others have started"_test = [](const core::LayoutOptions& options) {
    if (has_assertions) {
      expect(true);
      return;
    }
    const Mpi ranks;
    constexpr int message = 20;
    for (int late = 0; late < ranks.size(); ++late) {
      const Grid<Mpi> grid({16, 16}, options);
      const auto u = grid.on_nodes(wave);
      auto out = grid.on_nodes(zero);
      auto want = grid.on_nodes(zero);
      expect(grid.interior_first().interior_size() > 0) << fatal;
      if (ranks.rank() == late) {
        const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        for (int missing = ranks.size() - 1; missing > 0;) {
          int is_there = 0;
          MPI_Iprobe(MPI_ANY_SOURCE, message, MPI_COMM_WORLD, &is_there, MPI_STATUS_IGNORE);
          if (is_there != 0) {
            MPI_Recv(nullptr, 0, MPI_INT, MPI_ANY_SOURCE, message, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            --missing;
          }
          if (std::chrono::steady_clock::now() > give_up) {
            expect(that % missing == 0) << "ranks computed nothing";
            break;
          }
        }
      }
      bool has_told = ranks.rank() == late;
      const auto run = [&](auto& result) {
        return core::run_pass(
            grid.context(), grid.interior_first(),
            [told = &has_told, late](const auto& /*batch*/, const auto& in, auto& local) {
              // An empty message does not wait for the other rank.
              if (not std::exchange(*told, true)) {
                MPI_Send(nullptr, 0, MPI_INT, late, message, MPI_COMM_WORLD);
              }
              local = std::get<0>(in);
              return EvaluationError::none;
            },
            std::tuple{core::gather_from(u, grid.corners())},
            core::scatter_into<Combine::add>(result, grid.corners()));
      };
      expect(static_cast<bool>(run(out)));
      expect(static_cast<bool>(run(want)));  // where nobody is late
      expect(that % grid.collect(out) == grid.collect(want));
    }
  } | every_way;

  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::PassOptions") /
      "a failure in any cell is reported once and stops nobody"_test = [](const core::LayoutOptions& options) {
    const Grid<Mpi> grid(large, options);
    const Mpi& ranks = grid.context().communication();
    const auto u = grid.on_nodes([](core::GlobalIndex i) { return static_cast<double>(i + 1); });
    for (core::GlobalIndex bad_cell = 0; bad_cell < 35; ++bad_cell) {
      const auto sign = grid.on_cells([&](core::GlobalIndex i) { return i == bad_cell ? -1 : 1; });
      const auto run = [&](bool compute_while_waiting) {
        auto out = grid.on_nodes(zero);
        const auto result = core::run_pass(
            grid.context(), grid.template interior_first<1>(),
            [](const auto& /*batch*/, const auto& in, auto& local) {
              const auto& [values, signs] = in;
              local[0] = values[6];  // of the opposite corner, often a ghost
              return core::any_of(signs[0] < 0) ? EvaluationError::invalid_state
                                                : EvaluationError::none;
            },
            std::tuple{core::gather_from(u, grid.corners()), core::gather_from(sign, PerCell())},
            core::scatter_into<Combine::add>(out, FirstValue{PerCell()}),
            {.compute_while_waiting = compute_while_waiting});
        std::array failures{result ? 0.0 : 1.0};
        ranks.sum(failures);
        expect(that % failures[0] == 1.0) << "cell" << bad_cell;
        const std::vector<double> values = grid.collect(out);
        for (core::GlobalIndex cell = 0; cell < 35; ++cell) {
          const core::GlobalIndex node = ((cell + 1) % 7) + (7 * (((cell / 7) + 1) % 5));
          const double want = cell == bad_cell ? 0.0 : static_cast<double>((2 * node) + 1);
          expect(that % values[static_cast<std::size_t>(2 * cell)] == want) << "cell" << cell;
        }
        return result ? std::string("none") : std::string(result.error().message);
      };
      expect(that % run(true) == run(false));
    }
  } | every_way;

  // MPI libraries before version 4 do not know sockets. With others it depends on the library, and
  // on how the ranks were started.
  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::SharingRanks") /
      "sharing within a socket gives the same bits, or is an error on all ranks"_test = [] {
    constexpr core::LayoutOptions shared{.sharing = core::Sharing::shared_copy,
                                         .sharing_ranks = core::SharingRanks::socket};
    const Mpi ranks;
    std::array failures{0.0};
    try {
      const std::vector<double> got = diffuse<Mpi>(large, shared);
      expect(got == diffuse<Mpi>(large));
    } catch (const core::FatalError& error) {
      expect(error.message().contains("socket")) << error.message();
      failures[0] = 1;
    }
    ranks.sum(failures);
    const bool all_failed = failures[0] == ranks.size();
    expect(all_failed or (MPI_VERSION >= 4 and failures[0] == 0.0)) << failures[0] << "ranks failed";
  };

  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::Sharing") /
      "only ranks on other nodes send messages"_test = [](const core::LayoutOptions& shared) {
    for (const int nodes : {1, 2, 4}) {
      const Grid<PretendedNodes> grid(large, shared, PretendedNodes(nodes));
      const auto u = grid.on_nodes(wave);
      auto out = grid.on_nodes(zero);
      const PretendedNodes& ranks = grid.context().communication();
      *ranks.messages = 0;  // the ranks exchange lists of entries when a layout is created
      expect(static_cast<bool>(core::run_pass(
          grid.context(), grid.batches(),
          [](const auto& /*batch*/, const auto& in, auto& local) {
            local = std::get<0>(in);
            return EvaluationError::none;
          },
          std::tuple{core::gather_from(u, grid.corners())},
          core::scatter_into<Combine::add>(out, grid.corners()))));
      const auto elsewhere = std::ranges::count_if(grid.neighbor_ranks(), [&](int other) {
        return other % nodes != ranks.rank() % nodes;
      });
      expect(that % *ranks.messages == 2 * static_cast<std::size_t>(elsewhere))
          << "once for u and once for the results, nodes=" << nodes;
    }
  } | ways_with_shared_memory;

  tag("fn:ansatz::core::run_pass") / "exchanges each field once"_test = [] {
    const Grid<RecordingCommunication<Mpi>> grid(large);
    const auto u = grid.on_nodes(wave);
    const auto w = grid.on_nodes(conductivity);
    const auto k = grid.on_cells(conductivity);
    auto residual = grid.on_nodes(zero);
    auto& log = *grid.context().communication().log;
    log.reductions.clear();  // a layout checks its neighbors with one
    const auto result = core::run_pass(
        grid.context(), grid.batches(), Diffusion(),
        std::tuple{core::gather_from(u, grid.corners()),
                   core::gather_from(u, FirstValue{grid.before()}),
                   core::gather_from(w, FirstValue{grid.before()}),
                   core::gather_from(k, grid.before())},
        core::scatter_into<Combine::add>(residual, grid.corners()));
    expect(static_cast<bool>(result));
    expect(that % log.exchanges == 4) << "u, w, k and the residual";
    expect(log.reductions.empty()) << "the ranks agree on failures with a sum of the caller";
  };

  tag("fn:ansatz::core::run_pass") / "a failure on one rank does not stop the others"_test = [] {
    const Grid<Mpi> grid(large);
    constexpr core::GlobalIndex bad_cell = 17;
    const auto u = grid.on_nodes(
        [](core::GlobalIndex i) { return i == 2 * bad_cell ? -1.0 : static_cast<double>(i + 1); });
    auto out = grid.on_nodes(zero);
    // Each cell writes to the node diagonally below, which can belong to another rank.
    const auto result = core::run_pass(
        grid.context(), grid.batches<1>(), CopyPositive(),
        std::tuple{core::gather_from(u, FirstValue{PerCell()})},
        core::scatter_into<Combine::add>(out, FirstValue{grid.before()}));

    const Mpi& ranks = grid.context().communication();
    std::array failures{result ? 0.0 : 1.0};
    ranks.sum(failures);
    expect(that % failures[0] == 1.0);
    if (not result) {
      const std::string rank = " on rank " + std::to_string(ranks.rank());
      expect(result.error().message.ends_with(ranks.size() > 1 ? rank : ")"))
          << result.error().message;
    }

    const std::vector<double> values = grid.collect(out);
    for (std::size_t cell = 0; cell < 35; ++cell) {
      const std::size_t node = ((cell + 6) % 7) + (7 * ((cell / 7 + 4) % 5));
      const double want = cell == bad_cell ? 0.0 : static_cast<double>((2 * cell) + 1);
      expect(that % values[2 * node] == want) << "cell" << cell;
    }
  };

  tag("fn:ansatz::core::run_pass") / "ranks without cells serve those that have some"_test = [] {
    const Grid<Mpi> grid(large);
    const Mpi& ranks = grid.context().communication();
    const bool has_cells = ranks.rank() == ranks.size() - 1;
    const auto u = grid.on_nodes(wave);
    const auto here = grid.on_nodes([&](core::GlobalIndex) { return has_cells ? 1.0 : 0.0; });
    auto out = grid.on_nodes(zero);
    const auto result = core::run_pass(
        grid.context(), core::CellBatches<4>({0, has_cells ? grid.owned_cells() : 0}),
        [](const auto& /*batch*/, const auto& in, auto& local) {
          local = std::get<0>(in);
          return EvaluationError::none;
        },
        std::tuple{core::gather_from(u, grid.corners())},
        core::scatter_into<Combine::add>(out, grid.corners()));
    expect(static_cast<bool>(result));

    constexpr double tolerance = 1e-14;
    const std::vector<double> got = grid.collect(out);
    const std::vector<double> computed = grid.collect(here);
    for (std::size_t node = 0; node < 35; ++node) {
      // It is a corner of its own cell and of those before it in each direction.
      const std::size_t left = (node % 7 == 0) ? node + 6 : node - 1;
      const std::size_t below = (node + 28) % 35;
      const std::size_t both = (left + 28) % 35;
      double cells = 0;
      for (const std::size_t cell : {node, left, below, both}) cells += computed[2 * cell];
      const double want = cells * wave(static_cast<core::GlobalIndex>(2 * node));
      expect(approx(got[2 * node], want, tolerance)) << "node" << node;
    }
  };

  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::agree_on_failure") /
      "all ranks learn of a failure with the message of a norm"_test = [] {
    const Grid<RecordingCommunication<Mpi>> grid(tiny);  // some ranks have nothing that can fail
    auto& log = *grid.context().communication().log;
    log.reductions.clear();
    const auto norm_after_two_passes = [&](double first_value) -> core::Result<double, EvaluationError> {
      const auto u = grid.on_nodes([&](core::GlobalIndex i) { return i == 0 ? first_value : 2.0; });
      auto out = grid.on_nodes(zero);
      const auto pass = [&] {
        return core::run_pass(grid.context(), grid.batches<1>(), CopyPositive(),
                              std::tuple{core::gather_from(u, FirstValue{PerCell()})},
                              core::scatter_into<Combine::add>(out, FirstValue{grid.before()}));
      };
      auto result = pass().and_also(pass);
      const auto [norm, failures] =
          core::sum_over_ranks(grid.context(), out.local_norm(), core::local_count(!result));
      if (failures == 0) return norm;
      return core::agree_on_failure(grid.context(), std::move(result)).error();
    };

    using Sizes = std::vector<std::size_t>;
    const auto good = norm_after_two_passes(1.5);
    expect(static_cast<bool>(good)) << fatal;
    expect(that % good.value() == 5.0);  // 2 x 1.5 and 2 x 2
    expect(that % log.reductions == Sizes{2});

    log.reductions.clear();
    const auto bad = norm_after_two_passes(-1);
    expect(not bad) << fatal;
    expect(bad.error().error_code == EvaluationError::invalid_state);
    expect(that % log.reductions == Sizes{2, 1});
  };
};
}  // namespace

// Tests of core::run_pass for any backend, on small artificial grids.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/core/simd.hpp>

#include <array>
#include <cstddef>
#include <limits>
#include <span>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

// Cells in a row: cell i lies between the nodes i and i + 1.
struct Line {
  static constexpr int size = 2;
  ansatz::core::LocalIndex operator()(ansatz::core::LocalIndex cell, int i) const {
    return cell + i;
  }
};

// Cells in a closed ring of `nodes` cells and as many nodes. With one, both ends are the same node.
struct Ring {
  static constexpr int size = 2;
  ansatz::core::LocalIndex nodes;
  ansatz::core::LocalIndex operator()(ansatz::core::LocalIndex cell, int i) const {
    return (cell + i) % nodes;
  }
};

// One value for each cell.
struct PerCell {
  static constexpr int size = 1;
  ansatz::core::LocalIndex operator()(ansatz::core::LocalIndex cell, int /*i*/) const {
    return cell;
  }
};

// Any grid: the places of the values of each cell, one cell after the other.
template <int Size>
struct Table {
  static constexpr int size = Size;
  const ansatz::core::LocalIndex* places;
  ansatz::core::LocalIndex operator()(ansatz::core::LocalIndex cell, int i) const {
    return places[cell * Size + i];
  }
};

// The simplest thing with values. Real programs use the arrays of a registry or vectors.
template <class T>
struct Numbers {
  std::vector<T> numbers;
  std::span<T> values() { return numbers; }
  std::span<const T> values() const { return numbers; }
};

// Three values of its own and two of others, which a pass finds outside of values(). It logs what a
// pass does with it.
struct FieldInPlace {
  std::vector<double> memory{10, 20, 1, 2, 3, -1000, -1000, 30};
  std::vector<ansatz::core::LocalIndex> places{-2, 5};
  mutable std::vector<std::string_view> log;

  class Reading {
   public:
    explicit Reading(std::vector<std::string_view>& log) : log_(&log) { log.emplace_back("start"); }
    Reading(Reading&& other) noexcept : log_(std::exchange(other.log_, nullptr)) {}
    Reading& operator=(Reading&&) = delete;
    ~Reading() {
      if (log_ != nullptr) { log_->emplace_back("end"); }
    }
    void wait() const { log_->emplace_back("wait"); }

   private:
    std::vector<std::string_view>* log_;
  };

  [[nodiscard]] std::span<const double> values() const { return std::span(memory).subspan(2, 5); }
  [[nodiscard]] std::span<const ansatz::core::LocalIndex> ghost_places() const { return places; }
  [[nodiscard]] Reading start_reading() const { return Reading(log); }
  // Passes prefer the function above. Without a copy, this one would leave wrong values.
  [[nodiscard]] Reading start_refresh_ghosts() const { return Reading(log); }
};

// Fails if a value is negative in any lane, and otherwise passes the values on.
struct CopyPositive {
  ansatz::core::EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& out) const {
    const auto& [u] = in;
    out = u;
    if (ansatz::core::any_of(u[0] < 0)) { return ansatz::core::EvaluationError::invalid_state; }
    if (ansatz::core::any_of(u[0] == 0)) { return ansatz::core::EvaluationError::other; }
    return ansatz::core::EvaluationError::none;
  }
};

// Squares its input in two steps, with the first kept in scratch memory.
struct Square {
  struct Scratch {
    std::array<ansatz::core::Simd<double, 4>, 3> copies;
  };
  std::vector<std::string_view>* log = nullptr;  // gets an entry for each batch
  ansatz::core::EvaluationError operator()(const auto& /*batch*/, const auto& in, Scratch& scratch,
                                           auto& out) const {
    const auto& [u] = in;
    if (log != nullptr) { log->emplace_back("batch"); }
    scratch.copies[2] = u[0];
    out[0] = scratch.copies[2] * scratch.copies[2];
    return ansatz::core::EvaluationError::none;
  }
};

template <class... Backends>
void add_pass_tests() {
  using namespace boost::ut;
  using namespace std::string_view_literals;
  namespace core = ansatz::core;
  using core::CellBatches;
  using core::Combine;
  using core::EvaluationError;

  tag("fn:ansatz::core::run_pass") / "reads ghost values where their owners have them"_test = []<class B>() {
    const core::Context context{B()};
    const FieldInPlace u;
    Numbers<double> out{std::vector<double>(5)};
    const auto result = core::run_pass(
        context, CellBatches<4>({.begin = 0, .end = 5}),
        [log = &u.log](const auto& batch, const auto& in, auto& local) {
          const auto& [first, second] = in;
          local[0] = first[0] + 100 * second[0];
          if (batch[0] == 0) { log->emplace_back("loop"); }
          return EvaluationError::none;
        },
        std::tuple{core::gather_from(u, PerCell()), core::gather_from(u, PerCell())},
        core::scatter_into<Combine::add>(out, PerCell()));
    expect(static_cast<bool>(result));
    expect(that % out.numbers == std::vector<double>{101, 202, 303, 1010, 3030});
    expect(that % u.log == std::vector{"start"sv, "wait"sv, "loop"sv, "end"sv});
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::PassOptions") /
      "computes interior batches while it waits for ghost values"_test = []<class B>() {
    const core::Context context{B()};
    struct Case {
      std::vector<core::LocalIndex> cells;
      core::LocalIndex interior_cells;
      core::PassOptions options;
      std::vector<std::string_view> log;
      std::vector<double> want;
    };
    const std::vector<double> all{1, 2, 3, 10, 30};
    const std::vector<double> none(5);
    const core::PassOptions wait_first{.compute_while_waiting = false};
    const auto start = "start"sv, batch = "batch"sv, wait = "wait"sv, end = "end"sv;
    const std::vector<Case> cases{
        {{2, 0, 1, 4, 3}, 3, {}, {start, batch, wait, batch, batch, end}, all},
        {{2, 0, 1, 4, 3}, 3, wait_first, {start, wait, batch, batch, batch, end}, all},
        {{2, 0, 1, 4, 3}, 0, {}, {start, wait, batch, batch, batch, end}, all},
        {{2, 0, 1}, 3, {}, {start, batch, batch, wait, end}, {1, 2, 3, 0, 0}},
        {{4, 3}, 0, {}, {start, wait, batch, end}, {0, 0, 0, 10, 30}},
        {{}, 0, {}, {start, wait, end}, none},
    };
    for (std::size_t i = 0; i < cases.size(); ++i) {
      const auto& [cells, interior_cells, options, log, want] = cases[i];
      const FieldInPlace u;
      Numbers<double> out{none};
      const auto result = core::run_pass(
          context, core::ListedCellBatches<2>(cells, interior_cells),
          [log = &u.log](const auto& /*batch*/, const auto& in, auto& local) {
            log->emplace_back("batch");
            local = std::get<0>(in);
            return EvaluationError::none;
          },
          std::tuple{core::gather_from(u, PerCell())},
          core::scatter_into<Combine::add>(out, PerCell()), options);
      expect(static_cast<bool>(result)) << "case" << i;
      expect(that % out.numbers == want) << "case" << i;
      expect(that % u.log == log) << "case" << i;
    }
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::PassOptions") /
      "a failure is the same if interior batches do not wait"_test = []<class B>() {
    const core::Context context{B()};
    constexpr std::array<core::LocalIndex, 5> cells{2, 0, 1, 4, 3};  // the last two read ghosts
    struct Case {
      std::vector<double> memory;  // the cells find 0 to 4 at 2, 3, 4, 0, 7
      EvaluationError code;
      std::string_view message;
      std::vector<double> want;
    };
    const std::array cases{
        Case{{10, 0, 1, -2, 3, 0, 0, 30}, EvaluationError::invalid_state,
             "invalid_state in batch 2 (cells 1)", {1, 0, 3, 10, 30}},
        Case{{0, 0, 1, 2, 3, 0, 0, 30}, EvaluationError::other,
             "other in batch 4 (cells 3)", {1, 2, 3, 0, 30}},
        Case{{0, 0, 0, 2, -3, 0, 0, -30}, EvaluationError::invalid_state,
             "invalid_state in batch 0 (cells 2)", {0, 2, 0, 0, 0}},
    };
    for (const auto& [memory, code, message, want] : cases) {
      for (const bool compute_while_waiting : {true, false}) {
        const FieldInPlace u{.memory = memory, .log = {}};
        Numbers<double> out{std::vector<double>(5)};
        const auto result = core::run_pass(
            context, core::ListedCellBatches<1>(cells, 3), CopyPositive(),
            std::tuple{core::gather_from(u, PerCell())},
            core::scatter_into<Combine::add>(out, PerCell()),
            {.compute_while_waiting = compute_while_waiting});
        expect(not result) << message << fatal;
        expect(result.error().error_code == code) << message;
        expect(that % result.error().message == message) << compute_while_waiting;
        expect(that % out.numbers == want) << message;
        expect(that % u.log == std::vector{"start"sv, "wait"sv, "end"sv}) << message;
      }
    }
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::KernelScratch") /
      "interior and other batches share the scratch memory"_test = []<class B>() {
    const core::Context context{B()};
    core::MemoryRegistry registry(context);
    core::KernelScratch<Square, B> scratch(registry);
    registry.allocate();
    constexpr std::array<core::LocalIndex, 6> cells{2, 0, 1, 0, 4, 3};  // 0 twice, to fill a batch
    const auto start = "start"sv, batch = "batch"sv, wait = "wait"sv, end = "end"sv;
    for (const bool compute_while_waiting : {true, false}) {
      const FieldInPlace u;
      Numbers<double> out{std::vector<double>(5)};
      const auto result = core::run_pass(
          context, core::ListedCellBatches<4>(cells, 4), Square{&u.log}, scratch,
          std::tuple{core::gather_from(u, PerCell())},
          core::scatter_into<Combine::add>(out, PerCell()),
          {.compute_while_waiting = compute_while_waiting});
      expect(static_cast<bool>(result));
      expect(that % out.numbers == std::vector<double>{2, 4, 9, 100, 900});
      const auto want = compute_while_waiting ? std::vector{start, batch, wait, batch, end}
                                              : std::vector{start, wait, batch, batch, end};
      expect(that % u.log == want) << compute_while_waiting;
    }
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / "adds what neighboring cells contribute"_test = []<class B>() {
    const core::Context context{B()};
    const Numbers<double> u{{0, 1, 4, 9, 16, 25, 36, 49}};
    Numbers<double> out{std::vector<double>(8, 100.0)};
    // Seven cells, so the last batch has three.
    const auto result = core::run_pass(
        context, CellBatches<4>({.begin = 0, .end = 7}),
        [](const auto& /*batch*/, const auto& in, auto& local) {
          const auto& [v] = in;
          local[0] = v[0] - v[1];
          local[1] = v[1] - v[0];
          return EvaluationError::none;
        },
        std::tuple{core::gather_from(u, Line())}, core::scatter_into<Combine::add>(out, Line()));
    expect(static_cast<bool>(result));
    // Second differences of the squares, on top of the 100 that was there.
    expect(that % out.numbers == std::vector<double>{99, 98, 98, 98, 98, 98, 98, 113});
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / "adds values of a cell that share a place"_test = []<class B>() {
    const core::Context context{B()};
    // One cell, a ring within a batch, and one that needs two batches.
    for (const core::LocalIndex cells : {1, 3, 6}) {
      Numbers<double> out{std::vector<double>(static_cast<std::size_t>(cells), 100.0)};
      const auto result = core::run_pass(
          context, CellBatches<4>({.begin = 0, .end = cells}),
          [](const auto& /*batch*/, const auto& /*in*/, auto& local) {
            local = {1, 10};
            return EvaluationError::none;
          },
          std::tuple{}, core::scatter_into<Combine::add>(out, Ring{cells}));
      expect(static_cast<bool>(result));
      expect(that % out.numbers == std::vector<double>(out.numbers.size(), 111.0));
    }
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / "keeps the largest value of neighboring cells"_test = []<class B>() {
    const core::Context context{B()};
    const Numbers<float> cells{{-3, -5, 2, -7, -8}};
    Numbers<float> nodes{{-9, -9, -9, 6, -9, -9}};
    const auto result = core::run_pass(
        context, CellBatches<2>({.begin = 0, .end = 5}),
        [](const auto& /*batch*/, const auto& in, auto& local) {
          const auto& [c] = in;
          local = {c[0], c[0]};
          return EvaluationError::none;
        },
        std::tuple{core::gather_from(cells, PerCell())},
        core::scatter_into<Combine::max>(nodes, Line()));
    expect(static_cast<bool>(result));
    expect(that % nodes.numbers == std::vector<float>{-3, -3, 2, 6, -7, -8});
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / "a maximum does not hide NaN"_test = []<class B>() {
    const core::Context context{B()};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Numbers<double> cells{{1, nan, 3}};
    Numbers<double> nodes{std::vector<double>(4, 0.0)};
    const auto result = core::run_pass(
        context, CellBatches<2>({.begin = 0, .end = 3}),
        [](const auto& /*batch*/, const auto& in, auto& local) {
          const auto& [c] = in;
          local = {c[0], c[0]};
          return EvaluationError::none;
        },
        std::tuple{core::gather_from(cells, PerCell())},
        core::scatter_into<Combine::max>(nodes, Line()));
    expect(static_cast<bool>(result));
    expect(that % nodes.numbers[0] == 1.0);
    expect(nodes.numbers[1] != nodes.numbers[1]);
    expect(nodes.numbers[2] != nodes.numbers[2]);
    expect(that % nodes.numbers[3] == 3.0);
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / "leaves alone what a kernel does not write"_test = []<class B>() {
    const core::Context context{B()};
    const auto write_nothing = [](const auto&, const auto&, auto&) { return EvaluationError::none; };
    Numbers<double> sum{{-1, -2, -3}};
    const double infinity = std::numeric_limits<double>::infinity();
    Numbers<double> largest{{-1, -infinity, -3}};
    const CellBatches<2> batches({.begin = 0, .end = 2});
    const auto added = core::run_pass(context, batches, write_nothing, std::tuple{},
                                      core::scatter_into<Combine::add>(sum, Line()));
    const auto compared = core::run_pass(context, batches, write_nothing, std::tuple{},
                                         core::scatter_into<Combine::max>(largest, Line()));
    expect(static_cast<bool>(added));
    expect(static_cast<bool>(compared));
    expect(that % sum.numbers == std::vector<double>{-1, -2, -3});
    expect(that % largest.numbers == std::vector<double>{-1, -infinity, -3});
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::gather_from") /
      "reads several fields through maps of their own"_test = []<class B>() {
    const core::Context context{B()};
    core::MemoryRegistry registry(context);
    // 3 x 2 square cells with 4 x 3 nodes, numbered row by row.
    constexpr std::array<core::LocalIndex, 24> corners{0, 1, 4, 5, 1, 2, 5, 6,  2, 3, 6,  7,
                                                       4, 5, 8, 9, 5, 6, 9, 10, 6, 7, 10, 11};
    core::Array weight = registry.create_layout({.owned = 6}).template create_array<double>(
        core::Lifetime::persistent);
    core::Array nodes = registry.create_layout({.owned = 12}).template create_array<double>(
        core::Lifetime::persistent);
    core::Array out = registry.create_layout({.owned = 12}).template create_array<double>(
        core::Lifetime::scratch);
    registry.allocate();
    for (std::size_t i = 0; i < 6; ++i) { weight.values()[i] = 1; }
    weight.values()[5] = 10;
    for (std::size_t i = 0; i < 12; ++i) { nodes.values()[i] = static_cast<double>(i); }
    const Table<4> map{corners.data()};
    const auto result = core::run_pass(
        context, CellBatches<4>({.begin = 0, .end = 6}),
        [](const auto& /*batch*/, const auto& in, auto& local) {
          const auto& [w, x] = in;
          for (std::size_t i = 0; i < 4; ++i) { local[i] = w[0] * x[i]; }
          return EvaluationError::none;
        },
        std::tuple{core::gather_from(weight, PerCell()), core::gather_from(nodes, map)},
        core::scatter_into<Combine::add>(out, map));
    expect(static_cast<bool>(result));
    // The number of the node times the weights of the cells around it.
    constexpr std::array want{0., 2., 4., 3., 8., 20., 78., 77., 8., 18., 110., 110.};
    for (std::size_t i = 0; i < 12; ++i) {
      expect(that % out.values()[i] == want[i]) << "node" << i;
    }
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / "tells the kernel which cells it computes"_test = []<class B>() {
    const core::Context context{B()};
    Numbers<double> out{std::vector<double>(10)};
    // Cells 3 to 8, in batches of four and two.
    const auto result = core::run_pass(
        context, CellBatches<4>({.begin = 3, .end = 9}),
        [](const auto& batch, const auto& /*in*/, auto& local) {
          local[0] = core::Simd<double, 4>([&](int lane) { return 10 * batch[lane] + batch.size(); });
          return EvaluationError::none;
        },
        std::tuple{}, core::scatter_into<Combine::add>(out, PerCell()));
    expect(static_cast<bool>(result));
    expect(that % out.numbers == std::vector<double>{0, 0, 0, 34, 44, 54, 64, 72, 82, 0});
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / "a failure names the first failing batch"_test = []<class B>() {
    const core::Context context{B()};
    const Numbers<double> in{{1, 1, 1, 1, 1, 0, 1, 1, 1, -1}};
    Numbers<double> out{std::vector<double>(10)};
    const auto run = [&](core::IndexRange cells) {
      return core::run_pass(context, CellBatches<4>(cells), CopyPositive(),
                            std::tuple{core::gather_from(in, PerCell())},
                            core::scatter_into<Combine::add>(out, PerCell()));
    };
    const auto both = run({.begin = 0, .end = 10});
    expect(not both) << fatal;
    expect(both.error().error_code == EvaluationError::other);
    expect(that % both.error().message == "other in batch 1 (cells 4, 5, 6, 7)"sv);
    // The other batches are computed all the same.
    expect(that % out.numbers == std::vector<double>{1, 1, 1, 1, 0, 0, 0, 0, 0, 0});

    const auto incomplete = run({.begin = 8, .end = 10});
    expect(not incomplete) << fatal;
    expect(incomplete.error().error_code == EvaluationError::invalid_state);
    expect(that % incomplete.error().message == "invalid_state in batch 0 (cells 8, 9)"sv);
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / "missing cells of the last batch cannot fail"_test = []<class B>() {
    const core::Context context{B()};
    // The value behind the last cell is one that the kernel rejects.
    const Numbers<double> in{{1, 2, 3, 4, 5, -1, -1, -1}};
    Numbers<double> out{std::vector<double>(8)};
    const auto result = core::run_pass(context, CellBatches<4>({.begin = 0, .end = 5}),
                                       CopyPositive(), std::tuple{core::gather_from(in, PerCell())},
                                       core::scatter_into<Combine::add>(out, PerCell()));
    expect(static_cast<bool>(result));
    expect(that % out.numbers == std::vector<double>{1, 2, 3, 4, 5, 0, 0, 0});
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / "succeeds without cells"_test = []<class B>() {
    const core::Context context{B()};
    const auto fail = [](const auto&, const auto&, auto&) { return EvaluationError::other; };
    const Numbers<double> in; // empty, as on a rank without cells
    Numbers<double> out;
    const auto result = core::run_pass(context, CellBatches<4>({.begin = 2, .end = 2}), fail,
                                       std::tuple{core::gather_from(in, PerCell())},
                                       core::scatter_into<Combine::add>(out, PerCell()));
    expect(static_cast<bool>(result));
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::KernelScratch") /
      "gives the kernel its scratch memory"_test = []<class B>() {
    const core::Context context{B()};
    core::MemoryRegistry registry(context);
    core::KernelScratch<Square, B> scratch(registry);
    registry.allocate();
    const Numbers<double> in{{1, 2, 3, 4, 5, 6}};
    Numbers<double> out{std::vector<double>(6)};
    const auto result = core::run_pass(context, CellBatches<4>({.begin = 0, .end = 6}), Square(),
                                       scratch, std::tuple{core::gather_from(in, PerCell())},
                                       core::scatter_into<Combine::add>(out, PerCell()));
    expect(static_cast<bool>(result));
    expect(that % out.numbers == std::vector<double>{1, 4, 9, 16, 25, 36});
  } | std::tuple<Backends...>{};
}

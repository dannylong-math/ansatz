// The code with several ranks shown in website/src/content/docs/guides/linalg.mdx, between the
// markers //! [tag].

#include <boost/ut.hpp>

#include "../vector_archetypes.hpp"

#include <algorithm>
#include <cmath>
#include <span>

#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>

//! [neighbors]
#include <ansatz/linalg/vector.hpp>

#include <vector>

namespace core = ansatz::core;
namespace linalg = ansatz::linalg;

// Cells in a periodic row, `cells` on each rank. Behind its own cells, a rank has one ghost: the
// last cell of the rank before it.
std::vector<linalg::GhostNeighbor> neighbors_in_a_row(const core::Communication auto& communication,
                                                      core::LocalIndex cells) {
  const int size = communication.size();
  const int next = (communication.rank() + 1) % size;
  const int previous = (communication.rank() + size - 1) % size;
  const core::LocalIndex last = cells - 1;
  const core::IndexRange ghost{.begin = cells, .end = cells + 1};
  if (next == previous) return {{.rank = next, .send = {last}, .receive = ghost}};
  return {{.rank = next, .send = {last}, .receive = {}},
          {.rank = previous, .send = {}, .receive = ghost}};
}
//! [neighbors]

//! [shared-sum]
#include <ansatz/core/result.hpp>
#include <ansatz/core/sum_over_ranks.hpp>
#include <ansatz/core/vector.hpp>

// The size of an error, unless a function that computed it failed on some ranks.
template <core::DistributedVector V>
core::Result<typename V::value_type, core::EvaluationError>
error_size(const V& error, const V& weights, bool failed) {
  const auto [size, failures] = core::sum_over_ranks(
      error.layout().context(), error.local_wrms_norm(weights), core::local_count(failed));
  if (failures > 0) return core::recoverable(core::EvaluationError::other, "failed on some ranks");
  return size;
}
//! [shared-sum]

//! [pass]
#include <ansatz/core/agree_on_failure.hpp>
#include <ansatz/core/run_pass.hpp>

#include <tuple>
#include <utility>

// The two cells at the lower end of a cell: the one before it, which is the ghost for cell 0, and
// the cell itself.
struct LowerEnd {
  static constexpr int size = 2;
  core::LocalIndex cells;
  core::LocalIndex operator()(core::LocalIndex cell, int i) const {
    if (i == 1) return cell;
    return cell == 0 ? cells : cell - 1;
  }
};

// Adds what flows from cell to cell to `change`.
template <core::DistributedVector V>
core::Result<void, core::EvaluationError> add_flow(const V& u, V& change, core::LocalIndex cells) {
  return core::run_pass(
      u.layout().context(), core::CellBatches<4>({.begin = 0, .end = cells}),
      [](const auto& /*batch*/, const auto& in, auto& out) {
        const auto& [ends] = in;
        if (core::any_of(ends[0] < 0)) return core::EvaluationError::invalid_state;
        out[0] = ends[1] - ends[0];
        out[1] = ends[0] - ends[1];
        return core::EvaluationError::none;
      },
      std::tuple{core::gather_from(u, LowerEnd{cells})},
      core::scatter_into<core::Combine::add>(change, LowerEnd{cells}));
}
//! [pass]

//! [passes]
// Adds up two flows. Returns the norm of the sum, or why there is none, on all ranks.
template <core::DistributedVector V>
core::Result<double, core::EvaluationError> add_flows(const V& u, const V& v, V& change,
                                                      core::LocalIndex cells) {
  auto result = add_flow(u, change, cells).and_also([&] { return add_flow(v, change, cells); });

  const auto& context = change.layout().context();
  const auto [norm, failures] =
      core::sum_over_ranks(context, change.local_norm(), core::local_count(!result));
  if (failures > 0) return core::agree_on_failure(context, std::move(result)).error();
  return norm;
}
//! [passes]

namespace {
using namespace boost::ut;

template <core::DistributedVector V>
void check_error_size(const V& error, const V& weights) {
  const auto good = error_size(error, weights, false);
  expect(static_cast<bool>(good)) << fatal;
  expect(that % good.value() == 6.0);
  const int rank = error.layout().context().communication().rank();
  expect(not error_size(error, weights, rank == 0));
}

const suite<"linalg guide with several ranks"> linalg_mpi_guide_suite = [] {
  tag("fn:ansatz::linalg::Vector::refresh_ghosts") / "a rank sees the cell before its first"_test =
      [] {
        const core::Context context{core::backend::Serial(), core::comm::Mpi()};
        core::MemoryRegistry registry(context);
        const int rank = context.communication().rank();
        const int size = context.communication().size();
        //! [refresh]
        const linalg::Layout layout(registry.create_layout({.owned = 100, .ghost = 1}),
                                    neighbors_in_a_row(context.communication(), 100));
        auto u = layout.create_vector<double>(core::Lifetime::persistent);
        registry.allocate();
        for (double& value : u.owned_values()) value = rank;

        u.refresh_ghosts();
        const double before_first = u.values()[100];
        //! [refresh]
        expect(that % before_first == (rank + size - 1) % size);
      };

  tag("fn:ansatz::linalg::Layout::replace_neighbors") / "the last cell of a rank is a new one"_test =
      [] {
        const core::Context context{core::backend::Serial(), core::comm::Mpi()};
        core::MemoryRegistry registry(context);
        const int rank = context.communication().rank();
        const int size = context.communication().size();
        const linalg::Layout layout(registry.create_layout({.owned = 100, .ghost = 1}),
                                    neighbors_in_a_row(context.communication(), 100));
        auto u = layout.create_vector<double>(core::Lifetime::persistent);
        registry.allocate();
        for (double& value : u.owned_values()) value = rank;
        const auto transfer = []<class T>(std::span<const T> from, std::span<T> to) {
          std::ranges::copy(from, to.begin());
        };
        //! [resize]
        registry.resize(layout, {.owned = 101, .ghost = 1}, transfer);
        layout.replace_neighbors(neighbors_in_a_row(context.communication(), 101));
        //! [resize]
        expect(that % u.values()[99] == rank);
        u.values()[100] = rank + 10.0;
        u.refresh_ghosts();
        expect(that % u.values()[101] == ((rank + size - 1) % size) + 10.0);
      };

  tag("fn:ansatz::core::Sharing") / "ranks on one computer copy from shared memory"_test = [] {
    const core::Context context{core::backend::Serial(), core::comm::Mpi()};
    core::MemoryRegistry registry(context);
    const int rank = context.communication().rank();
    const int size = context.communication().size();
    //! [sharing]
    const linalg::Layout layout(
        registry.create_layout({.owned = 100, .ghost = 1}, {.sharing = core::Sharing::shared_copy}),
        neighbors_in_a_row(context.communication(), 100));
    //! [sharing]
    auto u = layout.create_vector<double>(core::Lifetime::persistent);
    registry.allocate();
    for (double& value : u.owned_values()) value = rank;
    u.refresh_ghosts();
    expect(that % u.values()[100] == (rank + size - 1) % size);
  };

  tag("fn:ansatz::core::run_pass") / "flow crosses the borders between ranks"_test = [] {
    const core::Context context{core::backend::Serial(), core::comm::Mpi()};
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 5, .ghost = 1}),
                                neighbors_in_a_row(context.communication(), 5));
    auto u = layout.create_vector<double>(core::Lifetime::persistent);
    auto v = layout.create_vector<double>(core::Lifetime::persistent);
    auto change = layout.create_vector<double>(core::Lifetime::scratch);
    registry.allocate();
    const bool first_rank = context.communication().rank() == 0;
    if (first_rank) u.values()[0] = 1;  // flows to the next cell, and to the last one of all
    const auto norm = add_flows(u, v, change, 5);
    expect(static_cast<bool>(norm)) << fatal;
    expect(approx(norm.value(), std::sqrt(6.0), 1e-14));
    const bool last_rank = context.communication().rank() == context.communication().size() - 1;
    expect(that % change.values()[0] == (first_rank ? -2.0 : 0.0));
    expect(that % change.values()[4] == (last_rank ? 1.0 : 0.0));

    if (first_rank) u.values()[0] = -1;
    const auto failed = add_flows(u, v, change, 5);
    expect(not failed) << fatal;
    expect(failed.error().error_code == core::EvaluationError::invalid_state);
  };

  tag("fn:ansatz::core::sum_over_ranks") / "a failure travels with a norm"_test = [] {
    const core::Context context{core::backend::Serial(), core::comm::Mpi()};
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 4}));
    auto error = layout.create_vector<double>(core::Lifetime::scratch);
    auto weights = layout.create_vector<double>(core::Lifetime::scratch);
    registry.allocate();
    for (double& value : error.owned_values()) value = 2.0;
    for (double& value : weights.owned_values()) value = 3.0;
    check_error_size(error, weights);

    const archetype::Layout other(4);  // of another type
    auto a = other.create_vector<double>(core::Lifetime::scratch);
    auto b = other.create_vector<double>(core::Lifetime::scratch);
    a.numbers.fill(2.0);
    b.numbers.fill(3.0);
    check_error_size(a, b);
  };
};
}  // namespace

// The code with several ranks shown in website/src/content/docs/guides/linalg.mdx, between the
// markers //! [tag].

#include <boost/ut.hpp>

#include "../vector_archetypes.hpp"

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

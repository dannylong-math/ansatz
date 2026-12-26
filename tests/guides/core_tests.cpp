// The code shown in website/src/content/docs/guides/core.mdx, between the markers //! [tag].

#include <boost/ut.hpp>

#include <string_view>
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

//! [for-each]
#include <ansatz/core/for_each.hpp>

using ansatz::core::EvaluationError;

// Computes 1 / density for each cell.
ansatz::core::Result<void, EvaluationError>
specific_volume(const ansatz::core::Context<>& context, const std::vector<double>& density,
                std::vector<double>& volume) {
  const auto cells = static_cast<LocalIndex>(density.size());
  return for_each(context, {.begin = 0, .end = cells},
                  [in = density.data(), out = volume.data()](LocalIndex i) {
                    if (in[i] <= 0) return EvaluationError::invalid_state;
                    out[i] = 1 / in[i];
                    return EvaluationError::none;
                  });
}
//! [for-each]

//! [schedule]
#include <ansatz/core/schedule.hpp>

struct SolverStatistics {
  int step = 0;
  double residual = 1;
};

// Halves the residual in each step, and records it whenever the schedule says so.
template <ansatz::core::Schedule<SolverStatistics> S>
std::vector<double> run(int steps, S schedule) {
  std::vector<double> recorded;
  SolverStatistics statistics;
  while (statistics.step < steps) {
    statistics.residual /= 2;
    ++statistics.step;
    if (schedule.is_due(statistics)) recorded.push_back(statistics.residual);
  }
  return recorded;
}
//! [schedule]

//! [run-pass]
#include <ansatz/core/run_pass.hpp>

#include <array>
#include <tuple>

using ansatz::core::Array;
using ansatz::core::Combine;

// The two ends of a cell, for cells in a row: cell 0 has the nodes 0 and 1.
struct Ends {
  static constexpr int size = 2;
  LocalIndex operator()(LocalIndex cell, int i) const { return cell + i; }
};

// Adds the differences between the ends of each cell, for four cells at once.
struct Differences {
  using Real = ansatz::core::Simd<double, 4>;
  using Scratch = std::array<Real, 1>;

  EvaluationError operator()(const auto& /*batch*/, const auto& in, Scratch& scratch,
                             auto& out) const {
    const auto& [u] = in;
    scratch[0] = u[0] - u[1];
    out[0] = scratch[0];
    out[1] = -scratch[0];
    return EvaluationError::none;
  }
};

ansatz::core::Result<void, EvaluationError>
add_differences(const ansatz::core::Context<>& context, LocalIndex cells,
                ansatz::core::KernelScratch<Differences>& scratch, const Array<double>& u,
                Array<double>& result) {
  return run_pass(context, ansatz::core::CellBatches<4>({.begin = 0, .end = cells}), Differences(),
                  scratch, std::tuple{gather_from(u, Ends())},
                  ansatz::core::scatter_into<Combine::add>(result, Ends()));
}
//! [run-pass]

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;

const suite<"core guide"> core_guide_suite = [] {
  tag("fn:ansatz::core::GlobalIndex") / tag("fn:ansatz::core::LocalIndex") /
      "an index map translates local indices to global ones"_test = [] {
    const std::vector<GlobalIndex> index_map{40, 41, 7};
    expect(that % to_global(index_map, 0) == 40);
    expect(that % to_global(index_map, 2) == 7);
  };

  tag("fn:ansatz::core::for_each") / "a loop names the cell with a negative density"_test = [] {
    const ansatz::core::Context context;
    std::vector<double> volume(3);
    const auto good = specific_volume(context, {1.0, 2.0, 4.0}, volume);
    expect(static_cast<bool>(good));
    expect(that % volume == std::vector{1.0, 0.5, 0.25});
    const auto bad = specific_volume(context, {1.0, 2.0, -4.0}, volume);
    expect(not bad) << fatal;
    expect(that % bad.error().message == "invalid_state at index 2"sv);
  };

  tag("fn:ansatz::core::EverySteps") / "a solver records every second residual"_test = [] {
    expect(that % run(5, ansatz::core::EverySteps(2)) == std::vector{0.25, 0.0625});
  };

  tag("fn:ansatz::core::run_pass") / "a pass adds up the differences at each node"_test = [] {
    const ansatz::core::Context context;
    ansatz::core::MemoryRegistry registry(context);
    const auto nodes = registry.create_layout({.owned = 6});
    Array u = nodes.create_array<double>(ansatz::core::Lifetime::persistent);
    Array result = nodes.create_array<double>(ansatz::core::Lifetime::scratch);
    ansatz::core::KernelScratch<Differences> scratch(registry);
    registry.allocate();
    u.values()[2] = 1;
    const auto status = add_differences(context, 5, scratch, u, result);
    expect(static_cast<bool>(status));
    const auto values = result.values();
    expect(that % std::vector<double>(values.begin(), values.end()) ==
           std::vector<double>{0, -1, 2, -1, 0, 0});
  };
};
}  // namespace

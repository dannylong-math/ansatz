// The code shown in website/src/content/docs/guides/core.mdx, between the markers //! [tag].

#include <boost/ut.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/linalg/vector.hpp>

#include "core_loop.hpp"

#include <algorithm>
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

//! [result]
#include <ansatz/core/result.hpp>

#include <cmath>

// Temperature [K] of a gas with the internal energy e [J/kg].
ansatz::core::Result<double, EvaluationError> temperature(double e) {
  if (e <= 0) return ansatz::core::recoverable(EvaluationError::invalid_state, "no energy is left");
  return e / 718;
}

// Speed of sound [m/s].
ansatz::core::Result<double, EvaluationError> speed_of_sound(double e) {
  const auto T = temperature(e);
  if (!T) return T.error();
  return std::sqrt(1.4 * 287 * T.value());
}
//! [result]

//! [simd]
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>

// Dynamic viscosity of air [Pa s] at the temperature T [K], constant below 100 K.
template <class Real>
Real viscosity(Real T) {
  const Real warm = ansatz::core::select(T > 100, T, Real(100));
  return Real(1.458e-6) * warm * ansatz::core::sqrt(warm) / (warm + Real(110.4));
}
//! [simd]

//! [vector]
#include <ansatz/core/vector.hpp>

// The distance between x and y. Overwrites `difference`.
template <ansatz::core::Vector V>
typename V::value_type distance(const V& x, const V& y, V& difference) {
  difference = x - y;
  return difference.norm();
}
//! [vector]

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
    using ansatz::core::Lifetime;
    //! [memory]
    const ansatz::core::Context context;
    ansatz::core::MemoryRegistry registry(context);
    const auto nodes = registry.create_layout({.owned = 6});
    Array u = nodes.create_array<double>(Lifetime::persistent);
    Array result = nodes.create_array<double>(Lifetime::scratch);
    ansatz::core::KernelScratch<Differences> scratch(registry);
    registry.allocate();
    //! [memory]
    u.values()[2] = 1;
    const auto status = add_differences(context, 5, scratch, u, result);
    expect(static_cast<bool>(status));
    const auto values = result.values();
    expect(that % std::vector<double>(values.begin(), values.end()) ==
           std::vector<double>{0, -1, 2, -1, 0, 0});
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") /
      "a row of nodes grows, and keeps its values"_test = [] {
    const ansatz::core::Context context;
    ansatz::core::MemoryRegistry registry(context);
    const auto nodes = registry.create_layout({.owned = 6});
    Array u = nodes.create_array<double>(ansatz::core::Lifetime::persistent);
    registry.allocate();
    u.values()[5] = 3;
    //! [resize]
    registry.resize(nodes, {.owned = 8}, []<class T>(std::span<const T> from, std::span<T> to) {
      std::ranges::copy(from, to.begin());
    });
    //! [resize]
    expect(that % u.values().size() == 8U);
    expect(that % u.values()[5] == 3.0);
    expect(that % u.values()[7] == 0.0);
  };

  tag("fn:ansatz::core::Result") / "a failure of the temperature is passed on"_test = [] {
    const auto good = speed_of_sound(718 * 300);
    expect(static_cast<bool>(good)) << fatal;
    expect(approx(good.value(), 347.2, 0.1));
    const auto bad = speed_of_sound(-1);
    expect(not bad) << fatal;
    expect(that % bad.error().message == "no energy is left"sv);
  };

  tag("fn:ansatz::core::Simd") / "each lane has a viscosity of its own"_test = [] {
    using Real = ansatz::core::Simd<double, 4>;
    const Real got = viscosity(Real([](int lane) { return 50.0 + (100 * lane); }));
    constexpr double tolerance = 1e-20;
    expect(approx(got[0], viscosity(100.0), tolerance));
    expect(approx(got[2], viscosity(250.0), tolerance));
    expect(approx(viscosity(300.0), 1.846e-5, 1e-8)) << "of tables";
  };

  tag("fn:ansatz::core::backend::Serial::for_each") /
      "a loop of one's own doubles numbers"_test = [] {
    std::vector numbers{1.0, 2.0, 3.0};
    //! [context]
    const ansatz::core::Context context;
    //! [context]
    double_all(context, numbers);
    expect(that % numbers == std::vector{2.0, 4.0, 6.0});
  };

  tag("fn:ansatz::core::Vector") / "one function measures small and large vectors"_test = [] {
    using Small = ansatz::linalg::SmallVector<double, 2>;
    Small work;
    expect(that % distance(Small{4, 5}, Small{1, 1}, work) == 5.0);
    const ansatz::core::Context context;
    ansatz::core::MemoryRegistry registry(context);
    const ansatz::linalg::Layout layout(registry.create_layout({.owned = 100}));
    auto x = layout.create_vector<double>(ansatz::core::Lifetime::persistent);
    auto y = layout.create_vector<double>(ansatz::core::Lifetime::persistent);
    auto difference = layout.create_vector<double>(ansatz::core::Lifetime::scratch);
    registry.allocate();
    for (double& value : y.values()) { value = 0.5; }
    expect(that % distance(x, y, difference) == 5.0);
  };
};
}  // namespace

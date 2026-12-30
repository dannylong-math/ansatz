// The code shown in website/src/content/docs/guides/linalg.mdx, between the markers //! [tag].

#include <boost/ut.hpp>

#include "../vector_archetypes.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <span>
#include <string>
#include <utility>
//! [client]
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/vector.hpp>

#include <vector>

namespace core = ansatz::core;
namespace linalg = ansatz::linalg;

// Needs one work vector for each stage of a time step.
class Stepper {
public:
  Stepper(int stages, linalg::Layout<> layout) : stages_(stages), layout_(std::move(layout)) {}

  void create_storage(core::MemoryRegistry<>& /*registry*/) {
    for (int i = 0; i < stages_; ++i) {
      work_.push_back(layout_.create_vector<double>(core::Lifetime::scratch));
    }
  }

private:
  int stages_;
  linalg::Layout<> layout_;
  std::vector<linalg::Vector<double>> work_;
};
//! [client]

//! [algebra]
// Continues a series of solutions in a straight line. Returns the distance to the last one.
template <core::Vector V>
typename V::value_type extrapolate(const V& before_last, const V& last, V& next) {
  next = last - before_last;
  const auto distance = next.norm();
  next += last;
  return distance;
}
//! [algebra]

//! [basis]
#include <ansatz/linalg/basis.hpp>

// Removes from w what it has in common with the first vectors of the basis, one per number in
// `products`. These have length 1 and are at right angles to each other. Afterwards, `products` holds
// what each of them was multiplied by: the dot products with the opposite sign.
template <class T, class S>
void orthogonalize(const linalg::Basis<T>& basis, std::span<double> products,
                   linalg::Vector<S>& w) {
  basis.multi_dot(w, products);
  for (double& product : products) product = -product;
  w.add_scaled_basis(products, basis);
}
//! [basis]

//! [operator]
#include <ansatz/linalg/gmres.hpp>

using Vector = linalg::Vector<double>;
using Evaluation = core::Result<void, core::EvaluationError>;

// One implicit step of heat conduction in a rod whose ends are kept at 0: y = x - c x''.
struct Conduction {
  double c;

  template <class V>
  Evaluation apply(const V& x, V& y) const {
    const auto from = x.values();
    const auto to = y.values();
    for (std::size_t i = 0; i < from.size(); ++i) {
      const double left = i > 0 ? from[i - 1] : 0;
      const double right = i + 1 < from.size() ? from[i + 1] : 0;
      to[i] = from[i] - c * (left - 2 * from[i] + right);
    }
    return core::ok();
  }
};
//! [operator]

#include <ansatz/linalg/conjugate_gradient.hpp>
#include <ansatz/linalg/idr.hpp>

//! [composed]
#include <ansatz/linalg/composed_operators.hpp>

// The heat that each cell stores for each kelvin. Every third cell is of another material.
struct HeatCapacity {
  template <class V>
  Evaluation apply(const V& x, V& y) const {
    const auto from = x.values();
    const auto to = y.values();
    for (std::size_t i = 0; i < from.size(); ++i) to[i] = (i % 3 == 0 ? 2 : 1) * from[i];
    return core::ok();
  }
};
//! [composed]

#include <ansatz/linalg/block_basis.hpp>
#include <ansatz/linalg/block_operator.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/inner_solve.hpp>
#include <ansatz/linalg/kronecker_operator.hpp>
#include <ansatz/linalg/precision_cast.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/sbp/time_slab.hpp>

namespace {
using namespace boost::ut;

const suite<"linalg guide"> linalg_guide_suite = [] {
  tag("fn:ansatz::core::MemoryRegistry") / "all memory comes from one place"_test = [] {
    //! [allocate]
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 100'000, .components = 5}));

    auto u = layout.create_vector<double>(core::Lifetime::persistent);
    Stepper stepper(3, layout);
    registry.connect(stepper, "stepper");

    const core::MemoryReport report = registry.allocate();
    std::puts(to_string(report).c_str());

    for (double& value : u.owned_values()) value = 1.0;
    //! [allocate]
    expect(that % to_string(report) ==
           std::string{"22.9 MiB in total\n"
                       "  (no client): 4.6 MiB persistent, 0.0 MiB scratch, arrays: 1\n"
                       "  stepper: 0.0 MiB persistent, 13.7 MiB scratch, arrays: 3\n"
                       "  spare arrays for changes of size: 4.6 MiB"});
    expect(that % u.values().back() == 1.0);
  };

  tag("fn:ansatz::linalg::Vector") / "a solution is extrapolated"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 4}));
    auto before_last = layout.create_vector<double>(core::Lifetime::persistent);
    auto last = layout.create_vector<double>(core::Lifetime::persistent);
    auto next = layout.create_vector<double>(core::Lifetime::persistent);
    registry.allocate();
    for (double& value : before_last.owned_values()) value = 1.0;
    for (double& value : last.owned_values()) value = 3.0;
    expect(that % extrapolate(before_last, last, next) == 4.0) << "2 in each of 4 values";
    expect(that % next.values()[3] == 5.0);

    const archetype::Vector a({1, 1, 1, 1});  // of another type
    const archetype::Vector b({3, 3, 3, 3});
    archetype::Vector c({0, 0, 0, 0});
    expect(that % extrapolate(a, b, c) == 4.0);
  };

  tag("fn:ansatz::linalg::Basis") / "a vector is orthogonalized"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 4}));
    linalg::Basis basis = layout.create_basis<float>(3);
    auto w = layout.create_vector<double>(core::Lifetime::scratch);
    registry.allocate();
    std::ranges::copy(std::vector{1.0, 1.0, 1.0, 1.0}, w.values().begin());
    basis.set(0, 1 / w.norm(), w);
    std::ranges::copy(std::vector{1.0, 1.0, -1.0, -1.0}, w.values().begin());
    basis.set(1, 1 / w.norm(), w);
    std::ranges::copy(std::vector{5.0, 3.0, 2.0, 2.0}, w.values().begin());
    std::vector<double> products(2);
    orthogonalize(basis, products, w);
    expect(that % products == std::vector{-6.0, -2.0});
    expect(that % std::vector(w.values().begin(), w.values().end()) == std::vector{1.0, -1.0, 0.0, 0.0});
  };

  tag("fn:ansatz::linalg::Gmres::solve") / "a linear system is solved"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 100}));
    auto b = layout.create_vector<double>(core::Lifetime::persistent);
    auto x = layout.create_vector<double>(core::Lifetime::persistent);
    //! [gmres]
    linalg::Gmres solver({.restart = 20, .max_iterations = 200}, layout);
    registry.connect(solver);
    registry.allocate();
    std::ranges::fill(b.values(), 1.0);

    // From x = 0 to a residual of 1e-8 times that at the start.
    if (auto result = solver.solve(Conduction{.c = 10}, b, x, 1e-8 * b.norm()); !result) {
      core::fatal(result.error().message);
    }
    const linalg::LinearSolveStatistics& statistics = solver.last_statistics();
    std::printf("%d iterations, residual %g\n", statistics.step, statistics.residual_norm);
    //! [gmres]
    expect(that % statistics.residual_norm <= 1e-7);
    expect(that % x.values()[50] > 0.9);
  };

  tag("fn:ansatz::linalg::ConjugateGradient") / "a symmetric system is solved"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 100}));
    auto b = layout.create_vector<double>(core::Lifetime::persistent);
    auto x = layout.create_vector<double>(core::Lifetime::persistent);
    //! [conjugate-gradient]
    linalg::ConjugateGradient solver({.max_iterations = 200}, layout);
    registry.connect(solver);
    registry.allocate();
    std::ranges::fill(b.values(), 1.0);

    if (auto result = solver.solve(Conduction{.c = 10}, b, x, 1e-8 * b.norm()); !result) {
      core::fatal(result.error().message);
    }
    //! [conjugate-gradient]
    expect(that % solver.last_statistics().residual_norm <= 1e-7);
    expect(that % x.values()[50] > 0.9);
  };

  tag("fn:ansatz::linalg::Idr") / "a system is solved with few vectors"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 100}));
    auto b = layout.create_vector<double>(core::Lifetime::persistent);
    auto x = layout.create_vector<double>(core::Lifetime::persistent);
    //! [idr]
    linalg::Idr solver({.s = 4, .max_iterations = 200}, layout);
    registry.connect(solver);
    registry.allocate();
    std::ranges::fill(b.values(), 1.0);

    if (auto result = solver.solve(Conduction{.c = 10}, b, x, 1e-8 * b.norm()); !result) {
      core::fatal(result.error().message);
    }
    //! [idr]
    expect(that % solver.last_statistics().residual_norm <= 1e-7);
    expect(that % x.values()[50] > 0.9);
  };

  tag("fn:ansatz::linalg::SumOperator") / tag("fn:ansatz::linalg::PrecisionCast") /
      "operators are built from others"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 100}));
    auto b = layout.create_vector<double>(core::Lifetime::persistent);
    auto x = layout.create_vector<double>(core::Lifetime::persistent);
    registry.allocate();
    std::ranges::fill(b.values(), 1.0);
    const double dt = 0.1;
    //! [sum]
    linalg::ScaledOperator storage(1 / dt, HeatCapacity{});
    linalg::SumOperator a(storage, Conduction{.c = 10}, layout); // needs a work vector
    registry.connect(a);
    //! [sum]

    //! [inner]
    linalg::Gmres outer({}, layout);
    linalg::Gmres<linalg::Vector<float>> inner({.start_from_zero = true}, layout);
    linalg::PrecisionCast preconditioner(
        linalg::InnerSolve({.relative_tolerance = 0.01, .accept_any_progress = true}, inner,
                           Conduction{.c = 1}),
        layout);
    registry.connect(outer);
    registry.connect(inner);
    registry.connect(preconditioner);

    const auto result = outer.solve(a, preconditioner, b, x, 1e-12 * b.norm());
    //! [inner]
    expect(bool(result));
    auto r = layout.create_vector<double>(core::Lifetime::scratch);
    expect(bool(a.apply(x, r)));
    r -= b;
    expect(that % r.norm() <= 1.1e-12 * b.norm());

    storage.set_factor(2 / dt);
    expect(bool(outer.solve(a, preconditioner, b, x, 1e-12 * b.norm())));
    expect(that % x.values()[1] < 1 / (2 / dt));
  };

  tag("fn:ansatz::linalg::BlockVector") / tag("fn:ansatz::linalg::KroneckerOperator") /
      "all nodes of a time slab are solved at once"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 100}));
    const double dt = 0.1;
    //! [blocks]
    constexpr ansatz::sbp::TimeSlab<3> slab; // three points in time, in one step
    const linalg::BlockLayout nodes(layout, slab.node_count);
    auto u = nodes.create_vector<double>(core::Lifetime::persistent);
    auto b = nodes.create_vector<double>(core::Lifetime::scratch);
    registry.allocate();

    // The solution before the slab, here 1 everywhere, is on the right side of the equations.
    for (std::size_t k = 0; k < slab.node_count; ++k) {
      std::ranges::fill(b[k].values(), slab.initial()[k] / dt);
    }
    //! [blocks]

    //! [slab]
    linalg::KroneckerOperator derivative(1 / dt * slab.derivative(), linalg::IdentityOperator(),
                                         layout);
    linalg::SmallMatrix<double, 3, 3> identity;
    for (std::size_t k = 0; k < 3; ++k) identity[k, k] = 1;
    linalg::SumOperator system(
        derivative, linalg::KroneckerOperator(identity, Conduction{.c = 10}, layout), nodes);
    linalg::Gmres solver({}, nodes);
    registry.connect(system);
    registry.connect(solver);

    const auto result = solver.solve(system, b, u, 1e-10 * b.norm());
    //! [slab]
    expect(bool(result)) << fatal;
    // The slowest wave in the rod shrinks by exp(-a t), where a is the smallest eigenvalue.
    const double angle = 3.14159265358979 / 101;
    const double a = 1 + 10 * 2 * (1 - std::cos(angle));
    const auto expect_decay = [&](double step) {
      double before = 0;
      double after = 0;
      for (std::size_t i = 0; i < 100; ++i) {
        const double wave = std::sin(angle * static_cast<double>(i + 1));
        before += wave;
        for (std::size_t k = 0; k < 3; ++k) after += wave * slab.final()[k] * u[k].values()[i];
      }
      expect(approx(after / before, std::exp(-a * step), 1e-7)) << "step=" << step;
    };
    expect_decay(dt);

    b *= 2; // it contains 1 / dt
    derivative.set_matrix(2 / dt * slab.derivative());
    expect(bool(solver.solve(system, b, u, 1e-10 * b.norm())));
    expect_decay(dt / 2);
  };

  tag("fn:ansatz::linalg::BlockOperator") / "a system has one operator for each pair of parts"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 100}));
    registry.allocate();
    //! [grid]
    // Two rods, one after the other in the vector. The second one also gets heat from the first.
    const linalg::BlockLayout rods(layout, 2);
    const Conduction conduction{.c = 10};
    linalg::BlockOperator both(
        rods, linalg::BlockRow(conduction, linalg::ZeroBlock()),
        linalg::BlockRow(linalg::ScaledOperator(-0.5, linalg::IdentityOperator()), conduction));
    registry.connect(both);
    //! [grid]
    auto x = rods.create_vector<double>(core::Lifetime::scratch);
    auto y = rods.create_vector<double>(core::Lifetime::scratch);
    for (auto& rod : x.blocks()) std::ranges::fill(rod.values(), 1.0);
    expect(bool(both.apply(x, y)));
    expect(that % y[0].values()[50] == 1.0);
    expect(that % y[1].values()[50] == 0.5);
    expect(that % y[1].values()[0] == 10.5);
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "the size can change during a run"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 10}));
    auto u = layout.create_vector<double>(core::Lifetime::persistent);
    registry.allocate();
    for (double& value : u.owned_values()) value = 1.0;
    //! [resize]
    // One cell is added at the end, with the value of its neighbor.
    const auto transfer = []<class T>(std::span<const T> from, std::span<T> to) {
      std::ranges::copy(from, to.begin());
      to.back() = from.back();
    };
    registry.resize(layout, {.owned = layout.shape().owned + 1}, transfer);
    //! [resize]
    expect(that % u.owned_values().size() == 11U);
    expect(that % u.owned_values().back() == 1.0);
  };
};
}  // namespace

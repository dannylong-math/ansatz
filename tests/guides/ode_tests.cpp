// The code shown in website/src/content/docs/guides/ode.mdx, between the markers //! [tag].

#include <boost/ut.hpp>

#include <array>
#include <cstdio>
#include <vector>
//! [explicit-residual]
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include <cmath>
#include <cstddef>

namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace ode = ansatz::ode;
using Vector = linalg::Vector<double>;

// The distance between the points of a rod of length 1. Its ends are no unknowns.
double distance(const Vector& u) { return 1 / static_cast<double>(u.values().size() + 1); }

// u'' at a point, with u = 0 at both ends.
double curvature(const Vector& u, std::size_t i) {
  const auto from = u.values();
  const double left = i > 0 ? from[i - 1] : 0;
  const double right = i + 1 < from.size() ? from[i + 1] : 0;
  return (left - 2 * from[i] + right) / (distance(u) * distance(u));
}

// The temperature in a rod where a reaction releases heat: its time derivative is u'' + e^u.
ode::EvaluationResult heating(double /*t*/, const Vector& u, Vector& u_dot) {
  const auto to = u_dot.values(); // 0 before
  for (std::size_t i = 0; i < to.size(); ++i) to[i] += curvature(u, i) + std::exp(u.values()[i]);
  return core::ok();
}
//! [explicit-residual]

//! [limit]
// The largest step for which explicit methods are stable here.
ode::EvaluationResult largest_step(double /*t*/, const Vector& u, double& dt_max) {
  dt_max = 0.5 * distance(u) * distance(u);
  return core::ok();
}
//! [limit]

//! [implicit-residual]
// u_dot - u'' - e^u, which is 0 for the solution
ode::EvaluationResult imbalance(double /*t*/, const Vector& u, const Vector& u_dot, Vector& out) {
  const auto to = out.values();
  for (std::size_t i = 0; i < to.size(); ++i) {
    to[i] += u_dot.values()[i] - curvature(u, i) - std::exp(u.values()[i]);
  }
  return core::ok();
}

// How it changes if u changes by v, and u_dot by v_dot
ode::EvaluationResult imbalance_jvp(double /*t*/, const Vector& u, const Vector& /*u_dot*/,
                                    const Vector& v, const Vector& v_dot, Vector& out) {
  const auto to = out.values();
  for (std::size_t i = 0; i < to.size(); ++i) {
    to[i] += v_dot.values()[i] - curvature(v, i) - std::exp(u.values()[i]) * v.values()[i];
  }
  return core::ok();
}
//! [implicit-residual]

//! [preconditioner]
// Solves the linear system of one node by elimination.
struct Elimination {
  Vector slopes; // of e^u
  Vector pivots;

  ode::EvaluationResult update_state(double /*t*/, const Vector& u, const Vector& /*u_dot*/) {
    const auto to = slopes.values();
    for (std::size_t i = 0; i < to.size(); ++i) to[i] = std::exp(u.values()[i]);
    return core::ok();
  }
  ode::EvaluationResult update_shift(double shift) { // about 1 / (size of the step)
    const double side = 1 / (distance(pivots) * distance(pivots));
    const auto to = pivots.values();
    for (std::size_t i = 0; i < to.size(); ++i) {
      to[i] = shift + 2 * side - slopes.values()[i] - (i > 0 ? side * side / to[i - 1] : 0);
    }
    return core::ok();
  }
  ode::EvaluationResult apply(const Vector& r, Vector& z) const {
    const double side = 1 / (distance(z) * distance(z));
    const auto to = z.values();
    for (std::size_t i = 0; i < to.size(); ++i) {
      to[i] = (r.values()[i] + (i > 0 ? side * to[i - 1] : 0)) / pivots.values()[i];
    }
    for (std::size_t i = to.size() - 1; i-- > 0;) to[i] += side * to[i + 1] / pivots.values()[i];
    return core::ok();
  }
};
//! [preconditioner]

//! [all-nodes]
#include <span>

// Keeps e^u at each node for the products.
struct Setup {
  std::span<Vector> slopes; // one for each node

  // All nodes in one call
  ode::EvaluationResult operator()(std::span<const double> t, std::span<const Vector> u,
                                   std::span<const Vector> /*u_dot*/) const {
    for (std::size_t node = 0; node < t.size(); ++node) {
      const auto to = slopes[node].values();
      for (std::size_t i = 0; i < to.size(); ++i) to[i] = std::exp(u[node].values()[i]);
    }
    return core::ok();
  }
  // A single one
  ode::EvaluationResult operator()(double t, const Vector& u, const Vector& u_dot) const {
    return (*this)(std::span(&t, 1), std::span(&u, 1), std::span(&u_dot, 1));
  }
};
static_assert(ode::SlabJacobianVectorProductSetup<Setup, Vector>);
//! [all-nodes]

// The products that belong to it.
struct Products {
  std::span<const Vector> slopes;

  ode::EvaluationResult operator()(std::span<const double> t, std::span<const Vector> /*u*/,
                                   std::span<const Vector> /*u_dot*/, std::span<const Vector> v,
                                   std::span<const Vector> v_dot, std::span<Vector> out) const {
    for (std::size_t node = 0; node < t.size(); ++node) {
      const auto to = out[node].values();
      for (std::size_t i = 0; i < to.size(); ++i) {
        to[i] += v_dot[node].values()[i] - curvature(v[node], i) -
                 slopes[node].values()[i] * v[node].values()[i];
      }
    }
    return core::ok();
  }
  ode::EvaluationResult operator()(double t, const Vector& u, const Vector& u_dot, const Vector& v,
                                   const Vector& v_dot, Vector& out) const {
    return (*this)(std::span(&t, 1), std::span(&u, 1), std::span(&u_dot, 1), std::span(&v, 1),
                   std::span(&v_dot, 1), std::span(&out, 1));
  }
};
static_assert(ode::SlabJacobianVectorProduct<Products, Vector>);

#include <ansatz/linalg/block_basis.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/nonlin/newton_solver.hpp>

namespace {
using namespace boost::ut;
namespace nonlin = ansatz::nonlin;

struct Rod {
  core::Context<> context;
  core::MemoryRegistry<> registry{context};
  linalg::Layout<> layout{registry.create_layout({.owned = 19})};
  Vector u = layout.create_vector<double>(core::Lifetime::persistent);
};
// With implicit steps, which still need functions for the products and memory.
struct ImplicitRod : Rod {
  using Slab = linalg::BlockVector<Vector>;
  ImplicitRod() {
    newton.add_linear_solver(gmres);
    stepper.add_implicit_residual(imbalance).add_nonlinear_solver(newton);
    registry.connect(gmres);
    registry.connect(newton);
    registry.connect(stepper);
  }
  ode::TimeStepper<Vector> stepper{
      {.end_time = 2, .time_step = 0.1, .method = ode::Method::radau_slab}, layout};
  linalg::Gmres<Slab> gmres{{.start_from_zero = true}, stepper.slab_layout()};
  nonlin::NewtonSolver<Slab> newton{{}, stepper.slab_layout()};
};
// The largest temperature after a long time, from the exact solution of u'' + e^u = 0.
constexpr double highest = 0.14054;
constexpr double tolerance = 1e-4;

const suite<"ode guide"> ode_guide_suite = [] {
  tag("fn:ansatz::ode::TimeStepper::add_explicit_residual") / "explicit steps heat the rod"_test = [] {
    Rod rod;
    auto& [context, registry, layout, u] = rod;
    //! [explicit]
    ode::TimeStepper stepper({.end_time = 2, .time_step = 0.01}, layout);
    stepper.add_explicit_residual(heating).add_time_step_limit(largest_step);
    registry.connect(stepper);
    registry.allocate();

    u.zero(); // the state at the start, and after solve the one at the end
    if (const auto run = stepper.solve(u); !run) std::puts(run.error().message.c_str());
    //! [explicit]
    expect(approx(u.max_norm(), highest, tolerance));
  };

  tag("fn:ansatz::ode::TimeStepper::add_postprocessor") / "steps are checked and watched"_test = [] {
    Rod rod;
    auto& [context, registry, layout, u] = rod;
    ode::TimeStepper stepper({.end_time = 2, .time_step = 0.01}, layout);
    stepper.add_explicit_residual(heating).add_time_step_limit(largest_step);
    std::vector<double> times;
    //! [postprocessors]
    // After each step: a failure undoes the step.
    stepper.add_step_postprocessor([](double /*t*/, const Vector& state) -> ode::EvaluationResult {
      if (state.max_norm() < 1) return core::ok();
      return core::recoverable(core::EvaluationError::invalid_state, "too hot");
    });
    // At the start, and then at 0.5, 1, 1.5 and 2.
    stepper.add_postprocessor(
        [&](double t, const Vector& state) -> ode::EvaluationResult {
          std::printf("t = %g: %g\n", t, state.max_norm());
          times.push_back(t);
          return core::ok();
        },
        core::EveryInterval(0.5));
    //! [postprocessors]
    registry.connect(stepper);
    registry.allocate();
    expect(bool(stepper.solve(u)));
    expect(that % times == std::vector<double>{0, 0.5, 1, 1.5, 2});
  };

  tag("fn:ansatz::ode::TimeStepper::slab_layout") / "implicit steps heat the rod"_test = [] {
    Rod rod;
    auto& [context, registry, layout, u] = rod;
    //! [implicit]
    ode::TimeStepper stepper({.end_time = 2,
                              .time_step = 0.1,
                              .method = ode::Method::radau_slab,
                              .slab_nodes = 2},
                             layout);
    linalg::Gmres gmres({.start_from_zero = true}, stepper.slab_layout());
    nonlin::NewtonSolver newton({}, stepper.slab_layout());
    newton.add_linear_solver(gmres);

    stepper.add_implicit_residual(imbalance).add_jvp(imbalance_jvp).add_nonlinear_solver(newton);
    registry.connect(gmres);
    registry.connect(newton);
    registry.connect(stepper);
    registry.allocate();
    //! [implicit]
    expect(bool(stepper.solve(u)));
    expect(approx(u.max_norm(), highest, tolerance));
    expect(that % stepper.statistics().step == 20U);
  };

  tag("fn:ansatz::ode::TimeStepper::add_preconditioner") / "a preconditioner saves iterations"_test = [] {
    ImplicitRod plain;
    plain.stepper.add_jvp(imbalance_jvp);
    plain.registry.allocate();
    expect(bool(plain.stepper.solve(plain.u)));

    ImplicitRod rod;
    auto& layout = rod.layout;
    auto& stepper = rod.stepper;
    stepper.add_jvp(imbalance_jvp);
    //! [use-preconditioner]
    Elimination elimination{.slopes = layout.create_vector<double>(core::Lifetime::scratch),
                            .pivots = layout.create_vector<double>(core::Lifetime::scratch)};
    stepper.add_preconditioner(elimination);
    //! [use-preconditioner]
    rod.registry.allocate();
    expect(bool(stepper.solve(rod.u)));
    expect(approx(rod.u.max_norm(), highest, tolerance));
    expect(that % (2 * stepper.statistics().linear_iterations) <
           plain.stepper.statistics().linear_iterations);
  };

  tag("fn:ansatz::ode::TimeStepper::add_resize_event") / "the rod gets more points during the run"_test = [] {
    ImplicitRod rod;
    auto& layout = rod.layout;
    auto& registry = rod.registry;
    auto& stepper = rod.stepper;
    std::array slopes{layout.create_vector<double>(core::Lifetime::scratch),
                      layout.create_vector<double>(core::Lifetime::scratch)};
    //! [use-all-nodes]
    stepper.add_jvp_setup(Setup{slopes}).add_jvp(Products{slopes});
    //! [use-all-nodes]
    //! [resize]
    // Halves the distance between the points.
    const auto refine = [&](double /*t*/, Vector& state) -> ode::EvaluationResult {
      const auto points = static_cast<core::LocalIndex>(state.values().size());
      registry.resize(layout, {.owned = 2 * points + 1},
                      []<class T>(std::span<const T> from, std::span<T> to) { // to is 0 before
                        for (std::size_t i = 0; i < from.size(); ++i) {
                          to[2 * i] += from[i] / 2;
                          to[2 * i + 1] = from[i];
                          to[2 * i + 2] += from[i] / 2;
                        }
                      });
      return core::ok();
    };
    stepper.add_resize_event(refine, core::AtTimes{0.5, 1});
    //! [resize]
    registry.allocate();
    expect(bool(stepper.solve(rod.u)));
    expect(that % rod.u.values().size() == 79U);
    expect(approx(rod.u.max_norm(), highest, tolerance / 10));
    expect(that % stepper.statistics().jvp_setup_evaluations <
           stepper.statistics().jvp_evaluations) << "one setup for several products";
  };
};
}  // namespace

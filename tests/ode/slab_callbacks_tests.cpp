#include <boost/ut.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "implicit_setup.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <span>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace ode = ansatz::ode;
using Vector = linalg::Vector<double>;
using Times = std::span<const double>;
using In = std::span<const Vector>;
using Out = std::span<Vector>;

// x' = -(1 + t) x^2 y and y' = -3 y + x, for one node.
const auto node_residual = [](double t, const Vector& u, const Vector& u_dot, Vector& out) -> ode::EvaluationResult {
  const auto x = u.owned_values();
  out.owned_values()[0] += u_dot.owned_values()[0] + (1 + t) * x[0] * x[0] * x[1];
  out.owned_values()[1] += u_dot.owned_values()[1] + 3 * x[1] - x[0];
  return core::ok();
};

// The coefficients of the Jacobian that depend on the state.
struct Slopes {
  Slopes() = default;
  Slopes(double t, const Vector& u)
      : by_x(2 * (1 + t) * u.owned_values()[0] * u.owned_values()[1]),
        by_y((1 + t) * u.owned_values()[0] * u.owned_values()[0]) {}
  void add_product(const Vector& v, const Vector& v_dot, Vector& out) const {
    const auto d = v.owned_values();
    out.owned_values()[0] += v_dot.owned_values()[0] + by_x * d[0] + by_y * d[1];
    out.owned_values()[1] += v_dot.owned_values()[1] + 3 * d[1] - d[0];
  }
  double by_x = 0;
  double by_y = 0;
};

// How often each function was called for one node, and for all nodes of a slab.
struct Calls {
  int node = 0;
  int slab = 0;
};

struct Residual {
  ode::EvaluationResult operator()(double t, const Vector& u, const Vector& u_dot, Vector& out) const {
    ++calls->node;
    return node_residual(t, u, u_dot, out);
  }
  Calls* calls;
};
struct SlabResidual : Residual {
  using Residual::operator();
  ode::EvaluationResult operator()(Times t, In u, In u_dot, Out out) const {
    ++calls->slab;
    ode::EvaluationResult result = core::ok();
    for (std::size_t k = 0; k < t.size(); ++k) {
      result = std::move(result).and_also([&] { return node_residual(t[k], u[k], u_dot[k], out[k]); });
    }
    return result;
  }
};

// Works out the coefficients in each product.
struct Jvp {
  ode::EvaluationResult operator()(double t, const Vector& u, const Vector&, const Vector& v,
                                   const Vector& v_dot, Vector& out) const {
    ++calls->node;
    Slopes(t, u).add_product(v, v_dot, out);
    return core::ok();
  }
  Calls* calls;
};
struct SlabJvp : Jvp {
  using Jvp::operator();
  ode::EvaluationResult operator()(Times t, In u, In, In v, In v_dot, Out out) const {
    ++calls->slab;
    for (std::size_t k = 0; k < t.size(); ++k) { Slopes(t[k], u[k]).add_product(v[k], v_dot[k], out[k]); }
    return core::ok();
  }
};

// Coefficients for the nodes of the last setup, which the products use.
struct Prepared {
  std::vector<Slopes> slopes;
  Calls setup;
  Calls jvp;
};
struct Prepare {
  ode::EvaluationResult operator()(double t, const Vector& u, const Vector&) const {
    ++data->setup.node;
    data->slopes = {Slopes(t, u)};
    return core::ok();
  }
  Prepared* data;
};
struct PrepareSlab : Prepare {
  using Prepare::operator();
  ode::EvaluationResult operator()(Times t, In u, In) const {
    ++data->setup.slab;
    data->slopes.clear();
    for (std::size_t k = 0; k < t.size(); ++k) { data->slopes.emplace_back(t[k], u[k]); }
    return core::ok();
  }
};
struct PreparedJvp {
  ode::EvaluationResult operator()(double, const Vector&, const Vector&, const Vector& v,
                                   const Vector& v_dot, Vector& out) const {
    ++data->jvp.node;
    expect(that % data->slopes.size() == 1U) << "a setup for one node" << fatal;
    data->slopes.front().add_product(v, v_dot, out);
    return core::ok();
  }
  Prepared* data;
};
struct PreparedSlabJvp : PreparedJvp {
  using PreparedJvp::operator();
  ode::EvaluationResult operator()(Times t, In, In, In v, In v_dot, Out out) const {
    ++data->jvp.slab;
    expect(that % data->slopes.size() == t.size()) << "a setup for all nodes" << fatal;
    for (std::size_t k = 0; k < t.size(); ++k) { data->slopes[k].add_product(v[k], v_dot[k], out[k]); }
    return core::ok();
  }
};

// Forms for three nodes only.
struct ThreeNodes : Residual {
  using Residual::operator();
  ode::EvaluationResult operator()(std::span<const double, 3> t, std::span<const Vector, 3> u,
                                   std::span<const Vector, 3> u_dot, std::span<Vector, 3> out) const {
    return SlabResidual{{calls}}(Times(t), In(u), In(u_dot), Out(out));
  }
};

// Generic functions, which are meant for one node: u' = -4 u.
const auto generic_residual = [](auto, const auto& u, const auto& u_dot, auto& out) -> ode::EvaluationResult {
  out += u_dot + 4.0 * u;
  return core::ok();
};
const auto generic_jvp = [](auto, const auto&, const auto&, const auto& v, const auto& v_dot,
                            auto& out) -> ode::EvaluationResult {
  out += v_dot + 4.0 * v;
  return core::ok();
};
const auto generic_setup = [](auto, const auto& u, const auto&) -> ode::EvaluationResult {
  expect(that % u.owned_values().size() == 2U);
  return core::ok();
};
// Any time is right for this one, but not any vector, so its second form counts.
struct AnyTime {
  ode::EvaluationResult operator()(auto, const Vector& u, const Vector& u_dot, Vector& out) const {
    return generic_residual(0, u, u_dot, out);
  }
  ode::EvaluationResult operator()(auto, In u, In u_dot, Out out) const {
    return SlabResidual{{calls}}(std::vector<double>(u.size()), u, u_dot, out);
  }
  Calls* calls;
};
static_assert(not ode::SlabImplicitResidual<decltype(generic_residual), Vector>);
static_assert(not ode::SlabImplicitResidual<decltype(generic_residual), Vector, double, 3>);
static_assert(not ode::SlabJacobianVectorProduct<decltype(generic_jvp), Vector>);
static_assert(not ode::SlabJacobianVectorProductSetup<decltype(generic_setup), Vector>);
static_assert(ode::SlabImplicitResidual<AnyTime, Vector>);

static_assert(ode::SlabImplicitResidual<SlabResidual, Vector>);
static_assert(ode::SlabImplicitResidual<std::reference_wrapper<SlabResidual>, Vector>);
static_assert(ode::SlabImplicitResidual<SlabResidual, Vector, double, 3>);
static_assert(not ode::SlabImplicitResidual<Residual, Vector>);
static_assert(ode::SlabImplicitResidual<ThreeNodes, Vector, double, 3>);
static_assert(not ode::SlabImplicitResidual<ThreeNodes, Vector>);
static_assert(not ode::SlabImplicitResidual<ThreeNodes, Vector, double, 2>);
static_assert(ode::SlabJacobianVectorProduct<SlabJvp, Vector>);
static_assert(ode::SlabJacobianVectorProduct<SlabJvp, Vector, double, 3>);
static_assert(not ode::SlabJacobianVectorProduct<Jvp, Vector>);
static_assert(ode::SlabJacobianVectorProductSetup<PrepareSlab, Vector>);
static_assert(ode::SlabJacobianVectorProductSetup<PrepareSlab, Vector, double, 2>);
static_assert(not ode::SlabJacobianVectorProductSetup<Prepare, Vector>);

// A state at which the residual was computed, with its time derivative.
struct Evaluation {
  double time;
  std::array<double, 2> u;
  std::array<double, 2> u_dot;
  bool operator==(const Evaluation&) const = default;
};
Evaluation evaluation_of(double t, const Vector& u, const Vector& u_dot) {
  return {.time = t,
          .u = {u.owned_values()[0], u.owned_values()[1]},
          .u_dot = {u_dot.owned_values()[0], u_dot.owned_values()[1]}};
}

// The mass depends on the state, and so the Jacobian on u_dot: (2 + x y) x' = -x and y' = -y.
struct Mass {
  ode::EvaluationResult operator()(double t, const Vector& u, const Vector& u_dot, Vector& out) const {
    evaluations->push_back(evaluation_of(t, u, u_dot));
    const auto [time, x, d] = evaluations->back();
    out.owned_values()[0] += (2 + x[0] * x[1]) * d[0] + x[0];
    out.owned_values()[1] += d[1] + x[1];
    return core::ok();
  }
  std::vector<Evaluation>* evaluations;
};
// The setup and the products expect the arguments of a residual, for one node or for all.
struct MassSetup {
  ode::EvaluationResult operator()(double t, const Vector& u, const Vector& u_dot) const {
    ++calls->node;
    expect(std::ranges::contains(*evaluations, evaluation_of(t, u, u_dot))) << "t=" << t;
    return core::ok();
  }
  std::vector<Evaluation>* evaluations;
  Calls* calls;
};
struct MassJvp {
  ode::EvaluationResult operator()(double t, const Vector& u, const Vector& u_dot, const Vector& v,
                                   const Vector& v_dot, Vector& out) const {
    ++calls->node;
    const Evaluation here = evaluation_of(t, u, u_dot);
    expect(std::ranges::contains(*evaluations, here)) << "t=" << t;
    const auto [time, dv, dv_dot] = evaluation_of(t, v, v_dot);
    const auto [x, y] = here.u;
    out.owned_values()[0] += (2 + x * y) * dv_dot[0] + (y * dv[0] + x * dv[1]) * here.u_dot[0] + dv[0];
    out.owned_values()[1] += dv_dot[1] + dv[1];
    return core::ok();
  }
  std::vector<Evaluation>* evaluations;
  Calls* calls;
};
// Adds a form for all nodes, which calls that for one.
template <class F>
struct ForAllNodes : F {
  using F::operator();
  ode::EvaluationResult operator()(Times t, auto... vectors) const {
    ++this->calls->slab;
    for (std::size_t k = 0; k < t.size(); ++k) { F::operator()(t[k], vectors[k]...).ignore(); }
    return core::ok();
  }
};

struct Result {
  std::array<double, 2> end;
  ode::StepStatistics statistics;
};
Result run(ode::Method method, int nodes, auto add) {
  SlabSetup<double> s({.end_time = 1, .time_step = 0.25, .method = method, .slab_nodes = nodes});
  add(s.stepper);
  s.connect_and_start(1, 2);
  expect(static_cast<bool>(s.stepper.solve(s.u)));
  return {.end = {s.u.owned_values()[0], s.u.owned_values()[1]}, .statistics = s.stepper.statistics()};
}
constexpr auto radau_slab = ode::Method::radau_slab;

// The same bits, and the same work of the solvers.
void expect_same(const Result& a, const Result& b) {
  expect(that % a.end[0] == b.end[0]);
  expect(that % a.end[1] == b.end[1]);
  expect(that % a.statistics.nonlinear_iterations == b.statistics.nonlinear_iterations);
  expect(that % a.statistics.linear_iterations == b.statistics.linear_iterations);
}

const suite<"functions for all nodes of a slab"> slab_callbacks_suite = [] {
  tag("fn:ansatz::ode::TimeStepper::add_implicit_residual") / tag("fn:ansatz::ode::SlabImplicitResidual") /
      "a residual for all nodes gives the same result"_test = [](int nodes) {
    Calls single;
    Calls whole;
    Calls jvp;
    const Result a = run(radau_slab, nodes, [&](auto& stepper) {
      stepper.add_implicit_residual(Residual{&single}).add_jvp(Jvp{&jvp});
    });
    const Result b = run(radau_slab, nodes, [&](auto& stepper) {
      stepper.add_implicit_residual(SlabResidual{{&whole}}).add_jvp(Jvp{&jvp});
    });
    expect_same(a, b);
    expect(that % single.slab == 0);
    expect(that % whole.node == 0);
    expect(that % whole.slab > 4);
    expect(that % (nodes * whole.slab) == single.node);
    expect(that % b.statistics.implicit_residual_evaluations == static_cast<std::size_t>(whole.slab));
  } | std::vector{2, 3};

  tag("fn:ansatz::ode::TimeStepper::add_jvp") / tag("fn:ansatz::ode::SlabJacobianVectorProduct") /
      "products for all nodes give the same result"_test = [](int nodes) {
    Calls residual;
    Calls single;
    Calls whole;
    const Result a = run(radau_slab, nodes, [&](auto& stepper) {
      stepper.add_implicit_residual(Residual{&residual}).add_jvp(Jvp{&single});
    });
    const Result b = run(radau_slab, nodes, [&](auto& stepper) {
      stepper.add_implicit_residual(Residual{&residual}).add_jvp(SlabJvp{{&whole}});
    });
    expect_same(a, b);
    expect(that % residual.slab == 0) << "each function on its own";
    expect(that % whole.node == 0);
    expect(that % whole.slab > 4);
    expect(that % (nodes * whole.slab) == single.node);
    expect(that % b.statistics.jvp_evaluations == static_cast<std::size_t>(whole.slab));
  } | std::vector{2, 3};

  // The products use what the setup left behind, so either both work on all nodes or neither.
  tag("fn:ansatz::ode::TimeStepper::add_jvp_setup") / tag("fn:ansatz::ode::SlabJacobianVectorProductSetup") /
      "a setup and its products take the same nodes"_test = [](int nodes) {
    Calls calls;
    const Result plain = run(radau_slab, nodes, [&](auto& stepper) {
      stepper.add_implicit_residual(Residual{&calls}).add_jvp(Jvp{&calls});
    });
    const auto check = [&](auto prepare, auto product, bool is_whole) {
      Prepared data;
      prepare.data = product.data = &data;
      const Result result = run(radau_slab, nodes, [&](auto& stepper) {
        stepper.add_implicit_residual(Residual{&calls}).add_jvp(product).add_jvp_setup(prepare);
      });
      expect_same(plain, result);
      const auto products = static_cast<int>(plain.statistics.jvp_evaluations);
      const auto iterations = static_cast<int>(plain.statistics.nonlinear_iterations);
      expect(that % data.setup.slab == (is_whole ? iterations : 0)) << "once for each state";
      expect(that % data.jvp.slab == (is_whole ? products / nodes : 0));
      expect(that % data.setup.node == (is_whole ? 0 : products));
      expect(that % data.jvp.node == (is_whole ? 0 : products));
      expect(that % result.statistics.jvp_setup_evaluations ==
             static_cast<std::size_t>(is_whole ? iterations : products));
    };
    check(PrepareSlab{}, PreparedSlabJvp{}, true);
    check(Prepare{}, PreparedSlabJvp{}, false);
    check(PrepareSlab{}, PreparedJvp{}, false);
    check(Prepare{}, PreparedJvp{}, false);
  } | std::vector{2, 3};

  tag("fn:ansatz::ode::TimeStepper::add_jvp") / tag("fn:ansatz::ode::TimeStepper::add_jvp_setup") /
      "the Jacobian is that at the time derivative of each node"_test = [](int nodes) {
    std::vector<Evaluation> evaluations;
    Calls calls;
    const Mass mass{&evaluations};
    const MassSetup setup{.evaluations = &evaluations, .calls = &calls};
    const MassJvp product{.evaluations = &evaluations, .calls = &calls};
    const Result a = run(radau_slab, nodes, [&](auto& stepper) {
      stepper.add_implicit_residual(mass).add_jvp_setup(setup).add_jvp(product);
    });
    expect(that % calls.slab == 0);
    expect(that % a.statistics.nonlinear_iterations <= 5 * a.statistics.step) << "converges fast";
    evaluations.clear();
    const Result b = run(radau_slab, nodes, [&](auto& stepper) {
      stepper.add_implicit_residual(mass).add_jvp_setup(ForAllNodes{setup}).add_jvp(ForAllNodes{product});
    });
    expect(that % calls.slab > 4);
    expect_same(a, b);
  } | std::vector{2, 3};

  tag("fn:ansatz::ode::SlabImplicitResidual") / "a form for three nodes is used for three"_test = [] {
    for (const int nodes : {2, 3, 4}) {
      Calls calls;
      Calls jvp;
      run(radau_slab, nodes, [&](auto& stepper) {
        stepper.add_implicit_residual(ThreeNodes{{&calls}}).add_jvp(Jvp{&jvp});
      });
      expect((nodes == 3 ? calls.slab : calls.node) > 4) << "nodes=" << nodes;
      expect(that % (nodes == 3 ? calls.node : calls.slab) == 0) << "nodes=" << nodes;
    }
  };

  tag("fn:ansatz::ode::TimeStepper::add_implicit_residual") / tag("fn:ansatz::ode::TimeStepper::add_jvp") /
      tag("fn:ansatz::ode::TimeStepper::add_jvp_setup") / "generic functions get one node at a time"_test = [] {
    for (const ode::Method method : {ode::Method::backward_euler, radau_slab}) {
      const Result a = run(method, 2, [](auto& stepper) {
        stepper.add_implicit_residual(implicit_entrywise<double>([](double, double u, double u_dot) { return u_dot + 4 * u; }))
            .add_jvp(jvp_entrywise<double>([](double, double, double v, double v_dot) { return v_dot + 4 * v; }));
      });
      const Result b = run(method, 2, [](auto& stepper) {
        stepper.add_implicit_residual(generic_residual).add_jvp(generic_jvp).add_jvp_setup(generic_setup);
      });
      expect_same(a, b);
      expect(that % b.statistics.jvp_setup_evaluations > 0U);
    }
  };

  tag("fn:ansatz::ode::TimeStepper::add_implicit_residual") / tag("fn:ansatz::ode::TimeStepper::add_jvp") /
      "a single node takes the form for one"_test = [] {
    for (const ode::Method method : {ode::Method::backward_euler, radau_slab}) {
      Calls residual;
      Prepared data;
      run(method, 1, [&](auto& stepper) {
        stepper.add_implicit_residual(SlabResidual{{&residual}})
            .add_jvp_setup(PrepareSlab{{&data}})
            .add_jvp(PreparedSlabJvp{{&data}});
      });
      expect(that % residual.node > 4);
      expect(that % (residual.slab + data.setup.slab + data.jvp.slab) == 0);
      expect(that % data.setup.node < data.jvp.node) << "one setup for all products at a state";
    }
  };

  tag("fn:ansatz::ode::TimeStepper::add_implicit_residual") / tag("fn:ansatz::ode::TimeStepper::add_jvp") /
      "set all outputs to zero before each call, unless told not to"_test = [] {
    // Each function notes whether it found zeros.
    struct Checked {
      static bool is_zero(Out out) {
        return std::ranges::all_of(out, [](const Vector& node) { return node.max_norm() == 0; });
      }
      static void clear(Out out) {
        for (Vector& node : out) { node.zero(); }
      }
    };
    struct CheckedResidual : Residual {
      using Residual::operator();
      ode::EvaluationResult operator()(Times t, In u, In u_dot, Out out) const {
        *got_zeros = *got_zeros and Checked::is_zero(out);
        Checked::clear(out);
        return SlabResidual{{calls}}(t, u, u_dot, out);
      }
      bool* got_zeros;
    };
    struct CheckedJvp : Jvp {
      using Jvp::operator();
      ode::EvaluationResult operator()(Times t, In u, In u_dot, In v, In v_dot, Out out) const {
        *got_zeros = *got_zeros and Checked::is_zero(out);
        Checked::clear(out);
        return SlabJvp{{calls}}(t, u, u_dot, v, v_dot, out);
      }
      bool* got_zeros;
    };
    Calls calls;
    bool residual_got_zeros = true;
    bool jvp_got_zeros = true;
    const CheckedResidual residual{{&calls}, &residual_got_zeros};
    const CheckedJvp jvp{{&calls}, &jvp_got_zeros};
    const Result a = run(radau_slab, 2, [&](auto& stepper) { stepper.add_implicit_residual(residual).add_jvp(jvp); });
    expect(residual_got_zeros);
    expect(jvp_got_zeros);
    const Result b = run(radau_slab, 2, [&](auto& stepper) {
      stepper.template add_implicit_residual<ode::Overwrite>(residual).template add_jvp<ode::Overwrite>(jvp);
    });
    expect(not residual_got_zeros);
    expect(not jvp_got_zeros);
    expect_same(a, b);
    expect(that % calls.node == 0);
  };
};
}  // namespace

// The code shown in website/src/content/docs/guides/nonlin.mdx, between the markers //! [tag].

#include <boost/ut.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
//! [equation]
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/nonlin/newton_solver.hpp>

#include <cstddef>

namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace nonlin = ansatz::nonlin;

using Vector = linalg::Vector<double>;
using Evaluation = core::Result<void, core::EvaluationError>;

// The temperature in a rod where a reaction releases heat, the faster the hotter it is:
// -u'' = e^u, with u = 0 at both ends. h is the distance between two points.
struct Reaction {
  double h;
  Vector heating; // e^u, which each product with the Jacobian needs

  // G(u) = -u'' - e^u
  Evaluation residual(const Vector& u, Vector& out) const {
    const auto to = out.values();
    for (std::size_t i = 0; i < to.size(); ++i) to[i] = curvature(u, i) - std::exp(u.values()[i]);
    return core::ok();
  }
  Evaluation jvp_setup(const Vector& u) {
    std::ranges::transform(u.values(), heating.values().begin(), [](double x) { return std::exp(x); });
    return core::ok();
  }
  // G'(u) v = -v'' - e^u v
  Evaluation jvp(const Vector& /*u*/, const Vector& v, Vector& out) const {
    const auto to = out.values();
    for (std::size_t i = 0; i < to.size(); ++i) {
      to[i] = curvature(v, i) - heating.values()[i] * v.values()[i];
    }
    return core::ok();
  }

  [[nodiscard]] double curvature(const Vector& x, std::size_t i) const { // -x''
    const auto from = x.values();
    const double left = i > 0 ? from[i - 1] : 0;
    const double right = i + 1 < from.size() ? from[i + 1] : 0;
    return (2 * from[i] - left - right) / (h * h);
  }
};
//! [equation]

//! [preconditioner]
// Solves for each point alone.
struct PreconditionedReaction : Reaction {
  Vector diagonal;

  Evaluation precondition_setup(const Vector& /*u*/) { // after jvp_setup at the same state
    const auto to = diagonal.values();
    for (std::size_t i = 0; i < to.size(); ++i) to[i] = 2 / (h * h) - heating.values()[i];
    return core::ok();
  }
  Evaluation precondition(const Vector& r, Vector& z) const {
    z.set_quotient(r, diagonal);
    return core::ok();
  }
};
//! [preconditioner]

//! [temperature]
#include <ansatz/core/derivatives.hpp>
#include <ansatz/nonlin/bracketed.hpp>

// The temperature of a gas with the energy e = a T + b T^2.
template <class Real>
nonlin::PointSolveError temperature(const Real& e, const Real& a, const Real& b, Real& T) {
  const auto excess = [&](const Real& at) {
    return core::ValueAndDerivative<Real>{(a + b * at) * at - e, a + Real(2) * b * at};
  };
  return nonlin::solve_increasing(excess, Real(100), Real(5000), T); // T holds the guess
}
//! [temperature]

//! [point-newton]
#include <ansatz/nonlin/point_newton.hpp>

// Two numbers with a given sum of squares and a given product.
template <class Real>
nonlin::PointSolveError split(const Real& squares, const Real& product,
                              linalg::SmallVector<Real, 2>& x) {
  const auto f = [&](const linalg::SmallVector<Real, 2>& at) {
    return nonlin::ValueAndJacobian<Real, 2>{
        .value = {at[0] * at[0] + at[1] * at[1] - squares, at[0] * at[1] - product},
        .jacobian = linalg::SmallMatrix<Real, 2, 2>(
            {{Real(2) * at[0], Real(2) * at[1]}, {at[1], at[0]}})};
  };
  return nonlin::solve_newton(f, x); // x holds the guess
}
//! [point-newton]

namespace {
using namespace boost::ut;

struct Rod {
  core::Context<> context;
  core::MemoryRegistry<> registry{context};
  linalg::Layout<> layout{registry.create_layout({.owned = 99})};
  [[nodiscard]] Vector create() const { return layout.create_vector<double>(core::Lifetime::persistent); }
};
// The largest temperature, from the exact solution of the differential equation.
constexpr double highest = 0.14054;

const suite<"nonlin guide"> nonlin_guide_suite = [] {
  tag("fn:ansatz::nonlin::NewtonSolver") / "solves for the temperature in a rod"_test = [] {
    Rod rod;
    const auto& layout = rod.layout;
    auto& registry = rod.registry;
    //! [solve]
    linalg::Gmres gmres({.start_from_zero = true}, layout);
    nonlin::NewtonSolver solver({.max_step_length = 100}, layout);
    solver.add_linear_solver(gmres);
    registry.connect(gmres);
    registry.connect(solver);

    auto u = layout.create_vector<double>(core::Lifetime::persistent);
    Reaction reaction{.h = 0.01, .heating = layout.create_vector<double>(core::Lifetime::scratch)};
    registry.allocate();

    u.zero(); // the guess
    if (const auto solved = solver.solve(reaction, u); !solved) {
      std::puts(solved.error().message.c_str());
    }
    //! [solve]
    expect(approx(u.max_norm(), highest, 1e-4));
  };

  tag("fn:ansatz::nonlin::RefreshIfOutdated") / "keeps a preconditioner for the next solve"_test = [] {
    Rod rod;
    linalg::Gmres gmres({.restart = 100, .start_from_zero = true}, rod.layout);
    //! [settings]
    nonlin::NewtonSolver solver({.strategy = nonlin::Strategy::line_search,
                                 .residual_tolerance = 1e-8,
                                 .forcing = nonlin::Forcing::choice_2,
                                 .max_step_length = 100},
                                rod.layout);
    solver.set_refresh_schedule(nonlin::RefreshIfOutdated{.max_age = 20, .at_start = false});
    //! [settings]
    solver.add_linear_solver(gmres);
    rod.registry.connect(gmres);
    rod.registry.connect(solver);
    Vector u = rod.create();
    PreconditionedReaction reaction{{.h = 0.01, .heating = rod.create()}, rod.create()};
    rod.registry.allocate();
    for (const int setups : {1, 0}) {
      u.zero();
      expect(bool(solver.solve(reaction, u)));
      expect(approx(u.max_norm(), highest, 1e-4));
      expect(that % solver.last_statistics().preconditioner_setups == setups);
    }
  };

  tag("fn:ansatz::nonlin::solve_increasing") / "finds a temperature"_test = [] {
    double T = 300;
    expect(temperature(1.1e6, 1000.0, 0.1, T) == nonlin::PointSolveError::none);
    expect(approx(T, 1000.0, 1e-6)) << "1000 T + 0.1 T^2 = 1.1e6";
  };

  tag("fn:ansatz::nonlin::solve_newton") / "finds two numbers"_test = [] {
    linalg::SmallVector<double, 2> x{5, 2};
    expect(split(25.0, 12.0, x) == nonlin::PointSolveError::none);
    expect(approx(x[0], 4.0, 1e-10));
    expect(approx(x[1], 3.0, 1e-10));
  };
};
}  // namespace

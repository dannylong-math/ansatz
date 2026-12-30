#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/block_basis.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/composed_operators.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/kronecker_operator.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/nonlin/nonlinear_solver.hpp>
#include <ansatz/sbp/time_slab.hpp>

#include "../child_process.hpp"
#include "../recording_backend.hpp"
#include "block_problems.hpp"
#include "krylov_problems.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace nonlin = ansatz::nonlin;
namespace sbp = ansatz::sbp;
using core::Lifetime;
using linalg::IdentityOperator;
using linalg::SmallMatrix;
using Vector = linalg::Vector<double>;
using BlockVector = linalg::BlockVector<Vector>;

// Vectors of 2 values, alone and in `count` blocks.
template <core::Backend B = core::backend::Serial>
struct Blocks {
  explicit Blocks(int count) : layout(one, count) { registry.allocate(); }

  [[nodiscard]] auto create(const std::vector<double>& numbers) const {
    auto x = layout.template create_vector<double>(Lifetime::persistent);
    set_numbers(x, numbers);
    return x;
  }

  core::Context<B> context{B()};
  core::MemoryRegistry<B> registry{context};
  linalg::Layout<B> one{registry.create_layout({.owned = 2})};
  linalg::BlockLayout<linalg::Layout<B>> layout;
};

Matrix small() { return {{{1, 2}, {3, 5}}}; }

template <class A>
concept HasAfterResize = requires(A& a) { a.after_resize(); };
using Two = SmallMatrix<double, 2, 2>;
static_assert(HasAfterResize<linalg::KroneckerOperator<Two, CountsResizes, Vector>>);
static_assert(not HasAfterResize<linalg::KroneckerOperator<Two, CountsResizes&, Vector>>);

// Fails, but counts how often it is applied.
struct Failing {
  int applications = 0;
  Evaluation apply(const Vector& /*x*/, Vector& y) {
    y.zero();
    return core::recoverable(core::EvaluationError::invalid_state, std::to_string(++applications));
  }
};

// The slab equations of u' = -u^3 for each value, with u = 1 before the slab.
template <std::size_t N>
struct Decay {
  using Dt = linalg::KroneckerOperator<SmallMatrix<double, N, N>, IdentityOperator, Vector>;
  double dt;
  Dt& derivative;
  std::vector<double> state{};

  Evaluation residual(const BlockVector& u, BlockVector& out) {
    auto result = derivative.apply(u, out);
    for (std::size_t k = 0; k < N; ++k) {
      for (std::size_t i = 0; i < 2; ++i) {
        const double x = u[k].values()[i];
        out[k].values()[i] += x * x * x - sbp::TimeSlab<N>().initial()[k] / dt;
      }
    }
    return result;
  }
  Evaluation jvp_setup(const BlockVector& u) {
    state = numbers_of(u);
    return core::ok();
  }
  Evaluation jvp(const BlockVector& /*u*/, const BlockVector& v, BlockVector& out) {
    auto result = derivative.apply(v, out);
    for (std::size_t k = 0; k < N; ++k) {
      for (std::size_t i = 0; i < 2; ++i) { out[k].values()[i] += 3 * state[2 * k + i] * state[2 * k + i] * v[k].values()[i]; }
    }
    return result;
  }
};

// The value at the end of a slab.
template <std::size_t N>
double at_end(const BlockVector& u, std::size_t i) {
  double sum = 0;
  for (std::size_t k = 0; k < N; ++k) { sum += sbp::TimeSlab<N>().final()[k] * u[k].values()[i]; }
  return sum;
}

const suite<"kronecker operator"> kronecker_operator_suite = [] {
  tag("fn:ansatz::linalg::KroneckerOperator::apply") / "is the matrix of all products"_test = [] {
    Blocks<> v(3);
    const linalg::BlockLayout two(v.one, 2);
    const auto x = v.create({1, 10, 100, 1000, 10000, 100000});
    auto y = two.create_vector<double>(Lifetime::scratch);
    Matrix a = small();
    linalg::KroneckerOperator both(SmallMatrix<double, 2, 3>({{2, 0, -1}, {1, 3, 4}}), a, v.one);
    v.registry.connect(both, "both");
    expect(bool(both.apply(x, y)));
    const Matrix whole{{{2, 4, 0, 0, -1, -2}, {6, 10, 0, 0, -3, -5}, {1, 2, 3, 6, 4, 8}, {3, 5, 9, 15, 12, 20}}};
    expect(that % numbers_of(y) == product(whole, numbers_of(x)));
    expect(that % a.applications == 2) << "once for each row";
    expect(that % v.registry.report().clients.back().arrays == 1U) << "a single block";
  };

  tag("fn:ansatz::linalg::KroneckerOperator::set_matrix") / "the matrix can change without connecting again"_test = [] {
    Blocks<> v(2);
    const auto x = v.create({1, 10, 100, 1000});
    auto y = v.create({7, 7, 7, 7});
    linalg::KroneckerOperator both(Two({{1, 0}, {0, 1}}), small(), v.one);
    v.registry.connect(both);
    both.set_matrix(Two({{0, 2}, {0, 0}}));
    expect(bool(both.apply(x, y)));
    expect(that % numbers_of(y) == std::vector{4200.0, 10600.0, 0.0, 0.0});
  };

  tag("fn:ansatz::linalg::IdentityOperator") / "with it, each block is one loop and needs no memory"_test = [] {
    Blocks<RecordingBackend> v(3);
    const auto x = v.create({1, 10, 100, 1000, 10000, 100000});
    auto y = v.create({7, 7, 7, 7, 7, 7});
    linalg::KroneckerOperator derivative(SmallMatrix<double, 3, 3>({{1, 2, 3}, {0, 1, 0}, {-1, 0, 1}}),
                                         IdentityOperator(), v.one);
    const auto& log = *v.context.backend().log;
    const int loops = log.loops;
    expect(bool(derivative.apply(x, y))) << "it need not be connected";
    expect(that % (log.loops - loops) == 3);
    expect(that % numbers_of(y) == std::vector{30201.0, 302010.0, 100.0, 1000.0, 9999.0, 99990.0});
    v.registry.connect(derivative, "derivative");
    expect(that % v.registry.report().clients.back().client == std::string("derivative"));
    expect(that % v.registry.report().clients.back().arrays == 0U);

    expect(bool(IdentityOperator().apply(x, y)));
    expect(that % numbers_of(y) == numbers_of(x));
  };

  tag("fn:ansatz::linalg::KroneckerOperator::apply") / "copies nothing for a row of the unit matrix"_test = [] {
    Blocks<RecordingBackend> v(2);
    const auto x = v.create({1, 10, 100, 1000});
    auto y = v.create({7, 7, 7, 7});
    linalg::KroneckerOperator same(Two({{0, 1}, {1, 0}}), small(), v.one);
    v.registry.connect(same);
    const auto& log = *v.context.backend().log;
    const int before = log.loops + log.copies;
    expect(bool(same.apply(x, y)));
    expect(that % (log.loops + log.copies) == before) << "the matrix uses no loops of the backend";
    expect(that % numbers_of(y) == std::vector{2100.0, 5300.0, 21.0, 53.0});
  };

  tag("fn:ansatz::linalg::KroneckerOperator") / "works in float"_test = [] {
    Blocks<> v(2);
    auto x = v.layout.create_vector<float>(Lifetime::scratch);
    auto y = v.layout.create_vector<float>(Lifetime::scratch);
    set_numbers(x, std::vector<double>{1, 10, 100, 1000});
    linalg::KroneckerOperator<Two, Matrix, linalg::Vector<float>> both(Two({{1, 1}, {0, 2}}), small(), v.one);
    v.registry.connect(both);
    expect(bool(both.apply(x, y)));
    expect(that % numbers_of(y) == std::vector{2121.0, 5353.0, 4200.0, 10600.0});
  };

  tag("fn:ansatz::linalg::KroneckerOperator") / "a temporary part is owned, connected and told of a resize"_test = [] {
    Blocks<> v(2);
    auto x = v.create({1, 10, 100, 1000});
    auto y = v.create({7, 7, 7, 7});
    int resizes = 0;
    linalg::KroneckerOperator both(Two({{1, 1}, {0, 2}}),
                                   linalg::SumOperator(CountsResizes{&resizes}, CountsResizes{&resizes}, v.one),
                                   v.one);
    v.registry.connect(both, "both");
    expect(that % v.registry.report().clients.back().arrays == 2U) << "one of its own, one of the sum";
    v.registry.resize(v.one, {.owned = 50}, []<class T>(std::span<const T> from, std::span<T> to) {
      for (T& value : to) { value = from.front(); }
    });
    expect(that % resizes == 2);
    expect(bool(both.apply(x, y)));
    expect(that % y[0].values()[49] == 202.0);
    expect(that % y[1].values()[49] == 400.0);
  };

  tag("fn:ansatz::linalg::KroneckerOperator::apply") / "all rows are computed after a failure"_test = [] {
    Blocks<> v(2);
    const auto x = v.create({1, 10, 100, 1000});
    auto y = v.create({7, 7, 7, 7});
    Failing a;
    linalg::KroneckerOperator both(Two({{1, 1}, {0, 2}}), a, v.one);
    v.registry.connect(both);
    const auto result = both.apply(x, y);
    expect(not result) << fatal;
    expect(that % result.error().message == std::string("1")) << "the first failure";
    expect(that % a.applications == 2);
  };

  tag("fn:ansatz::linalg::KroneckerOperator::apply") / "says what is wrong"_test = [] {
    Blocks<> v(2);
    const auto x = v.create({1, 10, 100, 1000});
    auto y = v.create({7, 7, 7, 7});
    linalg::KroneckerOperator unconnected(Two({{1, 1}, {0, 2}}), small(), v.one);
    expect(throws<core::FatalError>([&] { unconnected.apply(x, y).ignore(); }));
    expect_asserts("as many blocks as", [] {
      Blocks<> w(3);
      const auto from = w.create({1, 1, 1, 1, 1, 1});
      auto to = w.create({1, 1, 1, 1, 1, 1});
      linalg::KroneckerOperator(Two({{1, 1}, {0, 2}}), IdentityOperator(), w.one).apply(from, to).ignore();
    });
  };

  // u' = -A u for a diagonal A. With two Radau nodes, a step multiplies a value by the known function
  // R(z) = (1 + z / 3) / (1 - 2 z / 3 + z^2 / 6), where z = -a dt.
  tag("fn:ansatz::linalg::KroneckerOperator") / "a linear time slab is solved"_test = [] {
    constexpr sbp::TimeSlab<2> slab;
    Blocks<> v(2);
    auto b = v.create({0, 0, 0, 0});
    auto u = v.create({0, 0, 0, 0});
    linalg::KroneckerOperator derivative(slab.derivative(), diagonal({1, 1}), v.one);  // times a mass matrix
    linalg::SumOperator system(
        derivative, linalg::KroneckerOperator(Two({{1, 0}, {0, 1}}), diagonal({0.5, 4}), v.one), v.layout);
    linalg::Gmres solver({}, v.layout);
    v.registry.connect(derivative);
    v.registry.connect(system);
    v.registry.connect(solver);
    for (const double dt : {1.0, 0.25}) {
      derivative.set_matrix(1 / dt * slab.derivative());
      const auto start = slab.initial();
      set_numbers(b, std::vector{start[0] / dt, start[0] / dt, start[1] / dt, start[1] / dt});  // u = 1 before
      expect(bool(solver.solve(system, b, u, 1e-13)));
      for (const std::size_t i : {0U, 1U}) {
        const double z = -dt * (i == 0 ? 0.5 : 4);
        expect(approx(at_end<2>(u, i), (1 + z / 3) / (1 - 2 * z / 3 + z * z / 6), 1e-12)) << "dt=" << dt << "i=" << i;
      }
    }
  };

  tag("fn:ansatz::linalg::KroneckerOperator") / tag("fn:ansatz::nonlin::NewtonSolver::solve") /
      "a nonlinear time slab has the order of its nodes"_test = [] {
    const auto error_after = [](double dt) {
      Blocks<> v(3);
      auto u = v.create(std::vector(6, 1.0));
      const auto matrix = 1 / dt * sbp::TimeSlab<3>().derivative();
      linalg::KroneckerOperator derivative(matrix, IdentityOperator(), v.one);
      linalg::Gmres gmres({.start_from_zero = true}, v.layout);
      nonlin::NewtonSolver solver({.residual_tolerance = 1e-12, .step_tolerance = 0}, v.layout);
      solver.add_linear_solver(gmres);
      v.registry.connect(gmres);
      v.registry.connect(solver);
      expect(bool(solver.solve(Decay<3>{.dt = dt, .derivative = derivative}, u)));
      return std::abs(at_end<3>(u, 1) - 1 / std::sqrt(1 + 2 * dt));
    };
    const double order = std::log2(error_after(0.05) / error_after(0.025)) - 1;
    expect(that % order > 4.5) << "it is 2 n - 1 = 5";
    expect(that % order < 5.5);
  };
};
}  // namespace

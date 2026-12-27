// Derivatives of functions that solve small systems, compared with differences of their values.
//
// Several programs run these tests, each built with other options of the compiler, see
// CMakeLists.txt: Enzyme's mistakes show only for some of them.
#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_lu.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include "small_support.hpp"

#include <cmath>
#include <cstddef>
#include <tuple>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using ansatz::linalg::SmallLU;
using ansatz::linalg::SmallMatrix;
using ansatz::linalg::SmallVector;
using small_support::in_one_lane;
using small_support::lane;
using small_support::lanes;
using small_support::set_lane;

using types = std::tuple<double, core::Simd<double, 2>, core::Simd<double, 4>>;

// Needs row exchanges, of other rows in each lane. The compiler does not know the numbers.
template <class T, std::size_t N>
SmallMatrix<T, N, N> sample_matrix() {
  SmallMatrix<T, N, N> a;
  for (int l = 0; l < lanes<T>; ++l) {
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t j = 0; j < N; ++j) {
        const bool large = (i + 1 + static_cast<std::size_t>(l)) % N == j;
        const volatile double number = large ? 4 : std::sin(1.0 + 2.3 * i + 1.7 * j + l);
        set_lane(a[i, j], l, number);
      }
    }
  }
  return a;
}

template <class T, std::size_t N>
SmallVector<T, N> sample_vector(double first) {
  SmallVector<T, N> x;
  for (int l = 0; l < lanes<T>; ++l) {
    for (std::size_t i = 0; i < N; ++i) {
      const volatile double number = first + 0.35 * i + 0.1 * l;
      set_lane(x[i], l, number);
    }
  }
  return x;
}

// The matrix with each number multiplied by another function of p.
template <class T, std::size_t N>
SmallMatrix<T, N, N> scaled(SmallMatrix<T, N, N> a, const SmallVector<T, N>& p) {
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) { a[i, j] *= 1 + T(0.1) * p[i] * p[j]; }
  }
  return a;
}

// Three functions of N numbers.

template <class T, std::size_t N>
struct Samples {
  SmallMatrix<T, N, N> a = sample_matrix<T, N>();
  SmallVector<T, N> b = sample_vector<T, N>(1);
};

template <class T, std::size_t N>
struct OneSolve : Samples<T, N> {
  T operator()(const SmallVector<T, N>& p) const {
    SmallLU<T, N> lu;
    static_cast<void>(lu.factorize(scaled(this->a, p)));
    SmallVector<T, N> x;
    lu.solve(this->b, x);
    return x.dot(x) + x[0];
  }
};

// Reuses the vectors and the factorization of the step before.
template <class T, std::size_t N>
struct SolveInEachStep : Samples<T, N> {
  T operator()(const SmallVector<T, N>& p) const {
    SmallMatrix<T, N, N> m = scaled(this->a, p);
    SmallVector<T, N> x = this->b;
    SmallLU<T, N> lu;
    for (int step = 0; step < 2; ++step) {
      if (core::any_of(lu.factorize(m))) { return T(0); }
      SmallVector<T, N> y;
      lu.solve(x, y);
      for (std::size_t i = 0; i < N; ++i) { x[i] = y[i] * p[i] + this->b[i]; }
      m[0, 0] += T(0.01) * x[1];
    }
    return x.dot(this->b);
  }
};

// Each right side is made from the solution before, in place.
template <class T, std::size_t N>
struct OneMatrixSeveralSolves : Samples<T, N> {
  T operator()(const SmallVector<T, N>& p) const {
    SmallLU<T, N> lu;
    static_cast<void>(lu.factorize(scaled(this->a, p)));
    SmallVector<T, N> x = this->b;
    T sum = 0;
    for (int k = 1; k <= 3; ++k) {
      lu.solve(x, x);
      sum += k * x.dot(p);
      x[0] += p[1];
    }
    return sum;
  }
};

template <class T, std::size_t N>
void expect_close(const SmallVector<T, N>& got, const SmallVector<T, N>& want, double tolerance) {
  for (int l = 0; l < lanes<T>; ++l) {
    for (std::size_t i = 0; i < N; ++i) {
      const double expected = lane(want[i], l);
      expect(approx(lane(got[i], l), expected, tolerance * (1 + std::abs(expected))))
          << "N=" << N << "lane=" << l << "i=" << i;
    }
  }
}

// The derivative of f along d, from values on both sides.
template <class T, std::size_t N>
auto difference(const auto& f, const SmallVector<T, N>& p, const SmallVector<T, N>& d) {
  using Y = decltype(f(p));
  const auto at = [&](double step) { return f(SmallVector<T, N>(p + T(step) * d)); };
  constexpr double h = 1e-3;
  const Y near = at(h) - at(-h);
  const Y far = at(2 * h) - at(-2 * h);
  return Y(T(8 / (12 * h)) * near - T(1 / (12 * h)) * far);
}

template <class T, std::size_t N>
void check_derivatives(const auto& f) {
  const auto p = sample_vector<T, N>(0.4);
  const auto slopes = [&](const SmallVector<T, N>& at) { return core::gradient(f, at); };
  SmallVector<T, N> forward;
  SmallVector<T, N> differences;
  for (std::size_t j = 0; j < N; ++j) {
    SmallVector<T, N> d;
    d[j] = 1;
    forward[j] = core::jvp(f, p, d).derivative;
    differences[j] = difference(f, p, d);
  }
  expect_close(slopes(p), differences, 1e-7);
  expect_close(forward, differences, 1e-7);

  const auto d = sample_vector<T, N>(-0.5);
  const SmallVector<T, N> second = difference(slopes, p, d);
  expect_close(core::jvp(slopes, p, d).derivative, second, 1e-7);
}

const suite<"solve derivatives"> solve_derivatives_suite = [] {
  tag("fn:ansatz::linalg::SmallLU") / tag("fn:ansatz::core::gradient") /
      tag("fn:ansatz::core::jvp") / "of one solve"_test = []<class T>() {
    check_derivatives<T, 2>(OneSolve<T, 2>());
    check_derivatives<T, 3>(OneSolve<T, 3>());
  } | types{};

  // Here Enzyme can lose track of the types, and then does not compile.
  tag("fn:ansatz::linalg::SmallLU") / tag("fn:ansatz::core::gradient") /
      tag("fn:ansatz::core::jvp") / "of one solve with more equations"_test = [] {
    check_derivatives<core::Simd<double, 2>, 5>(OneSolve<core::Simd<double, 2>, 5>());
    check_derivatives<core::Simd<double, 2>, 8>(OneSolve<core::Simd<double, 2>, 8>());
  };

  tag("fn:ansatz::linalg::SmallLU") / tag("fn:ansatz::core::gradient") /
      tag("fn:ansatz::core::jvp") / "of solves in a loop"_test = []<class T>() {
    check_derivatives<T, 3>(SolveInEachStep<T, 3>());
  } | types{};

  tag("fn:ansatz::linalg::SmallLU::solve") / tag("fn:ansatz::core::gradient") /
      tag("fn:ansatz::core::jvp") / "of several solves with one matrix"_test = []<class T>() {
    check_derivatives<T, 2>(OneMatrixSeveralSolves<T, 2>());
  } | types{};

  tag("fn:ansatz::linalg::SmallLU") / tag("fn:ansatz::core::gradient") /
      tag("fn:ansatz::core::jvp") / "are not finite where the matrix is singular"_test =
      []<class T>() {
        for (int where = 0; where < lanes<T>; ++where) {
          // (1 2; 2 2p) x = (1, p) is singular at p = 2, and has solutions there.
          const T p = in_one_lane<T>(2, where, 3);
          const auto f = [](const T& at) {
            const SmallMatrix<T, 2, 2> a({{1, 2}, {2, 2 * at}});
            SmallLU<T, 2> lu;
            static_cast<void>(lu.factorize(a));
            SmallVector<T, 2> x;
            lu.solve({1, at}, x);
            return x[0] + x[1];
          };
          const auto forward = core::is_finite(core::jvp(f, p, T(1)).derivative);
          const auto backward = core::is_finite(core::gradient(f, p));
          for (int l = 0; l < lanes<T>; ++l) {
            expect(that % lane(forward, l) == (l != where)) << "lane=" << l;
            expect(that % lane(backward, l) == (l != where)) << "lane=" << l;
          }
        }
      } | types{};
};
}  // namespace

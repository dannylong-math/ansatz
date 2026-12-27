// Derivatives of functions that use captured vectors, which are constant, together with vectors
// that they calculate.
//
// Several programs run these tests, each built with other options of the compiler, see
// CMakeLists.txt: Enzyme's mistakes show only for some of them.
#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include "small_support.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using ansatz::linalg::SmallMatrix;
using ansatz::linalg::SmallVector;
using small_support::lane;
using small_support::lanes;
using small_support::set_lane;

constexpr std::size_t size = 3;
constexpr double tolerance = 1e-13;

using types = std::tuple<double, core::Simd<double, 4>>;
template <class T>
using Vector = SmallVector<T, size>;

// Numbers of which the compiler knows nothing, others in each lane.
template <class T>
Vector<T> sample(double first) {
  Vector<T> x;
  for (int l = 0; l < lanes<T>; ++l) {
    for (std::size_t i = 0; i < size; ++i) {
      const volatile double number = first + 0.5 * static_cast<double>(i) + l;
      set_lane(x[i], l, number);
    }
  }
  return x;
}

template <class T>
void expect_close(const Vector<T>& got, const Vector<T>& want) {
  for (int l = 0; l < lanes<T>; ++l) {
    for (std::size_t i = 0; i < size; ++i) {
      const double expected = lane(want[i], l);
      expect(approx(lane(got[i], l), expected, tolerance * (1 + std::abs(expected))))
          << "lane=" << l << "i=" << i;
    }
  }
}

// Expects this gradient of f, and that f's captured vector stays as it is.
template <class T>
void check_gradient(const auto& f, const Vector<T>& x, const Vector<T>& want,
                    const Vector<T>& captured) {
  const Vector<T> before = captured;
  expect_close(core::gradient(f, x), want);
  expect_close(captured, before);
}

template <class T>
void check_jvp(const auto& f, const Vector<T>& x, const Vector<T>& want) {
  Vector<T> forward;
  for (std::size_t j = 0; j < size; ++j) {
    Vector<T> direction;
    direction[j] = 1;
    forward[j] = core::jvp(f, x, direction).derivative;
  }
  expect_close(forward, want);
}

const suite<"captured vectors"> captured_vectors_suite = [] {
  tag("fn:ansatz::core::jacobian") / tag("fn:ansatz::linalg::SmallVector") /
      "the jacobian of a residual is the matrix"_test = []<class T>() {
        const SmallMatrix<T, size, size> a({{5, 1, 2}, {3, 6, 1}, {2, 4, 7}});
        const auto r = sample<T>(3);
        const auto residual = [&](const Vector<T>& x) { return Vector<T>(a * x - r); };
        const SmallMatrix slopes = core::jacobian(residual, sample<T>(1));
        for (std::size_t i = 0; i < size; ++i) {
          for (std::size_t j = 0; j < size; ++j) {
            expect(core::all_of(slopes[i, j] == a[i, j])) << i << j;
          }
        }
      } | types{};

  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") /
      tag("fn:ansatz::linalg::SmallVector") / "of a sum of several vectors"_test = []<class T>() {
        const auto r = sample<T>(3);
        const auto f = [&](const Vector<T>& x) {
          const Vector<T> y = 2 * x;
          const Vector<T> sum = y + r - 2 * r + x + 3 * r;  // 3 x + 2 r
          return sum.dot(sum);
        };
        const auto x = sample<T>(1);
        const Vector<T> want = 18 * x + 12 * r;
        check_gradient(f, x, want, r);
        check_jvp(f, x, want);
      } | types{};

  tag("fn:ansatz::core::select") / tag("fn:ansatz::core::jacobian") /
      "of an upwind flux with a captured inflow"_test = []<class T>() {
        const auto inflow = sample<T>(3);
        const auto x = sample<T>(1);
        for (const double sign : {-1.0, 1.0}) {
          const volatile double hidden = sign;
          const T velocity = T(hidden);
          const auto flux = [&](const Vector<T>& u) {
            Vector<T> f;
            for (std::size_t i = 0; i < size; ++i) {
              const T upwind = core::select(velocity > 0, inflow[i], u[i]);
              f[i] = velocity * upwind * upwind;
            }
            return f;
          };
          const auto slopes = core::jacobian(flux, x);
          for (std::size_t i = 0; i < size; ++i) {
            Vector<T> row;
            for (std::size_t j = 0; j < size; ++j) { row[j] = slopes[i][j]; }
            Vector<T> want;
            want[i] = sign > 0 ? T(0) : T(-2 * x[i]);
            expect_close(row, want);
          }
        }
      } | types{};

  tag("fn:ansatz::linalg::select") / tag("fn:ansatz::core::gradient") /
      tag("fn:ansatz::core::jvp") / "of a choice between a captured vector and others"_test = []<class T>() {
        const auto r = sample<T>(3);
        const auto x = sample<T>(1);
        for (const double sign : {-1.0, 1.0}) {
          const volatile double hidden = sign;
          const T number = T(hidden);
          const auto f = [&](const Vector<T>& at) {
            const Vector<T> either = select(number > 0, r, at);
            const Vector<T> other = select(number > 0, at, r);
            return either.dot(either) + 3 * other.dot(r);
          };
          const Vector<T> want = sign > 0 ? Vector<T>(3 * r) : Vector<T>(2 * x);
          check_gradient(f, x, want, r);
          check_jvp(f, x, want);
        }
      } | types{};

  // Not with `jvp`, which needs `select` for this, see derivatives.hpp.
  tag("fn:ansatz::core::gradient") / "of a function that chooses between vectors"_test =
      []<class T>() {
        const auto r = sample<T>(3);
        const auto x = sample<T>(1);
        for (const bool captured : {false, true}) {
          const volatile bool hidden = captured;
          const bool use_captured = hidden;
          const auto f = [&](const Vector<T>& at) {
            const Vector<T>& chosen = use_captured ? r : at;
            return chosen.dot(r) + at.dot(at);
          };
          check_gradient(f, x, use_captured ? Vector<T>(2 * x) : Vector<T>(2 * x + r), r);
        }
      } | types{};

  tag("fn:ansatz::core::gradient") / "of a loop over pointers to vectors"_test =
      []<class T>() {
        const auto r = sample<T>(3);
        const volatile std::size_t hidden = 4;
        const std::size_t count = hidden;
        const auto f = [&](const Vector<T>& x) {
          const Vector<T> y = 2 * x;
          const std::array<const Vector<T>*, 2> vectors{&y, &r};
          T sum = 0;
          for (std::size_t k = 0; k < count; ++k) { sum += vectors[k % 2]->dot(*vectors[k % 2]); }
          return sum;  // 2 (4 x . x + r . r)
        };
        const auto x = sample<T>(1);
        check_gradient(f, x, Vector<T>(16 * x), r);
      } | types{};
};
}  // namespace

#include <boost/ut.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include "../allocation_counter.hpp"
#include "../child_process.hpp"
#include "small_support.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <tuple>
#include <type_traits>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using ansatz::linalg::SmallMatrix;
using ansatz::linalg::SmallVector;
using core::Simd;
using small_support::all_types;
using small_support::lane;
using small_support::lanes;
using small_support::set_lane;

static_assert(sizeof(SmallMatrix<double, 2, 3>) == 6 * sizeof(double));
static_assert(std::is_trivially_copyable_v<SmallMatrix<Simd<float, 4>, 2, 3>>);
static_assert(std::semiregular<SmallMatrix<double, 2, 3>>);
static_assert(not std::convertible_to<SmallMatrix<double, 2, 2>, SmallMatrix<float, 2, 2>>);

// Each number has to be given.
template <class Matrix>
concept TakesTwoRows = requires { Matrix({{1, 2, 3}, {4, 5, 6}}); };
static_assert(TakesTwoRows<SmallMatrix<double, 2, 3>>);
static_assert(TakesTwoRows<SmallMatrix<Simd<float, 4>, 2, 3>>);
static_assert(not TakesTwoRows<SmallMatrix<double, 3, 3>>);
static_assert(not TakesTwoRows<SmallMatrix<double, 2, 4>>);

// Usable at compile time, such as for the matrices of a method.
constexpr SmallMatrix numbered({{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}});
static_assert(std::same_as<decltype(numbered), const SmallMatrix<double, 2, 3>>);
static_assert(numbered[1, 0] == 4.0);
static_assert((numbered * SmallVector{1.0, 0.0, -2.0})[1] == -8.0);

const suite<"small matrix"> small_matrix_suite = [] {
  tag("fn:ansatz::linalg::SmallMatrix::apply") / "multiplies a vector"_test = []<class T>() {
    const SmallMatrix<T, 2, 3> a({{1, 2, 3}, {4, 5, 6}});
    const SmallVector<T, 3> x{1, 0, -2};
    SmallVector<T, 2> y{100, 100};
    expect(that % count_allocations([&] { y = a * x; }) == 0);
    expect(core::all_of(y[0] == -5 && y[1] == -8));
    y = {};
    expect(that % count_allocations([&] { expect(static_cast<bool>(a.apply(x, y))); }) == 0);
    expect(core::all_of(y[0] == -5 && y[1] == -8));
  } | all_types{};

  tag("fn:ansatz::linalg::SmallMatrix::apply") / "each lane has its own matrix"_test = [] {
    using Real = Simd<double, 4>;
    SmallMatrix<Real, 2, 2> a({{0, 1}, {1, 0}});
    for (int l = 0; l < 4; ++l) { set_lane(a[0, 0], l, l); }
    const SmallVector<Real, 2> y = a * SmallVector<Real, 2>{10, 1};
    for (int l = 0; l < 4; ++l) {
      expect(that % y[0][l] == 10.0 * l + 1);
      expect(that % y[1][l] == 10.0);
    }
  };

  tag("fn:ansatz::linalg::SmallMatrix::apply") / "can overwrite its argument"_test = [] {
    SmallVector x{1.0, 10.0};
    expect(static_cast<bool>(SmallMatrix({{1.0, 2.0}, {3.0, 4.0}}).apply(x, x)));
    expect(that % x[0] == 21.0);
    expect(that % x[1] == 43.0);
  };

  tag("fn:ansatz::linalg::SmallMatrix") / "starts at zero, and numbers can be changed"_test = [] {
    SmallMatrix<double, 2, 3> a;
    a[1, 2] = 7;
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        expect(that % a[i, j] == (i == 1 && j == 2 ? 7.0 : 0.0)) << i << j;
      }
    }
  };

  tag("fn:ansatz::linalg::SmallMatrix") / "takes an array of rows, as jacobian returns"_test = [] {
    const std::array<std::array<double, 2>, 3> rows{{{1, 2}, {3, 4}, {5, 6}}};
    const SmallMatrix a = rows;
    static_assert(std::same_as<decltype(a), const SmallMatrix<double, 3, 2>>);
    expect(that % a[0, 1] == 2.0);
    expect(that % a[2, 0] == 5.0);
  };

  tag("fn:ansatz::linalg::SmallMatrix") / "converts to another type of number"_test =
      []<class T>() {
        const SmallMatrix<T, 2, 3> a(numbered);
        for (std::size_t i = 0; i < 2; ++i) {
          for (std::size_t j = 0; j < 3; ++j) {
            expect(core::all_of(a[i, j] == static_cast<T>(numbered[i, j]))) << i << j;
          }
        }
      } | std::tuple<float, Simd<double, 2>, Simd<float, 4>>{};

  tag("fn:ansatz::linalg::SmallMatrix") / "reports an index that is too large"_test = [] {
    const auto read = [](std::size_t i, std::size_t j) {
      SmallMatrix a = numbered;
      if (numbered[i, j] == a[i, j]) { a[0, 0] = 0; }
    };
    expect_asserts("i < Rows && j < Columns", [=] { read(2, 0); });
    expect_asserts("i < Rows && j < Columns", [=] { read(0, 3); });
  };
};
}  // namespace

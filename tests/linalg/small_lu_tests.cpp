#include <boost/ut.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_lu.hpp>

#include "../allocation_counter.hpp"
#include "small_support.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <limits>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using ansatz::linalg::SmallLU;
using ansatz::linalg::SmallMatrix;
using ansatz::linalg::SmallVector;
using core::Simd;
using small_support::all_types;
using small_support::lane;
using small_support::lanes;
using small_support::set_lane;

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

template <class T>
constexpr double tolerance = std::same_as<decltype(lane(T(), 0)), float> ? 1e-5 : 1e-13;

using Batch = Simd<double, 4>;

// Puts a matrix into one lane.
template <class T, std::size_t N>
void set_matrix(SmallMatrix<T, N, N>& a, int l, const SmallMatrix<double, N, N>& values) {
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) { set_lane(a[i, j], l, values[i, j]); }
  }
}

const suite<"small lu"> small_lu_suite = [] {
  // The equations are those of one system in another order for each lane, so each lane needs other
  // row exchanges. The first number is 0 in one of three orders.
  tag("fn:ansatz::linalg::SmallLU") / "solves the system of each lane"_test = []<class T>() {
    const SmallMatrix equations({{0.0, 2.0, 1.0}, {4.0, -2.0, 1.0}, {-2.0, 3.0, 5.0}});
    const std::array right_sides{7.0, 3.0, 19.0};  // of x = 1, 2, 3
    for (std::size_t first = 0; first < 3; ++first) {
      SmallMatrix<T, 3, 3> a;
      SmallVector<T, 3> b;
      for (int l = 0; l < lanes<T>; ++l) {
        for (std::size_t i = 0; i < 3; ++i) {
          const std::size_t row = (first + static_cast<std::size_t>(l) + i) % 3;
          for (std::size_t j = 0; j < 3; ++j) { set_lane(a[i, j], l, equations[row, j]); }
          set_lane(b[i], l, right_sides[row]);
        }
      }
      SmallLU<T, 3> lu;
      SmallVector<T, 3> x;
      const int allocated = count_allocations([&] {
        expect(not core::any_of(lu.factorize(a)));
        lu.solve(b, x);
      });
      expect(that % allocated == 0);
      for (int l = 0; l < lanes<T>; ++l) {
        for (std::size_t i = 0; i < 3; ++i) {
          expect(approx(lane(x[i], l), 1.0 + static_cast<double>(i), tolerance<T>))
              << "lane=" << l << "i=" << i;
        }
      }
    }
  } | all_types{};

  tag("fn:ansatz::linalg::SmallLU") / "divides by the largest number of a column"_test = [] {
    // Dividing by 1e-20 would give x = (0, 1).
    for (const double sign : {1.0, -1.0}) {
      SmallLU<double, 2> lu;
      expect(not lu.factorize(SmallMatrix({{1e-20, 1.0}, {sign, 1.0}})));
      SmallVector<double, 2> x;
      lu.solve({1, 1 + sign}, x);
      expect(approx(x[0], 1.0, tolerance<double>)) << "sign=" << sign;
      expect(approx(x[1], 1.0, tolerance<double>)) << "sign=" << sign;
    }
  };

  tag("fn:ansatz::linalg::SmallLU") / "solves larger systems, several with one matrix"_test = [] {
    constexpr std::size_t n = 8;
    SmallMatrix<double, n, n> a;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        a[i, j] = static_cast<double>((i * i * 7 + j * 5 + i * j * 3) % 17) - 8;
      }
    }
    SmallLU<double, n> lu;
    expect(not lu.factorize(a));
    for (std::size_t column = 0; column < n; ++column) {
      SmallVector<double, n> unit;
      unit[column] = 1;
      SmallVector<double, n> x = a * unit;
      lu.solve(x, x);  // in place
      for (std::size_t i = 0; i < n; ++i) { expect(approx(x[i], unit[i], 1e-12)) << i << column; }
    }
  };

  tag("fn:ansatz::linalg::SmallLU::factorize") / "reports a singular matrix"_test = [] {
    const auto singular = [](const auto& a) {
      return SmallLU<double, std::remove_cvref_t<decltype(a)>::row_count>().factorize(a);
    };
    expect(singular(SmallMatrix<double, 1, 1>()));
    expect(singular(SmallMatrix<double, 3, 3>()));
    expect(singular(SmallMatrix({{1.0, 2.0}, {2.0, 4.0}}))) << "equal rows but for a factor";
    expect(singular(SmallMatrix({{1.0, 0.0, 2.0}, {3.0, 0.0, 4.0}, {5.0, 0.0, 6.0}})));
    expect(not singular(SmallMatrix({{0.0, -1.0}, {1e-300, 0.0}}))) << "small, but not singular";
  };

  tag("fn:ansatz::linalg::SmallLU::factorize") / "reports numbers that are not finite"_test =
      [](double wrong) {
        for (std::size_t i = 0; i < 3; ++i) {
          for (std::size_t j = 0; j < 3; ++j) {
            SmallMatrix a({{4.0, 1.0, 2.0}, {1.0, 5.0, 1.0}, {2.0, 1.0, 6.0}});
            a[i, j] = wrong;
            expect((SmallLU<double, 3>().factorize(a))) << i << j;
          }
        }
      } | std::array{nan, infinity, -infinity};

  tag("fn:ansatz::linalg::SmallLU::factorize") / "a singular lane spares the others"_test = [] {
    SmallMatrix<Batch, 2, 2> a;
    set_matrix(a, 0, SmallMatrix({{2.0, 0.0}, {0.0, 4.0}}));
    set_matrix(a, 1, SmallMatrix({{1.0, 2.0}, {2.0, 4.0}}));
    set_matrix(a, 2, SmallMatrix({{0.0, 2.0}, {1.0, 0.0}}));
    set_matrix(a, 3, SmallMatrix({{nan, 2.0}, {1.0, 0.0}}));
    SmallLU<Batch, 2> lu;
    const auto singular = lu.factorize(a);
    expect(not singular[0]);
    expect(singular[1]);
    expect(not singular[2]);
    expect(singular[3]);
    SmallVector<Batch, 2> x;
    lu.solve({4, 8}, x);
    expect(that % x[0][0] == 2.0);
    expect(that % x[1][0] == 2.0);
    expect(that % x[0][2] == 8.0);
    expect(that % x[1][2] == 2.0);
  };

  tag("fn:ansatz::linalg::SmallLU::factorize") / "forgets earlier row exchanges"_test =
      [] {
        SmallLU<double, 2> lu;
        expect(not lu.factorize(SmallMatrix({{0.0, 1.0}, {1.0, 0.0}})));
        expect(not lu.factorize(SmallMatrix({{2.0, 0.0}, {0.0, 4.0}})));
        SmallVector<double, 2> x;
        lu.solve({2, 8}, x);
        expect(that % x[0] == 1.0);
        expect(that % x[1] == 2.0);
      };

  tag("fn:ansatz::linalg::SmallLU::factorize") / "can be used again after a singular matrix"_test =
      [] {
        SmallLU<double, 2> lu;
        expect(lu.factorize(SmallMatrix({{0.0, 1.0}, {0.0, 1.0}})));
        expect(not lu.factorize(SmallMatrix({{2.0, 0.0}, {0.0, 4.0}})));
        SmallVector<double, 2> x;
        lu.solve({2, 4}, x);
        expect(that % x[0] == 1.0);
        expect(that % x[1] == 1.0);
      };
};
}  // namespace

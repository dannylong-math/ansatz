#include <boost/ut.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/core/static_size.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include "../allocation_counter.hpp"
#include "../child_process.hpp"
#include "../vector_checks.hpp"
#include "small_support.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using ansatz::linalg::SmallVector;
using core::Simd;
using small_support::all_types;
using small_support::lane;
using small_support::lanes;

constexpr double nan = std::numeric_limits<double>::quiet_NaN();

// Nothing but its numbers, so that arrays of it have no gaps.
static_assert(sizeof(SmallVector<double, 3>) == 3 * sizeof(double));
static_assert(core::static_size<SmallVector<float, 3>> == 3);

// The numbers it starts with: as many as it has, and none that would be rounded silently.
using Three = SmallVector<float, 3>;
static_assert(std::constructible_from<Three, float, int, float>);
static_assert(not std::constructible_from<Three, float, float>);
static_assert(not std::constructible_from<Three, float, float, float, float>);
static_assert(not std::constructible_from<Three, float, float, double>);
static_assert(not std::constructible_from<SmallVector<Simd<float, 4>, 2>, float, double>);
static_assert(not std::convertible_to<double, SmallVector<double, 1>>);
static_assert(std::same_as<decltype(SmallVector{1.0, 2.0}), SmallVector<double, 2>>);

// Usable at compile time, such as for the coefficients of a method.
constexpr SmallVector<double, 3> weights{1, 4, 1};
static_assert(weights.dot(2 * weights) == 36);

const suite<"small vector"> small_vector_suite = [] {
  tag("fn:ansatz::linalg::SmallVector") /
      "every function and operator gives the known values"_test =
      []<class T>() {
        using V = SmallVector<T, 4>;
        V y;
        V x;
        V z;
        const auto same_in_all_lanes = [](const T& result) {
          for (int l = 1; l < lanes<T>; ++l) { expect(that % lane(result, l) == lane(result, 0)); }
          return double{lane(result, 0)};
        };
        const auto write = [](V& vector, const std::array<double, 4>& numbers) {
          for (std::size_t i = 0; i < 4; ++i) { vector[i] = static_cast<T>(numbers[i]); }
        };
        const auto read = [&](const V& vector) {
          std::vector<double> numbers;
          numbers.reserve(4);
          for (std::size_t i = 0; i < 4; ++i) { numbers.push_back(same_in_all_lanes(vector[i])); }
          return numbers;
        };
        const int allocated = count_allocations([&] {
          y.zero();
          y = 2 * x - z;
          y += x;
          y *= 3;
          y[0] = y.norm() + y.dot(x) + y.wrms_norm(z) + y.weighted_max_norm(z);
        });
        expect(that % allocated == 0);
        check_vector(y, x, z, write, read, same_in_all_lanes);
      } | all_types{};

  tag("fn:ansatz::linalg::SmallVector") / "each lane has its own results"_test = [] {
    using Real = Simd<double, 2>;
    const auto each = [](double first, double second) {
      return Real([=](int l) { return l == 0 ? first : second; });
    };
    const SmallVector<Real, 2> x{each(3, 6), each(-4, 8)};
    const SmallVector<Real, 2> w{each(1, 1), each(2, 0.5)};
    const auto expect_lanes = [](Real got, double first, double second) {
      expect(that % got[0] == first);
      expect(that % got[1] == second);
    };
    expect_lanes(x.norm(), 5, 10);
    expect_lanes(x.dot(w), -5, 10);
    expect_lanes(x.weighted_max_norm(w), 8, 6);
    const SmallVector<Real, 2> y = each(1, 2) * x;
    expect_lanes(y[0], 3, 12);
    expect_lanes(y[1], -4, 16);
  };

  tag("fn:ansatz::linalg::SmallVector") / "starts at zero and is reset with empty braces"_test =
      []<class T>() {
        SmallVector<T, 2> x;
        expect(core::all_of(x[0] == 0 && x[1] == 0));
        x = {3, 4};
        expect(core::all_of(x[0] == 3 && x[1] == 4));
        x = {};
        expect(core::all_of(x[0] == 0 && x[1] == 0));
      } | all_types{};

  tag("fn:ansatz::linalg::SmallVector") / "a function can return a sum of local vectors"_test = [] {
    const auto line = [](double t) -> SmallVector<double, 2> {
      const SmallVector start{1.0, 2.0};
      const SmallVector slope{10.0, 20.0};
      return start + t * slope;
    };
    const auto point = line(3);
    expect(that % point[0] == 31.0);
    expect(that % point[1] == 62.0);
  };

  tag("fn:ansatz::linalg::SmallVector") / "can be scaled by one of its own values"_test = [] {
    SmallVector x{2.0, 3.0};
    x *= x[0];
    expect(that % x[0] == 4.0);
    expect(that % x[1] == 6.0);
    x.add_scaled(x[0], SmallVector{1.0, 1.0});
    expect(that % x[0] == 8.0);
    expect(that % x[1] == 10.0);
  };

  tag("fn:ansatz::linalg::SmallVector") / "converts to another type of number"_test =
      []<class T>() {
    const SmallVector<T, 3> converted(weights);
    expect(core::all_of(converted[0] == 1 && converted[1] == 4 && converted[2] == 1));
  } | std::tuple<float, Simd<double, 2>, Simd<float, 4>>{};
  static_assert(not std::convertible_to<SmallVector<double, 2>, SmallVector<float, 2>>);

  tag("fn:ansatz::linalg::SmallVector::weighted_max_norm") / "keeps a NaN at any place"_test = [] {
    const SmallVector ones{1.0, 1.0, 1.0};
    for (std::size_t i = 0; i < 3; ++i) {
      SmallVector x{1.0, 2.0, 3.0};
      x[i] = nan;
      const double norm = x.weighted_max_norm(ones);
      expect(that % (norm != norm) == true) << "i=" << i;
    }
  };

  tag("fn:ansatz::linalg::select") / "chooses a vector in each lane"_test = []<class T>() {
    const SmallVector<T, 2> x{1, 2};
    const SmallVector<T, 2> unused{T(static_cast<float>(nan)), 4};
    T number = 0;
    for (int l = 0; l < lanes<T>; ++l) { small_support::set_lane(number, l, l); }
    const auto chosen = select(number < 1, x, unused);  // x in lane 0 only
    static_assert(std::same_as<decltype(chosen), const SmallVector<T, 2>>);
    for (int l = 0; l < lanes<T>; ++l) {
      expect(that % (lane(chosen[0], l) == 1) == (l == 0)) << "lane=" << l;
      expect(that % lane(chosen[1], l) == (l == 0 ? 2 : 4)) << "lane=" << l;
    }
    expect(core::all_of(select(number < 0, unused, x)[0] == 1));
  } | all_types{};

  tag("fn:ansatz::linalg::SmallVector") / "reports an index that is too large"_test = [] {
    expect_asserts("i < N", [] {
      const SmallVector x{1.0, 2.0};
      std::size_t i = 2;
      if (x[i] == 0) { ++i; }
    });
  };
};
}  // namespace

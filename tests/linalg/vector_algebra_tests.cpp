#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../allocation_counter.hpp"
#include "../child_process.hpp"
#include "../recording_backend.hpp"
#include "../tested_backend.hpp"
#include "../vector_checks.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <source_location>
#include <span>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::Lifetime;

// Three vectors over one layout, with memory.
template <class T, core::Backend B = TestedBackend>
struct Vectors {
  explicit Vectors(core::Shape shape, B backend = B())
      : context(backend),
        registry(context),
        layout(registry.create_layout(shape)),
        y(layout.template create_vector<T>(Lifetime::persistent)),
        x(layout.template create_vector<T>(Lifetime::persistent)),
        z(layout.template create_vector<T>(Lifetime::persistent)) {
    registry.allocate();
  }

  core::Context<B> context;
  core::MemoryRegistry<B> registry;
  linalg::Layout<B> layout;
  linalg::Vector<T, B> y, x, z;
};

template <class T>
void check_algebra() {
  Vectors<T> v({.owned = 2, .ghost = 1, .components = 2});
  constexpr T ghost = 1000;  // would show up in every result
  const auto write = [&](auto& vector, const std::array<double, 4>& numbers) {
    std::ranges::fill(vector.values(), ghost);
    std::ranges::transform(numbers, vector.values().begin(),
                           [](double x) { return static_cast<T>(x); });
  };
  const auto read = [&](const auto& vector) {
    expect(that % vector.values()[4] == ghost) << "ghost values are not changed";
    expect(that % vector.values()[5] == ghost) << "ghost values are not changed";
    return std::vector<double>(vector.owned_values().begin(), vector.owned_values().end());
  };
  check_vector(v.y, v.x, v.z, write, read, [](T result) { return double{result}; });
}

// Expects that a statement with vectors of two layouts ends the program.
template <class Statement>
void expect_layout_check(Statement statement,
                         std::source_location where = std::source_location::current()) {
  expect_asserts(
      "different layouts",
      [=] {
        Vectors<double> v({.owned = 2});
        const linalg::Layout other(v.registry.create_layout({.owned = 2}));
        const auto x = other.create_vector<double>(Lifetime::scratch);
        statement(v.y, x);
      },
      where);
}

const suite<"vector algebra"> vector_algebra_suite = [] {
  tag("fn:ansatz::linalg::Vector") / "every function and operator gives the known values"_test = [] {
    check_algebra<double>();
    check_algebra<float>();
  };

  tag("fn:ansatz::linalg::Vector::set_linear_combination") /
      "a sum is one loop and allocates nothing"_test = [] {
    using Vector = linalg::Vector<double, RecordingBackend>;
    const RecordingBackend backend;
    auto& log = *backend.log;
    Vectors<double, RecordingBackend> v({.owned = 3}, backend);
    std::ranges::fill(v.x.values(), 1.0);
    std::ranges::fill(v.z.values(), 10.0);
    const auto loops = [&](const auto& statement) {
      const int before = log.loops;
      const std::size_t arrays = log.allocated.size();
      expect(that % count_allocations(statement) == 0);
      expect(that % log.allocated.size() == arrays) << "no new array";
      expect(that % log.finished_loops == log.loops) << "it was waited for";
      return log.loops - before;
    };
    std::vector<int> other;
    expect(that % count_allocations([&] { other.resize(100); }) == (counts_allocations ? 1 : 0));

    expect(that % loops([&] { v.y = 2 * v.x + 3 * v.z; }) == 1);
    expect(that % v.y.values()[2] == 32.0);
    expect(that % loops([&] { v.y = 2 * v.y + 3 * v.z - v.x; }) == 1);
    expect(that % v.y.values()[2] == 93.0);
    expect(that % loops([&] { v.y += 2 * v.x + 3 * v.z; }) == 1);
    expect(that % loops([&] { v.y -= 2 * v.x; }) == 1);
    expect(that % loops([&] { v.y *= 2; }) == 1);
    expect(that % v.y.values()[2] == 246.0);

    const std::array<double, 3> coefficients{1, 2, 3};
    const std::array<const Vector*, 3> terms{&v.x, &v.y, &v.z};
    expect(that % loops([&] {
      v.y.set_linear_combination(std::span<const double>(coefficients),
                                 std::span<const Vector* const>(terms));
    }) == 1);
    expect(that % v.y.values()[2] == 523.0);
    const std::vector<double> ones(9, 1.0);
    const std::vector<const Vector*> nine(9, &v.x);
    expect(that % loops([&] {
      v.y.set_linear_combination(std::span<const double>(ones), std::span<const Vector* const>(nine));
    }) == 1);
    expect(that % v.y.values()[2] == 9.0);
  };

  tag("fn:ansatz::linalg::Vector::set_product") / tag("fn:ansatz::linalg::Vector::set_quotient") /
      "entries are multiplied and divided one by one"_test = []<class T>() {
    Vectors<T> v({.owned = 3, .ghost = 1});
    constexpr T ghost = 1000;
    const auto set = [](auto& vector, std::array<T, 4> numbers) {
      std::ranges::copy(numbers, vector.values().begin());
    };
    const auto values = [](const auto& vector) {
      return std::vector<T>(vector.values().begin(), vector.values().end());
    };
    set(v.x, {6, -8, 0, 2});
    set(v.z, {2, 4, 5, 2});
    set(v.y, {1, 1, 1, ghost});
    v.y.set_product(v.x, v.z);
    expect(that % values(v.y) == std::vector<T>{12, -32, 0, ghost});
    v.y.set_quotient(v.x, v.z);
    expect(that % values(v.y) == std::vector<T>{3, -2, 0, ghost});

    // The vector on the left is also on the right.
    v.y.set_product(v.y, v.z);
    expect(that % values(v.y) == std::vector<T>{6, -8, 0, ghost});
    v.y.set_quotient(v.y, v.z);
    expect(that % values(v.y) == std::vector<T>{3, -2, 0, ghost});
  } | std::tuple<float, double>{};

  tag("fn:ansatz::linalg::Vector::set_error_weights") /
      "a weight is 1 / (relative tolerance of the size + absolute tolerance)"_test = []<class T>() {
    Vectors<T> v({.owned = 3, .ghost = 1});
    constexpr T ghost = 1000;
    std::ranges::copy(std::array<T, 4>{6, -14, 0, 2}, v.x.values().begin());
    std::ranges::fill(v.y.values(), ghost);
    v.y.set_error_weights(v.x, 0.25, 0.5);
    const auto values = [](const auto& vector) {
      return std::vector<T>(vector.values().begin(), vector.values().end());
    };
    expect(that % values(v.y) == std::vector<T>{0.5, 0.25, 2, ghost});

    v.x.set_error_weights(v.x, 0.25, 0.5);  // in place
    expect(that % values(v.x) == std::vector<T>{0.5, 0.25, 2, 2});
  } | std::tuple<float, double>{};

  tag("fn:ansatz::linalg::Vector::set_random") / "gives known numbers for a seed"_test = []<class T>() {
    Vectors<T> v({.owned = 3, .ghost = 1});
    v.y.values()[3] = 1000;
    v.y.set_random(7);
    // Computed in Python from the definition of SplitMix64.
    constexpr std::array expected{-0.78121095086365, 0.8183589972094503, -0.006525638752262308};
    for (std::size_t i = 0; i < 3; ++i) {
      expect(that % v.y.values()[i] == static_cast<T>(expected[i])) << "i=" << i;
    }
    expect(that % v.y.values()[3] == T(1000)) << "ghost values are not changed";
  } | std::tuple<float, double>{};

  tag("fn:ansatz::linalg::Vector::set_random") / "numbers are spread evenly between -1 and 1"_test = [] {
    constexpr int n = 100'000;
    Vectors<double> v({.owned = n});
    v.x.set_random(0);
    v.y.set_random(1);
    std::array<int, 10> counts{};
    for (const double value : v.x.values()) {
      expect(value >= -1 and value < 1) << value << fatal;
      ++counts.at(static_cast<std::size_t>(5 * (value + 1)));
    }
    // About five standard deviations of what independent numbers give.
    for (const int count : counts) { expect(approx(count, n / 10, 500)); }
    const double deviation = 5 * std::sqrt(n) / 3;
    expect(approx(v.x.dot(v.y), 0.0, deviation)) << "another seed gives other numbers";
    std::ranges::copy(v.x.values().subspan(1), v.y.values().begin());
    v.y.values().back() = 0;
    expect(approx(v.x.dot(v.y), 0.0, deviation)) << "neighbors have nothing in common";
  };

  tag("fn:ansatz::linalg::Vector::dot") /
      "small numbers next to large ones count in float"_test = [] {
    Vectors<float> v({.owned = 3});
    constexpr float large = 16'777'216;  // adding 1 to it in float changes nothing
    std::ranges::copy(std::array{large, 1.0F, 1.0F}, v.x.values().begin());
    std::ranges::fill(v.y.values(), 1.0F);
    expect(that % v.x.dot(v.y) == large + 2);
  };

  tag("fn:ansatz::linalg::Vector") / "squares that overflow in float do not matter"_test = [] {
    Vectors<float> v({.owned = 4});
    const float large = std::ldexp(1.0F, 80);
    std::ranges::copy(std::array{3 * large, 4 * large, 1.0F, 0.0F}, v.x.values().begin());
    expect(that % v.x.norm() == 5 * large);
    std::ranges::copy(std::array{4 * large, -3 * large, 7.0F, 0.0F}, v.y.values().begin());
    expect(that % v.x.dot(v.y) == 7.0F);
    // Even the product with the weight is too large, but not the mean.
    std::ranges::copy(std::array{std::ldexp(1.0F, 64), 0.0F, 0.0F, 0.0F}, v.z.values().begin());
    expect(that % v.z.wrms_norm(v.z) == std::ldexp(1.0F, 127));
  };

  tag("fn:ansatz::linalg::Vector::copy") / "is waited for, and left out for the same vector"_test = [] {
    const RecordingBackend backend;
    Vectors<double, RecordingBackend> v({.owned = 3}, backend);
    v.y = v.x;
    expect(that % backend.log->copies == 1);
    expect(that % backend.log->finished_copies == 1);
    const auto& same = v.y;
    v.y = same;
    expect(that % backend.log->copies == 1) << "a backend may not copy memory to itself";
  };

  tag("fn:ansatz::linalg::Vector::copy") / "converts between float and double"_test = [] {
    const RecordingBackend backend;
    Vectors<double, RecordingBackend> v({.owned = 3, .ghost = 1}, backend);
    auto single = v.layout.create_vector<float>(Lifetime::scratch);
    std::ranges::copy(std::array{0.1, -2.5, 1e300, 7.0}, v.x.values().begin());
    single = v.x;
    expect(that % single.values()[0] == 0.1F) << "rounded";
    expect(that % single.values()[1] == -2.5F);
    expect(that % single.values()[2] == std::numeric_limits<float>::infinity());
    expect(that % single.values()[3] == 0.0F) << "ghost values are not copied";
    expect(that % backend.log->finished_loops == backend.log->loops) << "it was waited for";

    single.values()[2] = 3.0F;
    v.y.values()[3] = 5.0;
    v.y.copy(single);
    expect(that % v.y.values()[0] == double{0.1F});
    expect(that % v.y.values()[1] == -2.5);
    expect(that % v.y.values()[2] == 3.0);
    expect(that % v.y.values()[3] == 5.0) << "ghost values are not changed";
  };

  tag("fn:ansatz::linalg::Vector::copy") /
      "another layout is caught, also in another precision"_test = [] {
    expect_asserts("different layouts", [] {
      Vectors<double> v({.owned = 2});
      const linalg::Layout other(v.registry.create_layout({.owned = 2}));
      v.y = other.create_vector<float>(Lifetime::scratch);
    });
  };

  tag("fn:ansatz::linalg::Vector::max_norm") / "is the largest absolute value"_test = [] {
    Vectors<double> v({.owned = 3, .ghost = 1});
    std::ranges::copy(std::array{2.0, -5.0, 3.0, 9.0}, v.x.values().begin());
    expect(that % v.x.max_norm() == 5.0) << "ghost values do not count";
  };

  tag("fn:ansatz::linalg::Vector::weighted_max_norm") /
      "a NaN is not lost"_test = [](std::size_t i) {
    Vectors<double> v({.owned = 3});
    std::ranges::fill(v.x.values(), 1.0);
    std::ranges::fill(v.y.values(), 1.0);
    v.x.values()[i] = std::numeric_limits<double>::quiet_NaN();
    expect(std::isnan(v.x.weighted_max_norm(v.y)));
    expect(std::isnan(v.x.max_norm()));
  } | std::vector<std::size_t>{0, 1, 2};

  tag("fn:ansatz::linalg::Vector") / "a vector without values has norms of 0"_test = [] {
    Vectors<double> v({.owned = 0});
    v.y = v.x + v.z;
    expect(that % v.y.dot(v.x) == 0.0);
    expect(that % v.y.norm() == 0.0);
    expect(that % v.y.wrms_norm(v.x) == 0.0);
    expect(that % v.y.weighted_max_norm(v.x) == 0.0);
    expect(that % v.y.max_norm() == 0.0);
  };

  tag("fn:ansatz::linalg::Vector") / "another layout is caught"_test = [] {
    expect_layout_check([](auto& y, const auto& x) { y = 2 * y + 3 * x; });
    expect_layout_check([](auto& y, const auto& x) { y += 2 * x; });
    expect_layout_check([](auto& y, const auto& x) { y.set_product(y, x); });
    expect_layout_check([](auto& y, const auto& x) { y.set_product(x, y); });
    expect_layout_check([](auto& y, const auto& x) { y.set_quotient(y, x); });
    expect_layout_check([](auto& y, const auto& x) { y.set_quotient(x, y); });
    expect_layout_check([](auto& y, const auto& x) { y.set_error_weights(x, 1e-3, 1e-6); });
    expect_layout_check([](auto& y, const auto& x) { std::ignore = y.dot(x); });
    expect_layout_check([](auto& y, const auto& x) { std::ignore = y.wrms_norm(x); });
    expect_layout_check([](auto& y, const auto& x) { std::ignore = y.weighted_max_norm(x); });
  };

  tag("fn:ansatz::linalg::Vector::set_linear_combination") / "a missing vector is caught"_test = [] {
    expect_asserts("each vector needs one coefficient", [] {
      Vectors<double> v({.owned = 2});
      const std::array<double, 2> coefficients{1, 2};
      v.y.set_linear_combination(std::span<const double>(coefficients), {});
    });
  };
};
}  // namespace

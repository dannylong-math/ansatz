// What every vector type has to do, beyond having the members that core::Vector lists.
#pragma once

#include <boost/ut.hpp>

#include <ansatz/core/vector.hpp>

#include <array>
#include <source_location>
#include <span>
#include <type_traits>
#include <vector>

// Checks the named functions and the operators against results worked out by hand.
//
// It gets three vectors with four values each. `write(vector, numbers)` sets the values from a
// `std::array<double, 4>`, `read(vector)` returns them as a `std::vector<double>`, and
// `number(result)` turns the result of a reduction into a `double`.
template <ansatz::core::Vector V, class Write, class Read, class Number>
void check_vector(V& y, V& x, V& z, const Write& write, const Read& read, const Number& number) {
  using boost::ut::expect;
  using boost::ut::that;
  using T = typename V::value_type;
  using Values = std::vector<double>;

  const auto reset = [&] {
    write(y, std::array{1.0, 2.0, 3.0, 4.0});
    write(x, std::array{3.0, 0.0, -4.0, 0.0});
    write(z, std::array{2.0, 1.0, 2.0, 1.0});
  };
  // Runs one statement, compares y, and expects x and z to be as before.
  const auto gives = [&](const Values& expected, const auto& statement,
                         std::source_location where = std::source_location::current()) {
    reset();
    statement();
    expect(that % read(y) == expected, where);
    expect(that % read(x) == Values{3.0, 0.0, -4.0, 0.0}, where) << "x is only read";
    expect(that % read(z) == Values{2.0, 1.0, 2.0, 1.0}, where) << "z is only read";
  };

  gives({0, 0, 0, 0}, [&] { y.zero(); });
  gives({3, 0, -4, 0}, [&] { y.copy(x); });
  gives({3, 0, -4, 0}, [&] { y = x; });
  gives({2, 4, 6, 8}, [&] { y.scale(T(2)); });
  gives({7, 2, -5, 4}, [&] { y.add_scaled(T(2), x); });
  gives({3, 6, 9, 12}, [&] { y.add_scaled(T(2), y); });

  gives({12, 3, -2, 3}, [&] { y = 2 * x + 3 * z; });
  gives({5, 1, -2, 1}, [&] { y = x + z; });
  gives({1, -1, -6, -1}, [&] { y = x - z; });
  gives({-3, 0, 4, 0}, [&] { y = -x; });
  gives({8, 1, -6, 1}, [&] { y = 2 * x + z; });
  gives({4, -1, -10, -1}, [&] { y = 2 * x - z; });
  gives({8, 1, -6, 1}, [&] { y = z + 2 * x; });
  gives({-4, 1, 10, 1}, [&] { y = z - 2 * x; });
  gives({0, 3, 14, 3}, [&] { y = -(2 * x - 3 * z); });

  gives({2, 4, 6, 8}, [&] { y *= 2; });
  gives({4, 2, -1, 4}, [&] { y += x; });
  gives({-2, 2, 7, 4}, [&] { y -= x; });
  gives({7, 2, -5, 4}, [&] { y += 2 * x; });
  gives({-5, 2, 11, 4}, [&] { y -= 2 * x; });
  gives({13, 5, 1, 7}, [&] { y += 2 * x + 3 * z; });
  gives({-4, 1, 5, 3}, [&] { y -= x + z; });

  // The vector on the left is also on the right.
  gives({5, 4, 2, 8}, [&] { y = 2 * y + x; });
  gives({0, 3, 9, 5}, [&] { y = y - (x - z); });
  gives({2, 4, 6, 8}, [&] { y += y; });

  // The number of terms is not known at compile time.
  const auto combine = [&]<std::size_t N>(std::array<T, N> coefficients,
                                          std::array<const V*, N> vectors) {
    y.set_linear_combination(std::span<const T>(coefficients), std::span<const V* const>(vectors));
  };
  gives({14, 7, 4, 11}, [&] {
    combine(std::array{T(2), T(3), T(2)}, std::array<const V*, 3>{&x, &z, &y});
  });
  gives({16, 2, -17, 4}, [&] {  // y + 5 x + z - z, in more terms than usual
    combine(std::array{T(1), T(1), T(1), T(1), T(1), T(1), T(1), T(-1), T(0.5), T(-0.5)},
            std::array<const V*, 10>{&y, &x, &x, &x, &x, &x, &z, &z, &x, &x});
  });
  gives({0, 0, 0, 0}, [&] { y.set_linear_combination(std::span<const T>(), {}); });

  reset();
  expect(that % number(y.dot(x)) == -9.0);
  expect(that % number(x.norm()) == 5.0);
  expect(that % number(x.wrms_norm(z)) == 5.0) << "sqrt((36 + 64) / 4)";
  expect(that % number(x.weighted_max_norm(z)) == 8.0) << "the largest one is negative";
}

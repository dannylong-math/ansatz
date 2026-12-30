#include <boost/ut.hpp>
#include <ansatz/linalg/hessenberg.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <span>

namespace {
using namespace boost::ut;
using ansatz::linalg::detail::HessenbergLeastSquares;

constexpr double tolerance = 1e-14;
constexpr double rounding = 1e-13;

const suite<"small problem of gmres"> hessenberg_suite = [] {
  tag("fn:ansatz::linalg::detail::HessenbergLeastSquares") / "one column"_test = [] {
    HessenbergLeastSquares problem(1);
    problem.start(5);
    expect(that % problem.residual_norm() == 5.0);
    expect(problem.add_column(std::array{3.0, 4.0}, rounding));
    // The smallest |(5, 0) - y (3, 4)| is 4, at y = 15/25.
    std::array<double, 1> y{};
    problem.solve(y);
    expect(approx(y[0], 0.6, tolerance));
    expect(approx(problem.residual_norm(), 4.0, tolerance));
  };

  tag("fn:ansatz::linalg::detail::HessenbergLeastSquares") /
      "the residual is that of the solution"_test = [] {
    constexpr std::array<std::array<double, 4>, 3> columns{{{2, 1, 0, 0}, {-1, 3, 2, 0}, {4, 1, -2, 0.5}}};
    HessenbergLeastSquares problem(3);
    for (const double beta : {1.0, -2.0}) {  // it can be used again
      problem.start(beta);
      for (std::size_t k = 0; k < 3; ++k) {
        expect(problem.add_column(std::span(columns[k]).first(k + 2), rounding));
      }
      std::array<double, 3> y{};
      problem.solve(y);
      std::array<double, 4> rest{beta, 0, 0, 0};
      for (std::size_t k = 0; k < 3; ++k) {
        for (std::size_t i = 0; i < 4; ++i) { rest[i] -= columns[k][i] * y[k]; }
      }
      expect(approx(std::hypot(std::hypot(rest[0], rest[1]), std::hypot(rest[2], rest[3])),
                    problem.residual_norm(), tolerance));
      // The smallest residual is at right angles to each column.
      for (const auto& column : columns) {
        double product = 0;
        for (std::size_t i = 0; i < 4; ++i) { product += column[i] * rest[i]; }
        expect(approx(product, 0.0, tolerance));
      }
    }
  };

  tag("fn:ansatz::linalg::detail::HessenbergLeastSquares") /
      "a last column that depends on the others is left out"_test = [] {
    HessenbergLeastSquares problem(2);
    problem.start(1);
    expect(not problem.add_column(std::array{0.0, 0.0}, rounding));
    expect(that % problem.size() == 0U);
    expect(problem.add_column(std::array{1.0, 1.0}, rounding));
    const double before = problem.residual_norm();
    expect(not problem.add_column(std::array{2.0, 2.0, 0.0}, rounding));
    expect(that % problem.size() == 1U);
    expect(that % problem.residual_norm() == before);
    expect(problem.add_column(std::array{2.0, 3.0, 0.0}, rounding)) << "this one is independent";
    expect(approx(problem.residual_norm(), 0.0, tolerance));
  };
};
}  // namespace

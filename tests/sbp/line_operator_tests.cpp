#include <boost/ut.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/sbp/line_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/sbp/testing.hpp>

#include <cstddef>
#include <limits>
#include <ostream>
#include <string_view>

namespace ansatz::sbp {
static std::ostream& operator<<(std::ostream& out, OperatorError error) {
  return out << to_string(error);
}
}  // namespace ansatz::sbp

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
using namespace ansatz::sbp;
using ansatz::linalg::SmallMatrix;
using ansatz::linalg::SmallVector;
using ansatz::sbp::testing::check_operator;

// An operator with parts that a test can change. Its type has no more than the concept asks for.
// It claims to have ClaimedNodes nodes, and has N.
template <std::size_t N, int Degree, std::size_t ClaimedNodes = N>
struct Handmade {
  static constexpr std::size_t node_count = ClaimedNodes;
  static constexpr int degree = Degree;
  SmallVector<double, N> x;
  SmallMatrix<double, N, N> d;
  SmallVector<double, N> h;
  SmallVector<double, N> left;
  SmallVector<double, N> right;

  [[nodiscard]] const SmallVector<double, N>& nodes() const { return x; }
  [[nodiscard]] const SmallMatrix<double, N, N>& derivative() const { return d; }
  [[nodiscard]] const SmallVector<double, N>& norm() const { return h; }
  [[nodiscard]] const SmallVector<double, N>& left_boundary() const { return left; }
  [[nodiscard]] const SmallVector<double, N>& right_boundary() const { return right; }
};

// The classical finite differences of second order: central inside, one-sided at the ends.
template <int Degree = 1>
Handmade<5, Degree> finite_differences() {
  return {.x = {0, 0.25, 0.5, 0.75, 1},
          .d = SmallMatrix<double, 5, 5>({{-4, 4, 0, 0, 0},
                                          {-2, 0, 2, 0, 0},
                                          {0, -2, 0, 2, 0},
                                          {0, 0, -2, 0, 2},
                                          {0, 0, 0, -4, 4}}),
          .h = {0.125, 0.25, 0.25, 0.25, 0.125},
          .left = {1, 0, 0, 0, 0},
          .right = {0, 0, 0, 0, 1}};
}

template <class Op>
void expect_rejected(const Op& op, OperatorError why, std::string_view message) {
  const auto result = check_operator(op);
  expect(not result) << message << fatal;
  expect(that % result.error().error_code == why) << message;
  expect(result.error().message.contains(message)) << result.error().message;
}

static_assert(SbpOperator1D<Handmade<5, 1>>);
static_assert(not SbpOperator1D<Handmade<5, -1>>);
static_assert(not SbpOperator1D<Quadrature<2>>);
static_assert(not SbpOperator1D<Handmade<5, 1, 4>>);

const suite<"line operator"> line_operator_suite = [] {
  tag("fn:ansatz::sbp::testing::check_operator") / "accepts finite differences"_test = [] {
    expect(static_cast<bool>(check_operator(finite_differences())));
  };

  tag("fn:ansatz::sbp::testing::check_operator") / "rejects weights that are not positive"_test =
      [] {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double infinity = std::numeric_limits<double>::infinity();
    for (const double wrong : {0.0, -0.25, nan, infinity}) {
      auto op = finite_differences();
      op.h[2] = wrong;
      expect_rejected(op, OperatorError::norm_not_positive, "node 2");
    }
  };

  // Each has only one thing wrong, so that no other part of the check can notice it.
  tag("fn:ansatz::sbp::testing::check_operator") / "rejects a wrong norm"_test = [] {
    auto op = finite_differences();
    op.h[1] += 1e-11;
    expect_rejected(op, OperatorError::identity_violated, "row 0, column 1");
  };

  // With a derivative of 0, the identity says nothing about the norm.
  tag("fn:ansatz::sbp::testing::check_operator") / "rejects a wrong weight of a single node"_test =
      [] {
        const auto op = [](double weight) {
          const SmallVector<double, 1> one{1};
          return Handmade<1, 0>{
              .x = one, .d = {}, .h = SmallVector<double, 1>{weight}, .left = one, .right = one};
        };
        expect(static_cast<bool>(check_operator(op(1))));
        expect_rejected(op(5), OperatorError::norm_not_exact, "add up to 5");
        expect_rejected(op(1 - 1e-11), OperatorError::norm_not_exact, "add up to 0.99999999999");
      };

  tag("fn:ansatz::sbp::testing::check_operator") / "looks at the diagonal"_test = [] {
    auto op = finite_differences<0>();
    // The rows still add up to 0, and outside the diagonal the changes of H D cancel in the sum.
    op.d[0, 0] += 1e-9 / op.h[0];
    op.d[0, 1] -= 1e-9 / op.h[0];
    op.d[1, 0] += 1e-9 / op.h[1];
    op.d[1, 1] -= 1e-9 / op.h[1];
    expect_rejected(op, OperatorError::identity_violated, "row 0, column 0");
  };

  tag("fn:ansatz::sbp::testing::check_operator") / "rejects an inexact derivative"_test = [] {
    auto op = finite_differences();
    // H D changes by a matrix with S = -S^T, so the identity still holds.
    op.d[1, 3] += 1e-9 / op.h[1];
    op.d[3, 1] -= 1e-9 / op.h[3];
    expect_rejected(op, OperatorError::derivative_not_exact, "node 1");
    op = finite_differences();
    op.d[4, 0] = std::numeric_limits<double>::quiet_NaN();
    expect_rejected(op, OperatorError::derivative_not_exact, "node 4");
  };

  tag("fn:ansatz::sbp::testing::check_operator") / "rejects wrong values at the ends"_test = [] {
    auto op = finite_differences();
    op.left[0] = -1; // the identity only has products of two of them
    expect_rejected(op, OperatorError::boundary_not_exact, "left");
    op = finite_differences();
    op.right[4] = -1;
    expect_rejected(op, OperatorError::boundary_not_exact, "right");
  };

  tag("fn:ansatz::sbp::testing::check_operator") / "rejects a degree that is too high"_test = [] {
    expect_rejected(finite_differences<2>(), OperatorError::derivative_not_exact, "degree 2");
  };

  tag("fn:ansatz::sbp::testing::check_operator") / "rejects another interval"_test = [] {
    auto op = finite_differences();
    op.x = 2 * op.x;
    for (std::size_t i = 0; i < 5; ++i) {
      op.h[i] *= 2;
      for (std::size_t j = 0; j < 5; ++j) { op.d[i, j] /= 2; }
    }
    expect_rejected(op, OperatorError::boundary_not_exact, "right");
  };

  tag("fn:ansatz::sbp::testing::check_operator") / "takes a tolerance"_test = [] {
    auto op = finite_differences();
    op.h[1] += 1e-9;
    expect(static_cast<bool>(check_operator(op, 1e-8)));
  };

  tag("fn:ansatz::sbp::to_string") / "names every error"_test = [] {
    expect(that % to_string(OperatorError::norm_not_positive) == "norm_not_positive"sv);
    expect(that % to_string(OperatorError::norm_not_exact) == "norm_not_exact"sv);
    expect(that % to_string(OperatorError::derivative_not_exact) == "derivative_not_exact"sv);
    expect(that % to_string(OperatorError::boundary_not_exact) == "boundary_not_exact"sv);
    expect(that % to_string(OperatorError::identity_violated) == "identity_violated"sv);
  };
};
}  // namespace

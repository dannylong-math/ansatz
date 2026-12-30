#include <boost/ut.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/sbp/line_operator.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/sbp/testing.hpp>

#include "all_sizes.hpp"

#include <cstddef>
#include <limits>

namespace {
using namespace boost::ut;
using namespace ansatz::sbp;
using ansatz::linalg::SmallMatrix;
using ansatz::sbp::testing::check_operator;
using sbp_support::for_each_size;

static_assert(SbpOperator1D<PolynomialOperator<Radau, 1>>);
static_assert(SbpOperator1D<PolynomialOperator<Lobatto, 16>>);

// Usable by the compiler, which a time integration method needs for its own matrices.
static_assert(PolynomialOperator<Lobatto, 2>::derivative()[0, 1] == 1.0);
static_assert(PolynomialOperator<Radau, 3>::degree == 2);
constexpr SmallMatrix<float, 3, 3> in_float(PolynomialOperator<Lobatto, 3>::derivative());
static_assert(in_float[0, 1] == 4.0F);

const suite<"polynomial operator"> polynomial_operator_suite = [] {
  for_each_size([]<class Rule, std::size_t N>(const char* name) {
    tag("fn:ansatz::sbp::PolynomialOperator") / tag("fn:ansatz::sbp::testing::check_operator") /
        "sums by parts and is exact"_test = [&] {
      const auto result = check_operator(PolynomialOperator<Rule, N>());
      expect(static_cast<bool>(result)) << name << N << (result ? "" : result.error().message);
    };

    // What an evaluation in cells asks for: values at the nodes themselves need no work.
    tag("fn:ansatz::sbp::PolynomialOperator") / "evaluates at its own nodes"_test = [&] {
      using Op = PolynomialOperator<Rule, N>;
      static_assert(Op::is_collocated && Op::point_count == N);
      for (std::size_t i = 0; i < N; ++i) {
        expect(that % Op::weights()[i] == Op::norm()[i]) << name << N << i;
        for (std::size_t j = 0; j < N; ++j) {
          expect(that % Op::interpolation()[i, j] == (i == j ? 1.0 : 0.0)) << name << N << i << j;
        }
      }
    };
  });

  tag("fn:ansatz::sbp::PolynomialOperator") / "has the values at the ends"_test = [] {
    using Op = PolynomialOperator<Radau, 2>; // with nodes at 1/3 and 1
    constexpr double tolerance = 4 * std::numeric_limits<double>::epsilon();
    expect(approx(Op::left_boundary()[0], 1.5, tolerance));
    expect(approx(Op::left_boundary()[1], -0.5, tolerance));
    expect(that % Op::right_boundary()[0] == 0.0);
    expect(that % Op::right_boundary()[1] == 1.0);
  };
};
}  // namespace

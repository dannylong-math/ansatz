// The functions of stated_derivatives.hpp against differences of their values, which needs no
// Enzyme.
#include <boost/ut.hpp>
#include "derivative_error.hpp"
#include "stated_derivatives.hpp"

#include <ansatz/core/simd.hpp>

#include <array>
#include <tuple>

namespace {
using namespace boost::ut;
using namespace stated_derivatives;
using derivative_checks::derivative_error;
using ansatz::core::Simd;

struct WrongProduct {
  double wrong_x = 0;
  double wrong_y = 0;
  double offset = 0;

  template <class Real>
  Real operator()(const std::array<Real, 2>& x) const { return x[0] * x[1]; }

  template <class Real>
  Real derivative(const std::array<Real, 2>& x, const std::array<Real, 2>& dx) const {
    return (1 + Real(wrong_x)) * dx[0] * x[1] + (1 + Real(wrong_y)) * x[0] * dx[1] + Real(offset);
  }
};

const suite<"stated derivatives"> stated_derivatives_suite = [] {
  tag("fn:ansatz::core::StatesDerivative") / "the check notices a wrong derivative"_test =
      []<class Real>() {
        const std::array<Real, 2> x{Real(2), Real(3)};
        expect(that % derivative_error(WrongProduct{}, x) < largest_error<Real>);
        expect(that % derivative_error(WrongProduct{.wrong_x = 0.01}, x) > 0.001);
        expect(that % derivative_error(WrongProduct{.wrong_y = 0.01}, x) > 0.001);
        expect(that % derivative_error(WrongProduct{.offset = 0.01}, x) > 0.001);
      } | std::tuple<double, Simd<double, 4>, Simd<float, 4>>{};

  tag("fn:ansatz::core::StatesDerivative") / "exp, log and a solve state the right one"_test =
      []<class Real>() {
        expect(that % derivative_error(Exp{}, small_numbers<Real>()) < largest_error<Real>);
        expect(that % derivative_error(Log{}, small_numbers<Real>()) < largest_error<Real>);
        const Temperature temperature{.gas = &gas};
        expect(that % derivative_error(temperature, states<Real>()) < largest_error<Real>);
      } | all_types{};
};
}  // namespace

// Derivatives in loops the way programs write them: with an object that holds the physics,
// quantities that are held constant, functions that call each other, and points that fail.
//
// In a header, as it is compiled for several backends, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/for_each.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/core/with_derivative.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <string_view>
#include <tuple>
#include <vector>

#include "stated_derivatives.hpp"

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
using core::EvaluationError;
using core::LocalIndex;

constexpr double tolerance = 1e-12;  // relative

void expect_close(double got, double want, std::size_t i) {
  expect(approx(got, want, tolerance * std::abs(want))) << "i=" << i;
}

// A polynomial in the temperature, whose coefficients lie outside of the object.
struct Polynomial {
  std::span<const double> coefficients;

  template <class Real>
  Real operator()(Real T) const {
    Real sum = 0;
    for (std::size_t k = coefficients.size(); k > 0; --k) {
      sum = sum * T + Real(coefficients[k - 1]);
    }
    return sum;
  }
};

// States its derivative through a function that states its own: exp(T(e, rho) / 1000).
struct ExpOfTemperature {
  core::WithDerivative<stated_derivatives::Temperature> temperature;

  template <class Real>
  Real operator()(const std::array<Real, 2>& x) const {
    return stated_derivatives::own_exp(temperature(x) / Real(1000));
  }
  template <class Real>
  Real derivative(const std::array<Real, 2>& x, const std::array<Real, 2>& dx, Real value) const {
    const auto& T = temperature;
    const Real cv = Real(stated_derivatives::gas.a) + Real(stated_derivatives::gas.b) * T(x);
    return value / Real(1000) * (dx[0] - x[0] / x[1] * dx[1]) / (x[1] * cv);
  }
};

// The rate of a reaction, rho k(T) exp(T / 1000), where T follows from the energy and the density.
struct Reaction {
  Polynomial k;
  core::WithDerivative<stated_derivatives::Temperature> temperature;

  template <class Real>
  Real rate(Real rho, Real T) const { return rho * k(T) * core::exp(T / Real(1000)); }

  // By the density, at a constant energy, in all points. A loop in a member function copies *this.
  template <class B>
  void slopes(const core::Context<B>& context, std::span<const double> e,
              std::span<const double> rho, std::span<double> out) const {
    const auto size = static_cast<LocalIndex>(rho.size());
    context.backend().for_each(
        {.begin = 0, .end = size},
        [*this, e = e.data(), rho = rho.data(), out = out.data()](LocalIndex i) {
          const auto of_density = [&](double x) {
            return rate(x, temperature(std::array{e[i], x}));
          };
          out[i] = core::gradient(of_density, rho[i]);
        });
    context.backend().wait();
  }
};

constexpr std::array<double, 3> table{2, 0.01, 3e-6};
constexpr core::WithDerivative temperature{
    stated_derivatives::Temperature{.gas = &stated_derivatives::gas}};

// The same by hand.
struct RateByHand {
  double rho;
  double T;
  double k = table[0] + T * (table[1] + T * table[2]);
  double dk = table[1] + 2 * T * table[2];

  double by_rho() const { return k * std::exp(T / 1000); }
  double by_T() const { return rho * (dk + k / 1000) * std::exp(T / 1000); }
};

struct States {
  std::vector<double> e;
  std::vector<double> rho;
};
States some_states() {
  States states;
  for (int i = 0; i < 11; ++i) {
    states.e.push_back(4e5 + 5e4 * i);
    states.rho.push_back(1.2 + 0.1 * i);
  }
  return states;
}

double cube(double x) { return x * x * x; }  // like any function of a source file

struct Field {
  std::vector<double> numbers;
  std::span<double> values() { return numbers; }
  std::span<const double> values() const { return numbers; }
};
struct OnePerCell {
  static constexpr int size = 1;
  LocalIndex operator()(LocalIndex cell, int /*i*/) const { return cell; }
};

template <class... Backends>
void add_program_tests() {
  tag("fn:ansatz::core::for_each") / tag("fn:ansatz::core::is_finite") /
      "a point with an infinite slope fails"_test = []<class B>() {
    const core::Context context{B()};
    for (const double last : {4.0, 0.0}) {
      const std::vector<double> x{1, 2, 3, last};
      std::vector<double> slopes(x.size());
      const auto result = core::for_each(
          context, {.begin = 0, .end = 4}, [x = x.data(), out = slopes.data()](LocalIndex i) {
            out[i] = core::gradient([](double y) { return core::log(y); }, x[i]);
            return core::is_finite(out[i]) ? EvaluationError::none : EvaluationError::other;
          });
      expect(that % static_cast<bool>(result) == (last > 0)) << "last=" << last;
      expect_close(slopes[1], 0.5, 1);
    }
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::gradient") /
      "a maximum does not hide a slope that is NaN"_test = []<class B>() {
    const core::Context context{B()};
    const Field x{{0.25, -1, 0.25}};  // the slopes of the root are 1, NaN and 1
    Field largest{{2, 2, 0}};
    const auto result = core::run_pass(
        context, core::CellBatches<1>({.begin = 0, .end = 3}),
        [](const auto& /*batch*/, const auto& in, auto& local) {
          const auto& [at] = in;
          local[0] = core::gradient([](const auto& y) { return core::sqrt(y); }, at[0]);
          return EvaluationError::none;
        },
        std::tuple{core::gather_from(x, OnePerCell())},
        core::scatter_into<core::Combine::max>(largest, OnePerCell()));
    expect(static_cast<bool>(result));
    expect(that % largest.numbers[0] == 2.0);
    expect(std::isnan(largest.numbers[1]));
    expect(that % largest.numbers[2] == 1.0);
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::WithDerivative") /
      "an object with physics runs a loop in a member function"_test = []<class B>() {
    const core::Context context{B()};
    const auto [e, rho] = some_states();
    std::vector<double> slopes(rho.size());
    Reaction{.k = {table}, .temperature = temperature}.slopes(context, e, rho, slopes);
    for (std::size_t i = 0; i < rho.size(); ++i) {
      const stated_derivatives::ByHand state{.e = e[i], .rho = rho[i]};
      const RateByHand rate{.rho = rho[i], .T = state.T};
      expect_close(slopes[i], rate.by_rho() + rate.by_T() * state.slope(1), i);
    }
  } | std::tuple<Backends...>{};

  // The same rate, but the temperature was calculated before and is held constant.
  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") /
      "a value calculated before the derivative is a constant"_test = []<class B>() {
    const core::Context context{B()};
    const auto [e, rho] = some_states();
    const auto size = static_cast<LocalIndex>(rho.size());
    const Reaction reaction{.k = {table}, .temperature = temperature};
    std::vector<double> by_gradient(rho.size());
    std::vector<double> by_jvp(rho.size());
    context.backend().for_each(
        {.begin = 0, .end = size},
        [reaction, e = e.data(), rho = rho.data(), g = by_gradient.data(),
         j = by_jvp.data()](LocalIndex i) {
          const double T = reaction.temperature(std::array{e[i], rho[i]});
          const auto at_constant_T = [&](double x) { return reaction.rate(x, T); };
          g[i] = core::gradient(at_constant_T, rho[i]);
          j[i] = core::jvp(at_constant_T, rho[i], 1.0).derivative;
        });
    context.backend().wait();
    for (std::size_t i = 0; i < rho.size(); ++i) {
      const stated_derivatives::ByHand state{.e = e[i], .rho = rho[i]};
      const double want = RateByHand{.rho = rho[i], .T = state.T}.by_rho();
      expect_close(by_gradient[i], want, i);
      expect_close(by_jvp[i], want, i);
    }
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") /
      tag("fn:ansatz::core::WithDerivative") /
      "functions that state their derivative call each other"_test = []<class B>() {
    const core::Context context{B()};
    const auto [e, rho] = some_states();
    const auto size = static_cast<LocalIndex>(rho.size());
    std::vector<double> first(rho.size());
    std::vector<double> second(rho.size());
    context.backend().for_each(
        {.begin = 0, .end = size}, [e = e.data(), rho = rho.data(), first = first.data(),
                                    second = second.data()](LocalIndex i) {
          const core::WithDerivative f{ExpOfTemperature{temperature}};
          const auto slope = [&](double x) {
            return core::gradient([&](double y) { return f(std::array{y, rho[i]}); }, x);
          };
          const auto [value, derivative] = core::jvp(slope, e[i], 1.0);
          first[i] = value;
          second[i] = derivative;
        });
    context.backend().wait();
    for (std::size_t i = 0; i < rho.size(); ++i) {
      const stated_derivatives::ByHand state{.e = e[i], .rho = rho[i]};
      const double exp = std::exp(state.T / 1000);
      const double dT = state.slope(0) / 1000;
      expect_close(first[i], exp * dT, i);
      expect_close(second[i], exp * (dT * dT + state.curvature(0, 0) / 1000), i);
    }
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::for_each") / tag("fn:ansatz::core::gradient") /
      "a point that fails does not change the others"_test = []<class B>() {
    const core::Context context{B()};
    std::vector<double> slopes(9);
    const auto result = core::for_each(
        context, {.begin = 0, .end = 9}, [slopes = slopes.data()](LocalIndex i) {
          const double slope = core::gradient([](double x) { return cube(x); }, 5.0 - i);
          if (slope == 0) { return EvaluationError::invalid_state; }
          slopes[i] = slope;
          return EvaluationError::none;
        });
    expect(not result) << fatal;
    expect(that % result.error().message == "invalid_state at index 5"sv);
    expect(that % slopes == std::vector<double>{75, 48, 27, 12, 3, 0, 3, 12, 27});
  } | std::tuple<Backends...>{};

  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::gradient") /
      "a kernel differentiates in each lane of a batch"_test = []<class B>() {
    const core::Context context{B()};
    const Field u{.numbers = {1, 2, 3, 4, 5, 6, 7}};  // the last batch is not full
    Field slopes{std::vector<double>(7)};
    const auto kernel = [k = Polynomial{table}](const auto& /*batch*/, const auto& in, auto& out) {
      const auto& [x] = in;
      out[0] = core::gradient([&](auto y) { return y * k(y); }, x[0]);
      return EvaluationError::none;
    };
    const auto result = core::run_pass(context, core::CellBatches<4>({.begin = 0, .end = 7}), kernel,
                                       std::tuple{core::gather_from(u, OnePerCell{})},
                                       core::scatter_into<core::Combine::add>(slopes, OnePerCell{}));
    expect(static_cast<bool>(result));
    for (std::size_t i = 0; i < 7; ++i) {
      const double x = u.numbers[i];
      expect_close(slopes.numbers[i], table[0] + x * (2 * table[1] + x * 3 * table[2]), i);
    }
  } | std::tuple<Backends...>{};
}
}  // namespace

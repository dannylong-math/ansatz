// Derivatives through a whole kernel: evaluate, a function at each point, integrate.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include "cell_support.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <tuple>

namespace {
using namespace boost::ut;
using namespace cell_support;
namespace core = ansatz::core;
namespace eval = ansatz::tensor::eval;

constexpr auto targets = eval::value + eval::gradient;

template <class C>
using Fields = C::Evaluator::template Fields<targets>;

// What happens at a point: the source u_0 u_1 for each component, and the flux u_0 grad u.
template <class C>
struct PointFunction {
  Fields<C>::Output operator()(const typename Fields<C>::Input& in) const {
    const auto u = in.value();
    const typename C::Real source = u[0] * u[1];
    typename Fields<C>::Output out;
    out.set_source({source, source});
    out.set_flux(u[0] * in.gradient());
    return out;
  }
};

template <class C>
typename C::Evaluator::CellValues residual(const typename C::Evaluator& evaluator,
                                           const typename C::Evaluator::CellValues& u) {
  auto fields = evaluator.evaluate(targets, u);
  evaluator.for_each_point(fields, PointFunction<C>());
  typename C::Evaluator::CellValues out{};
  evaluator.integrate(targets, fields, out);
  return out;
}

// Its derivative along v, with that of the function at each point written by hand.
template <class C>
typename C::Evaluator::CellValues derivative(const typename C::Evaluator& evaluator,
                                             const typename C::Evaluator::CellValues& u,
                                             const typename C::Evaluator::CellValues& v) {
  using Real = C::Real;
  const auto at_u = evaluator.evaluate(targets, u);
  auto fields = evaluator.evaluate(targets, v);
  evaluator.for_each_point([&](std::size_t q) {
    const auto value = at_u.value(q);
    const auto slope = at_u.gradient(q);
    const auto direction = fields.value(q);
    auto flux = fields.gradient(q);
    for (std::size_t c = 0; c < 2; ++c) {
      for (std::size_t d = 0; d < C::dimension; ++d) {
        flux[c, d] = value[0] * flux[c, d] + direction[0] * slope[c, d];
      }
    }
    const Real source = direction[0] * value[1] + value[0] * direction[1];
    fields.set_source(q, {source, source});
    fields.set_flux(q, flux);
  });
  typename C::Evaluator::CellValues out{};
  evaluator.integrate(targets, fields, out);
  return out;
}

// The same, with that of the function at each point from Enzyme.
template <class C>
typename C::Evaluator::CellValues point_derivative(const typename C::Evaluator& evaluator,
                                                   const typename C::Evaluator::CellValues& u,
                                                   const typename C::Evaluator::CellValues& v) {
  const auto at_u = evaluator.evaluate(targets, u);
  auto fields = evaluator.evaluate(targets, v);
  evaluator.for_each_point([&](std::size_t q) {
    fields.store(q, core::jvp(PointFunction<C>(), at_u.read(q), fields.read(q)).derivative);
  });
  typename C::Evaluator::CellValues out{};
  evaluator.integrate(targets, fields, out);
  return out;
}

const suite<"cell derivatives"> cell_derivatives_suite = [] {
  tag("fn:ansatz::tensor::CellEvaluator") / tag("fn:ansatz::tensor::PointFields::read") /
      tag("fn:ansatz::tensor::PointFields::store") / tag("fn:ansatz::core::jvp") /
      "a kernel can be differentiated as a whole and at each point"_test = []<class C>() {
    const auto evaluator = C::evaluator();
    const auto u = polynomial_at_nodes<C>();
    typename C::Evaluator::CellValues v{};
    for (std::size_t i = 0; i < v.size(); ++i) {
      for (int l = 0; l < lanes<typename C::Real>; ++l) {
        set_lane(v[i], l, static_cast<double>((7 * i + 3) % 11) / 8 - 0.5 + l);
      }
    }
    const auto f = [&](const C::Evaluator::CellValues& x) { return residual<C>(evaluator, x); };
    const auto [value, got] = core::jvp(f, u, v);
    const auto plain = residual<C>(evaluator, u);
    const auto want = derivative<C>(evaluator, u, v);
    const auto at_points = point_derivative<C>(evaluator, u, v);
    for (int l = 0; l < lanes<typename C::Real>; ++l) {
      double size = 0;
      for (const auto& x : want) { size = std::max(size, std::abs(double{lane(x, l)})); }
      expect(that % size > 1.0) << "there is something to compare";
      for (std::size_t i = 0; i < want.size(); ++i) {
        expect(approx(lane(got[i], l) / size, lane(want[i], l) / size, tolerance<typename C::Real>))
            << "lane=" << l << "value=" << i;
        expect(approx(lane(at_points[i], l) / size, lane(want[i], l) / size,
                      tolerance<typename C::Real>))
            << "lane=" << l << "value=" << i;
        expect(approx(lane(value[i], l) / size, lane(plain[i], l) / size,
                      tolerance<typename C::Real>))
            << "lane=" << l << "value=" << i;
      }
    }
  } | std::tuple<Cell<MorePoints, 1, 2, double>, Cell<MorePoints, 2, 2, Simd<double, 4>>,
                 Cell<MorePoints, 3, 2, double>, Cell<MorePoints, 3, 2, Simd<double, 4>>,
                 Cell<NoInterpolation, 3, 2, double>, Cell<NoInterpolation, 3, 2, Simd<double, 4>>,
                 Cell<FewerPoints, 2, 2, Simd<float, 8>>>{};
};
}  // namespace

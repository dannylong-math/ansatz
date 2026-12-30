#include <boost/ut.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include "../allocation_counter.hpp"
#include "cell_support.hpp"

#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <tuple>

namespace {
using namespace boost::ut;
using namespace cell_support;
namespace eval = ansatz::tensor::eval;

// x^2 at the nodes, so its integral over a cell from 0 to the lengths is known. The length along x
// differs between lanes.
template <class C>
typename C::Evaluator::CellValues squares_at_nodes() {
  typename C::Evaluator::CellValues u{};
  for (std::size_t i = 0; i < u.size(); ++i) {
    const double x = C::Basis::nodes()[C::split(i, C::Basis::node_count)[0]];
    for (int l = 0; l < lanes<typename C::Real>; ++l) {
      set_lane(u[i], l, x * x * C::length(0, l) * C::length(0, l));
    }
  }
  return u;
}

const suite<"sum over points"> sum_suite = [] {
  tag("fn:ansatz::tensor::CellEvaluator::sum") / "takes each point once"_test = []<class C>() {
    std::array<int, C::Evaluator::point_count> calls{};
    const double sum = C::evaluator().sum([&](std::size_t q) {
      ++calls[q];
      return static_cast<double>(q + 1);
    });
    constexpr std::size_t points = C::Evaluator::point_count;
    expect(that % sum == static_cast<double>(points * (points + 1)) / 2);
    for (const int count : calls) { expect(that % count == 1); }
  } | std::tuple<Cell<LagrangeBasis<Gauss, 1, Gauss, 1>, 3, 1, double>,
                 Cell<MorePoints, 1, 1, double>, Cell<MorePoints, 3, 1, double>>{};

  tag("fn:ansatz::tensor::CellEvaluator::sum") / tag("fn:ansatz::tensor::CellEvaluator::weight") /
      "gives an integral for each lane"_test = []<class C>() {
        using Real = C::Real;
        const auto evaluator = C::evaluator();
        const auto fields = evaluator.evaluate(eval::value + eval::gradient, squares_at_nodes<C>());
        SmallVector<Real, 2> integrals;
        expect(that % count_allocations([&] {
          // Several sums at once: of x^2, and of its derivative 2 x.
          integrals = evaluator.sum([&](std::size_t q) {
            const Real w = evaluator.weight(q);
            return SmallVector<Real, 2>(w * fields.value(q)[0], w * fields.gradient(q)[0, 0]);
          });
        }) == 0);
        for (int l = 0; l < lanes<Real>; ++l) {
          const double x = C::length(0, l);
          const double area = C::length(1, l);
          expect(approx(lane(integrals[0], l), area * x * x * x / 3, 10 * tolerance<Real>)) << l;
          expect(approx(lane(integrals[1], l), area * x * x, 10 * tolerance<Real>)) << l;
        }
      } | std::tuple<Cell<MorePoints, 2, 1, double>, Cell<MorePoints, 2, 1, Simd<double, 4>>,
                     Cell<NoInterpolation, 2, 1, Simd<float, 8>>>{};
};

// A product that is not calculated yet refers to a vector that is gone when it is added.
using Example = Cell<MorePoints, 2, 1, double>::Evaluator;
template <class Function>
concept CanBeSummed = requires(const Example& evaluator, Function f) { evaluator.sum(f); };
template <class Result>
using Returning = std::function<Result(std::size_t)>;
using Vector = SmallVector<double, 2>;
static_assert(CanBeSummed<Returning<double>> and CanBeSummed<Returning<Vector>>);
static_assert(not CanBeSummed<Returning<decltype(2.0 * Vector())>>);
static_assert(not CanBeSummed<Returning<void>>);
// Adding true to true gives true, and small integers overflow.
static_assert(CanBeSummed<Returning<int>> and not CanBeSummed<Returning<bool>>);
static_assert(not CanBeSummed<Returning<unsigned char>> and not CanBeSummed<Returning<short>>);
static_assert(not CanBeSummed<Returning<std::string>>); // it could allocate
}  // namespace

#include <boost/ut.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/tensor/point_evaluator.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include "../allocation_counter.hpp"
#include "cell_support.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace {
using namespace boost::ut;
using namespace cell_support;
namespace eval = ansatz::tensor::eval;
using ansatz::tensor::PointEvaluator;

template <class C, int MaxPoints>
using Evaluator = PointEvaluator<typename C::Basis, static_cast<int>(C::dimension),
                                 static_cast<int>(C::components), typename C::Real, MaxPoints>;

// Points in a cell, which can differ between lanes. An evaluator refers to them.
template <class C>
struct Points {
  using Real = C::Real;
  std::vector<SmallVector<Real, C::dimension>> places;
  std::vector<Real> weights;

  // The points and weights of the basis.
  static Points of_basis() {
    Points points;
    for (std::size_t q = 0; q < C::Evaluator::point_count; ++q) {
      const auto x = place_of_point<C>(q);
      const auto along = C::split(q, C::Basis::point_count);
      double weight = 1;
      SmallVector<Real, C::dimension> place;
      for (std::size_t d = 0; d < C::dimension; ++d) {
        weight *= C::Basis::weights()[along[d]];
        for (int l = 0; l < lanes<Real>; ++l) { set_lane(place[d], l, x[d]); }
      }
      Real same{};
      for (int l = 0; l < lanes<Real>; ++l) { set_lane(same, l, weight); }
      points.places.push_back(place);
      points.weights.push_back(same);
    }
    return points;
  }

  // Seven points without any pattern, others in each lane. The weights do not add up to 1.
  static Points scattered() {
    Points points;
    for (int q = 0; q < 7; ++q) {
      SmallVector<Real, C::dimension> place;
      Real weight{};
      for (int l = 0; l < lanes<Real>; ++l) {
        for (std::size_t d = 0; d < C::dimension; ++d) {
          const int k = 37 * q + 11 * l + 23 * static_cast<int>(d) + 5;
          set_lane(place[d], l, (k % 41) / 41.0);
        }
        set_lane(weight, l, (1 + (q + l) % 5) / 16.0);
      }
      points.places.push_back(place);
      points.weights.push_back(weight);
    }
    return points;
  }

  template <int MaxPoints>
  [[nodiscard]] Evaluator<C, MaxPoints> evaluator() const {
    std::array<Real, C::dimension> lengths{};
    for (std::size_t d = 0; d < C::dimension; ++d) {
      for (int l = 0; l < lanes<Real>; ++l) { set_lane(lengths[d], l, C::length(d, l)); }
    }
    return Evaluator<C, MaxPoints>(lengths, places, weights);
  }
};

// The largest difference between two lists of numbers, relative to the largest of the second.
template <class List>
double difference(const List& got, const List& want) {
  using Real = std::remove_cvref_t<decltype(want[0])>;
  double largest = 0;
  double error = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    for (int l = 0; l < lanes<Real>; ++l) {
      largest = std::max(largest, std::abs(double{lane(want[i], l)}));
      const double e = std::abs(double{lane(got[i], l)} - lane(want[i], l));
      if (!(e <= error)) { error = e; }  // also if it is NaN
    }
  }
  return largest > 0 ? error / largest : error;
}

// The memory is that of the largest number of points, for 3 components and 4 lanes of double.
using Example = Evaluator<Cell<MorePoints, 3, 3, Simd<double, 4>>, 10>;
static_assert(Example::scratch_bytes<eval::value, eval::divergence> == (3 + 1) * 10 * 4 * 8);
static_assert(std::is_trivially_copyable_v<Example>);

const suite<"point evaluator"> point_evaluator_suite = [] {
  tag("fn:ansatz::tensor::PointEvaluator") / "agrees with a cell evaluator at its points"_test =
      []<class C>() {
        using Real = C::Real;
        constexpr auto both = eval::value + eval::gradient;
        constexpr int count = static_cast<int>(C::Evaluator::point_count);
        const auto on_grid = C::evaluator();
        const auto points = Points<C>::of_basis();
        // There is room for more points than there are.
        const auto anywhere = points.template evaluator<count + 3>();
        const auto u = polynomial_at_nodes<C>();

        const auto want = on_grid.evaluate(both, u);
        const auto got = anywhere.evaluate(both, u);
        std::vector<Real> got_numbers;
        std::vector<Real> want_numbers;
        for (std::size_t q = 0; q < C::Evaluator::point_count; ++q) {
          for (std::size_t i = 0; i < want.read(q).size(); ++i) {
            got_numbers.push_back(got.read(q)[i]);
            want_numbers.push_back(want.read(q)[i]);
          }
          expect(that % difference(std::array{anywhere.weight(q)}, std::array{on_grid.weight(q)}) <
                 tolerance<Real>);
        }
        expect(that % difference(got_numbers, want_numbers) < tolerance<Real>) << "evaluate";
      } |
      all_cells{};

  tag("fn:ansatz::tensor::PointEvaluator::evaluate") /
      "reproduces polynomials at any points, others in each lane"_test = []<class C>() {
        const auto points = Points<C>::scattered();
        const auto evaluator = points.template evaluator<7>();
        const auto u = polynomial_at_nodes<C>();
        const auto both = evaluator.evaluate(eval::value + eval::gradient, u);
        const auto values = evaluator.evaluate(eval::value, u);
        const auto gradients = evaluator.evaluate(eval::gradient, u);
        constexpr double size = 40.0 * C::components;  // of the largest derivative
        const auto expect_near = [&](const auto& got, int l, double want, std::size_t q) {
          expect(approx(lane(got, l) / size, want / size, tolerance<typename C::Real>))
              << "lane=" << l << "point=" << q;
        };
        for (std::size_t q = 0; q < 7; ++q) {
          for (int l = 0; l < lanes<typename C::Real>; ++l) {
            std::array<double, C::dimension> x{};
            for (std::size_t d = 0; d < x.size(); ++d) { x[d] = lane(points.places[q][d], l); }
            for (std::size_t c = 0; c < C::components; ++c) {
              const Polynomial<C> want(x, c, l);
              expect_near(both.value(q)[c], l, want.value, q);
              expect_near(values.value(q)[c], l, want.value, q);
              for (std::size_t d = 0; d < C::dimension; ++d) {
                expect_near(both.gradient(q)[c, d], l, want.gradient[d], q);
                expect_near(gradients.gradient(q)[c, d], l, want.gradient[d], q);
              }
            }
          }
        }
      } |
      all_cells{};

  tag("fn:ansatz::tensor::PointEvaluator::evaluate") / "adds up the divergence"_test =
      []<class C>() {
        const auto points = Points<C>::scattered();
        const auto evaluator = points.template evaluator<7>();
        const auto u = polynomial_at_nodes<C>();
        auto fields = evaluator.evaluate(eval::divergence, u);
        evaluator.evaluate(u, fields);  // again, over the earlier results
        const auto gradients = evaluator.evaluate(eval::gradient, u);
        for (std::size_t q = 0; q < 7; ++q) {
          typename C::Real trace{};
          for (std::size_t c = 0; c < C::components; ++c) { trace += gradients.gradient(q)[c, c]; }
          expect(that % difference(std::array{fields.divergence(q)}, std::array{trace}) <
                 100 * tolerance<typename C::Real>)
              << q;
        }
      } |
      cells_with_divergence{};

  tag("fn:ansatz::tensor::PointEvaluator") / "allocates nothing"_test = [] {
    using C = Cell<MorePoints, 3, 3, Simd<double, 4>>;
    const auto points = Points<C>::scattered();
    const auto u = polynomial_at_nodes<C>();
    expect(that % count_allocations([&] {
      const auto evaluator = points.evaluator<7>();
      static_cast<void>(evaluator.evaluate(eval::value + eval::gradient, u));
    }) == 0);
  };
};
}  // namespace

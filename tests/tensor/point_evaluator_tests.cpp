#include <boost/ut.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/tensor/point_evaluator.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include "../allocation_counter.hpp"
#include "../child_process.hpp"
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

// Checks (u, E^T W s) = (E u, W s), where E evaluates the targets at scattered points and W holds
// their weights.
template <class C, eval::TargetSet auto targets>
void check_transpose(const char* name) {
  using Real = C::Real;
  using Fields = Evaluator<C, 7>::template Fields<targets>;
  const auto points = Points<C>::scattered();
  const auto evaluator = points.template evaluator<7>();
  const auto u = polynomial_at_nodes<C>();
  const Fields evaluated = evaluator.evaluate(targets, u);
  Fields stored;
  Real at_points{};
  Real size{};
  for (std::size_t q = 0; q < 7; ++q) {
    typename Fields::Output out;
    for (std::size_t i = 0; i < out.size(); ++i) {
      out[i] = static_cast<float>((5 * q + 3 * i) % 11) - 4.5F;
      Real volume = points.weights[q];
      for (std::size_t d = 0; d < C::dimension; ++d) {
        for (int l = 0; l < lanes<Real>; ++l) {
          set_lane(volume, l, lane(volume, l) * C::length(d, l));
        }
      }
      const Real term = volume * out[i] * evaluated.read(q)[i];
      at_points += term;
      size += ansatz::core::abs(term);
    }
    stored.store(q, out);
  }
  typename C::Evaluator::CellValues integrated{};
  evaluator.integrate(targets, stored, integrated);
  Real at_nodes{};
  for (std::size_t i = 0; i < u.size(); ++i) { at_nodes += u[i] * integrated[i]; }
  for (int l = 0; l < lanes<Real>; ++l) {
    // The size is 0 for the gradient of a constant.
    expect(approx(lane(at_nodes, l), lane(at_points, l),
                  10 * tolerance<Real> * (lane(size, l) + 1e-3)))
        << name << "lane=" << l;
  }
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

        typename C::Evaluator::CellValues got_integrals{};
        typename C::Evaluator::CellValues want_integrals{};
        anywhere.integrate(both, got, got_integrals);
        on_grid.integrate(both, want, want_integrals);
        expect(that % difference(got_integrals, want_integrals) < tolerance<Real>) << "integrate";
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

  tag("fn:ansatz::tensor::PointEvaluator::integrate") / "is the transpose of evaluate"_test =
      []<class C>() {
        check_transpose<C, eval::value>("value");
        check_transpose<C, eval::gradient>("gradient");
        check_transpose<C, eval::value + eval::gradient>("both");
      } |
      all_cells{};

  tag("fn:ansatz::tensor::PointEvaluator::integrate") /
      tag("fn:ansatz::tensor::PointEvaluator::evaluate") / "handles the divergence"_test =
      []<class C>() {
        check_transpose<C, eval::divergence>("divergence");
        check_transpose<C, eval::divergence + eval::gradient + eval::value>("all");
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

  tag("fn:ansatz::tensor::PointEvaluator::sum") /
      tag("fn:ansatz::tensor::PointEvaluator::for_each_point") / "take each point once"_test = [] {
    using C = Cell<MorePoints, 3, 1, double>;
    const auto points = Points<C>::scattered();
    const auto evaluator = points.evaluator<9>();
    std::array<int, 9> calls{};
    expect(that % evaluator.sum([](std::size_t q) { return static_cast<int>(q) + 1; }) == 28);
    evaluator.for_each_point([&](std::size_t q) { ++calls[q]; });
    expect(that % calls == std::array{1, 1, 1, 1, 1, 1, 1, 0, 0});
    using Vector = SmallVector<double, 2>;
    const Vector several = evaluator.sum([](std::size_t q) { return Vector(1, 2.0 * q); });
    expect(that % several[0] == 7.0);
    expect(that % several[1] == 42.0);
  };

  tag("fn:ansatz::tensor::PointEvaluator::for_each_point") /
      "replaces what was evaluated at every point"_test = [] {
    using C = Cell<MorePoints, 2, 2, Simd<double, 4>>;
    const auto points = Points<C>::scattered();
    const auto evaluator = points.evaluator<9>();
    auto fields = evaluator.evaluate(eval::value, polynomial_at_nodes<C>());
    const auto before = fields;
    using Fields = decltype(fields);
    evaluator.for_each_point(fields, [](const Fields::Input& in) {
      Fields::Output out;
      out.set_source(3 * in.value());
      return out;
    });
    evaluator.for_each_point([&](std::size_t q) {
      expect(ansatz::core::all_of(fields.value(q)[0] == 3 * before.value(q)[0])) << q;
      expect(ansatz::core::all_of(fields.value(q)[1] == 3 * before.value(q)[1])) << q;
    });
  };

  tag("fn:ansatz::tensor::PointEvaluator") / "rejects more points than it has room for"_test = [] {
    expect_asserts("max_point_count", [] {
      const auto points = Points<Cell<MorePoints, 2, 1, double>>::scattered();
      static_cast<void>(points.evaluator<6>());
    });
  };

  // The part of each cell with x < cut, which differs between lanes: a third point is only needed
  // in the last lane, and gets the weight 0 in the others. The first lane has no part at all.
  tag("fn:ansatz::tensor::PointEvaluator") / "integrates over other parts in each lane"_test = [] {
    using Real = Simd<double, 4>;
    using C = Cell<LagrangeBasis<Lobatto, 3, Gauss, 3>, 1, 1, Real>;
    constexpr std::array cuts{0.0, 1.0, 0.375, 0.75};
    Points<C> points{.places = std::vector<SmallVector<Real, 1>>(3),
                     .weights = std::vector<Real>(3)};
    for (int l = 0; l < 4; ++l) {
      const double cut = cuts[static_cast<std::size_t>(l)];
      const auto two = Gauss::quadrature<2>();
      const auto three = Gauss::quadrature<3>();
      for (std::size_t q = 0; q < 3; ++q) {
        const bool used = l == 3 or q < 2;
        const double x = l == 3 ? three.nodes[q] : two.nodes[used ? q : 0];
        const double weight = l == 3 ? three.weights[q] : two.weights[used ? q : 0];
        set_lane(points.places[q][0], l, cut > 0 ? cut * x : 0.5);
        set_lane(points.weights[q], l, used ? cut * weight : 0.0);
      }
    }
    const auto evaluator = points.evaluator<8>();
    const C::Evaluator::CellValues squares{0, 0.25, 1};  // x^2
    auto fields = evaluator.evaluate(eval::value, squares);
    const Real sum =
        evaluator.sum([&](std::size_t q) { return evaluator.weight(q) * fields.value(q)[0]; });
    C::Evaluator::CellValues out{100, 0, 0};
    evaluator.integrate(eval::value, fields, out);
    for (int l = 0; l < 4; ++l) {
      const double cut = cuts[static_cast<std::size_t>(l)];
      const double want = C::length(0, l) * cut * cut * cut / 3;
      expect(approx(lane(sum, l), want, 1e-14)) << l;
      expect(approx(lane(out[0] + out[1] + out[2], l), 100 + want, 1e-12)) << l << "is added";
    }
  };

  tag("fn:ansatz::tensor::PointEvaluator") / "a cell may have no points"_test = [] {
    using C = Cell<MorePoints, 2, 2, Simd<double, 4>>;
    const Points<C> none;
    const auto evaluator = none.evaluator<5>();
    expect(that % evaluator.point_count() == 0U);
    const auto u = polynomial_at_nodes<C>();
    constexpr auto all = eval::value + eval::gradient + eval::divergence;
    auto fields = evaluator.evaluate(all, u);
    int calls = 0;
    evaluator.for_each_point([&](std::size_t /*q*/) { ++calls; });
    evaluator.for_each_point(fields, [&](const decltype(fields)::Input& /*in*/) {
      ++calls;
      return decltype(fields)::Output();
    });
    const auto sum = evaluator.sum([&](std::size_t q) {
      ++calls;
      return evaluator.weight(q);
    });
    expect(that % calls == 0);
    expect(ansatz::core::all_of(sum == Simd<double, 4>(0)));
    auto out = u;
    evaluator.integrate(all, fields, out);
    expect(that % difference(out, u) == 0.0);
  };

  tag("fn:ansatz::tensor::PointEvaluator") / "allocates nothing"_test = [] {
    using C = Cell<MorePoints, 3, 3, Simd<double, 4>>;
    const auto points = Points<C>::scattered();
    const auto u = polynomial_at_nodes<C>();
    auto out = u;
    expect(that % count_allocations([&] {
      const auto evaluator = points.evaluator<7>();
      const auto fields = evaluator.evaluate(eval::value + eval::gradient, u);
      evaluator.integrate(eval::value + eval::gradient, fields, out);
    }) == 0);
  };
};
}  // namespace

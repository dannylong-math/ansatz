#include <boost/ut.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include "../allocation_counter.hpp"
#include "cell_support.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace {
using namespace boost::ut;
using namespace cell_support;
namespace eval = ansatz::tensor::eval;

// Numbers between -1 and 1 without any pattern, the same in each run.
class Random {
public:
  template <class Real>
  Real number() {
    Real result = 0;
    for (int l = 0; l < lanes<Real>; ++l) { set_lane(result, l, next()); }
    return result;
  }
  template <class Array>
  void fill(Array&& numbers) {
    for (auto& x : numbers) { x = number<std::remove_cvref_t<decltype(x)>>(); }
  }

private:
  double next() {
    state_ = state_ * 6364136223846793005U + 1442695040888963407U;
    return static_cast<double>(state_ >> 40U) / (1U << 23U) - 1;
  }
  std::uint64_t state_ = 41;
};

// Checks (u, E^T W s) = (E u, W s) for random u and s, where E evaluates the targets and W holds
// the weights of the points.
template <class C, eval::TargetSet auto targets>
void check_transpose(const char* name) {
  using Evaluator = C::Evaluator;
  const auto evaluator = C::evaluator();
  Random random;
  typename Evaluator::CellValues u{};
  random.fill(u);
  const auto evaluated = evaluator.evaluate(targets, u);

  typename Evaluator::template Fields<targets> stored;
  for (std::size_t c = 0; c < C::components; ++c) {
    if constexpr (targets.contains(eval::value)) { random.fill(stored.values(c)); }
    if constexpr (targets.contains(eval::gradient)) {
      for (std::size_t d = 0; d < C::dimension; ++d) { random.fill(stored.derivatives(c, d)); }
    }
  }
  if constexpr (targets.contains(eval::divergence)) { random.fill(stored.divergences()); }
  typename Evaluator::CellValues integrated{};
  evaluator.integrate(targets, stored, integrated);

  for (int l = 0; l < lanes<typename C::Real>; ++l) {
    double at_nodes = 0;
    double at_points = 0;
    double size = 0;
    for (std::size_t i = 0; i < u.size(); ++i) {
      at_nodes += double{lane(u[i], l)} * lane(integrated[i], l);
    }
    const auto add = [&](std::size_t q, const auto& a, const auto& b) {
      const double term = C::weight(q, l) * lane(a, l) * lane(b, l);
      at_points += term;
      size += term > 0 ? term : -term;
    };
    for (std::size_t q = 0; q < Evaluator::point_count; ++q) {
      for (std::size_t c = 0; c < C::components; ++c) {
        if constexpr (targets.contains(eval::value)) {
          add(q, evaluated.value(q)[c], stored.value(q)[c]);
        }
        if constexpr (targets.contains(eval::gradient)) {
          for (std::size_t d = 0; d < C::dimension; ++d) {
            add(q, evaluated.gradient(q)[c, d], stored.gradient(q)[c, d]);
          }
        }
      }
      if constexpr (targets.contains(eval::divergence)) {
        add(q, evaluated.divergence(q), stored.divergence(q));
      }
    }
    // The size is 0 for the gradient of a constant.
    expect(approx(at_nodes, at_points, tolerance<typename C::Real> * (size + 1e-3)))
        << name << "lane=" << l;
  }
}

const suite<"integrate"> integrate_suite = [] {
  tag("fn:ansatz::tensor::CellEvaluator::integrate") / "is the transpose of evaluate"_test =
      []<class C>() {
        check_transpose<C, eval::value>("value");
        check_transpose<C, eval::gradient>("gradient");
        check_transpose<C, eval::value + eval::gradient>("both");
      } |
      all_cells{};

  tag("fn:ansatz::tensor::CellEvaluator::integrate") / "is the transpose of the divergence"_test =
      []<class C>() {
        check_transpose<C, eval::divergence>("divergence");
        check_transpose<C, eval::divergence + eval::value>("divergence and value");
        check_transpose<C, eval::divergence + eval::gradient + eval::value>("all");
      } |
      cells_with_divergence{};

  // The integral of a polynomial times each function of the basis adds up to that of the
  // polynomial.
  tag("fn:ansatz::tensor::CellEvaluator::integrate") /
      tag("fn:ansatz::tensor::CellEvaluator::for_each_point") /
      tag("fn:ansatz::tensor::CellEvaluator::weight") / "adds an integral over the cell"_test = [] {
    using C = Cell<MorePoints, 2, 1, double>;
    const auto evaluator = C::evaluator();
    const double volume = C::length(0, 0) * C::length(1, 0);
    C::Evaluator::Fields<eval::value> fields;
    C::Evaluator::CellValues out{};
    out[4] = 100;
    double sum_of_weights = 0;
    const int allocated = count_allocations([&] {
      evaluator.for_each_point([&](std::size_t q) {
        const double x = place_of_point<C>(q)[0];
        fields.set_source(q, SmallVector<double, 1>(x * x * x));
        sum_of_weights += evaluator.weight(q);
      });
      evaluator.integrate(eval::value, fields, out);
    });
    double sum = 0;
    for (const double x : out) { sum += x; }
    expect(approx(sum, 100 + volume / 4, 1e-12)) << "added to what was there";
    expect(approx(sum_of_weights, volume, 1e-13));
    expect(that % allocated == 0);
  };

  tag("fn:ansatz::tensor::CellEvaluator::integrate") / "takes a part of what is stored"_test = [] {
    using C = Cell<MorePoints, 2, 1, double>;
    const auto evaluator = C::evaluator();
    const auto both = evaluator.evaluate(eval::value + eval::gradient, polynomial_at_nodes<C>());
    const auto gradient = evaluator.evaluate(eval::gradient, polynomial_at_nodes<C>());
    C::Evaluator::CellValues out{};
    C::Evaluator::CellValues want{};
    evaluator.integrate(eval::gradient, both, out);
    evaluator.integrate(eval::gradient, gradient, want);
    expect(that % out == want);
  };
};

// Two points between three nodes on a line, with one of the matrices spoiled. Zero times a number
// from it is NaN, so an integral that uses it without need shows.
template <bool SpoilsDerivative>
struct Spoiled {
  using Base = LagrangeBasis<Lobatto, 3, Gauss, 2>;
  static constexpr std::size_t node_count = 3;
  static constexpr std::size_t point_count = 2;
  static constexpr bool is_collocated = false;
  static constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  static constexpr SmallMatrix<double, 2, 3> spoiled{{{nan, nan, nan}, {nan, nan, nan}}};
  static constexpr SmallMatrix<double, 2, 3> interpolation() {
    return SpoilsDerivative ? Base::interpolation() : spoiled;
  }
  static constexpr SmallMatrix<double, 2, 3> derivative() {
    return SpoilsDerivative ? spoiled : Base::derivative();
  }
  static constexpr SmallVector<double, 2> weights() { return Base::weights(); }
};

template <class Evaluator, eval::TargetSet Targets>
double sum_of_integrals(const Evaluator& evaluator, Targets targets) {
  typename Evaluator::template Fields<Targets{}> fields;
  typename Evaluator::CellValues out{};
  evaluator.integrate(targets, fields, out);
  double sum = 0;
  for (const double x : out) { sum += x; }
  return sum;
}

const suite<"integrate without waste"> without_waste_suite = [] {
  tag("fn:ansatz::tensor::CellEvaluator::integrate") / "uses only the matrices it needs"_test = [] {
    const CellEvaluator<Spoiled<true>, 2, 1, double> values(std::array{1.0, 1.0});
    expect(that % sum_of_integrals(values, eval::value) == 0.0) << "no derivatives for values";
    // Along a single direction, a derivative needs no interpolation.
    const CellEvaluator<Spoiled<false>, 1, 1, double> gradients(std::array{1.0});
    expect(that % sum_of_integrals(gradients, eval::gradient) == 0.0);
  };
};

// What cannot be stored cannot be integrated.
using Example = Cell<MorePoints, 2, 1, double>::Evaluator;
template <class Fields, auto targets>
concept Integrates = requires(const Example& evaluator, const Fields& fields,
                              Example::CellValues& out) { evaluator.integrate(targets, fields, out); };
static_assert(Integrates<Example::Fields<eval::value, eval::gradient>, eval::gradient>);
static_assert(not Integrates<Example::Fields<eval::value, eval::gradient>, eval::value>);
}  // namespace

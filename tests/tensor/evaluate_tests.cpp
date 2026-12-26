#include <boost/ut.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include "../allocation_counter.hpp"
#include "cell_support.hpp"

#include <array>
#include <cstddef>

namespace {
using namespace boost::ut;
using namespace cell_support;
namespace eval = ansatz::tensor::eval;

// Relative to numbers of size 1 to 100, the size of the gradients.
template <class Real>
void expect_near(const Real& got, int l, double want, double size, std::size_t q) {
  expect(approx(lane(got, l) / size, want / size, tolerance<Real>))
      << "lane=" << l << "point=" << q;
}

// A size for the errors in gradients: that of the largest derivative.
template <class Cell>
constexpr double steepness = 40.0 * Cell::components;

const suite<"evaluate"> evaluate_suite = [] {
  tag("fn:ansatz::tensor::CellEvaluator::evaluate") / "reproduces polynomials"_test =
      []<class C>() {
        const auto evaluator = C::evaluator();
        const auto u = polynomial_at_nodes<C>();
        const auto both = evaluator.evaluate(eval::value + eval::gradient, u);
        const auto values = evaluator.evaluate(eval::value, u);
        const auto gradients = evaluator.evaluate(eval::gradient, u);
        for (std::size_t q = 0; q < C::Evaluator::point_count; ++q) {
          for (std::size_t c = 0; c < C::components; ++c) {
            for (int l = 0; l < lanes<typename C::Real>; ++l) {
              const Polynomial<C> want(place_of_point<C>(q), c, l);
              const double size = steepness<C>;
              expect_near(both.value(q)[c], l, want.value, size / 10, q);
              expect_near(values.value(q)[c], l, want.value, size / 10, q);
              for (std::size_t d = 0; d < C::dimension; ++d) {
                expect_near(both.gradient(q)[c, d], l, want.gradient[d], size, q);
                expect_near(gradients.gradient(q)[c, d], l, want.gradient[d], size, q);
              }
            }
          }
        }
      } |
      all_cells{};

  tag("fn:ansatz::tensor::CellEvaluator::evaluate") / "adds up the divergence"_test =
      []<class C>() {
        const auto evaluator = C::evaluator();
        const auto u = polynomial_at_nodes<C>();
        const auto alone = evaluator.evaluate(eval::divergence, u);
        const auto all = evaluator.evaluate(eval::value + eval::divergence + eval::gradient, u);
        for (std::size_t q = 0; q < C::Evaluator::point_count; ++q) {
          for (int l = 0; l < lanes<typename C::Real>; ++l) {
            double want = 0;
            for (std::size_t c = 0; c < C::components; ++c) {
              want += Polynomial<C>(place_of_point<C>(q), c, l).gradient[c];
            }
            expect_near(alone.divergence(q), l, want, steepness<C>, q);
            expect_near(all.divergence(q), l, want, steepness<C>, q);
          }
        }
      } |
      cells_with_divergence{};

  tag("fn:ansatz::tensor::CellEvaluator::evaluate") / "fills memory that was used before"_test = [] {
    using C = Cell<MorePoints, 2, 2, double>;
    const auto evaluator = C::evaluator();
    // The gradient is only there to be stored later.
    C::Evaluator::Fields<eval::value + eval::divergence, eval::gradient> fields;
    constexpr std::size_t points = C::Evaluator::point_count;
    for (std::size_t q = 0; q < points; ++q) {
      fields.set_flux(q, SmallMatrix<double, 2, 2>({{7, 7}, {7, 7}}));
    }
    const auto u = polynomial_at_nodes<C>();
    expect(that % count_allocations([&] { evaluator.evaluate(u, fields); }) == 0);
    const double first = fields.divergence(5);
    evaluator.evaluate(u, fields);
    expect(that % fields.divergence(5) == first) << "and does not add to it";
    const auto want = evaluator.evaluate(eval::value + eval::divergence, u);
    expect(that % fields.value(5)[1] == want.value(5)[1]);
    expect(that % first == want.divergence(5));
    expect(that % fields.derivatives(1, 1)[5] == 7.0) << "what was not asked for stays";
  };
};
}  // namespace

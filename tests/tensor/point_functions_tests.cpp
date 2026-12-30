#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include "../allocation_counter.hpp"
#include "cell_support.hpp"

#include <cstddef>
#include <tuple>

namespace {
using namespace boost::ut;
using namespace cell_support;
namespace core = ansatz::core;
namespace eval = ansatz::tensor::eval;
using ansatz::tensor::PointInput;

constexpr auto both = eval::value + eval::gradient;

// What a point function takes and returns can be differentiated, and holds nothing else.
using Flux = Cell<MorePoints, 3, 2, double>::Evaluator::Fields<both, eval::gradient>;
static_assert(core::NumberArray<Flux::Input> and core::NumberArray<Flux::Output>);
static_assert(Flux::Input::size() == 8 and Flux::Output::size() == 6);
static_assert(core::PointValue<PointInput<Simd<float, 8>, 2, 2, eval::divergence>>);

template <class In>
concept HasDivergence = requires(const In& in) { in.divergence(); };
template <class Out>
concept TakesSource = requires(Out& out, SmallVector<double, 2> source) { out.set_source(source); };
static_assert(not HasDivergence<Flux::Input> and not TakesSource<Flux::Output>);

using all_kernels = std::tuple<Cell<MorePoints, 2, 2, double>, Cell<NoInterpolation, 3, 3, float>,
                               Cell<MorePoints, 3, 1, Simd<double, 4>>>;

template <class Array>
void expect_equal(const Array& got, const Array& want) {
  for (std::size_t i = 0; i < want.size(); ++i) { expect(core::all_of(got[i] == want[i])) << i; }
}

const suite<"point functions"> point_functions_suite = [] {
  tag("fn:ansatz::tensor::CellEvaluator::for_each_point") /
      "a point can store in any order"_test = []<class C>() {
        using Fields = C::Evaluator::template Fields<both>;
        const auto evaluator = C::evaluator();
        const auto u = polynomial_at_nodes<C>();
        const auto velocity = [] {
          SmallVector<typename C::Real, C::dimension> v;
          for (std::size_t d = 0; d < C::dimension; ++d) { v[d] = static_cast<float>(d + 1); }
          return v;
        }();
        Fields fields;
        evaluator.evaluate(u, fields);
        expect(that % count_allocations([&] {
          evaluator.for_each_point(fields, [&](const Fields::Input& in) {
            typename Fields::Output out;
            out.set_source(3 * in.value());
            out.set_flux(outer(in.value(), velocity) - 2 * in.gradient());
            return out;
          });
        }) == 0);

        // The same, stored apart from what is read.
        const Fields evaluated = evaluator.evaluate(both, u);
        Fields want;
        for (std::size_t q = 0; q < C::Evaluator::point_count; ++q) {
          want.set_source(q, 3 * evaluated.value(q));
          want.set_flux(q, outer(evaluated.value(q), velocity) - 2 * evaluated.gradient(q));
        }
        for (std::size_t q = 0; q < C::Evaluator::point_count; ++q) {
          expect_equal(fields.read(q), want.read(q));
        }
      } | all_kernels{};

  tag("fn:ansatz::tensor::CellEvaluator::for_each_point") /
      "what a point does not store is zero"_test = []<class C>() {
        using Fields = C::Evaluator::template Fields<both>;
        const auto evaluator = C::evaluator();
        Fields fields = evaluator.evaluate(both, polynomial_at_nodes<C>());
        evaluator.for_each_point(fields, [](const Fields::Input& in) {
          typename Fields::Output out;
          out.set_flux(in.gradient());
          return out;
        });
        typename C::Evaluator::CellValues out{};
        typename C::Evaluator::CellValues want{};
        evaluator.integrate(both, fields, out);
        evaluator.integrate(eval::gradient, fields, want);
        for (std::size_t i = 0; i < out.size(); ++i) {
          for (int l = 0; l < lanes<typename C::Real>; ++l) {
            expect(approx(lane(out[i], l), lane(want[i], l), 100 * tolerance<typename C::Real>));
          }
        }
      } | all_kernels{};

  tag("fn:ansatz::tensor::PointFields::read") / tag("fn:ansatz::tensor::PointFields::store") /
      "passes on all parts of a point"_test = [] {
        ansatz::tensor::PointFields<double, 2, 2, 3, both + eval::divergence> fields;
        fields.set_source(1, {1, 2});
        fields.set_flux(1, SmallMatrix<double, 2, 2>({{3, 4}, {5, 6}}));
        fields.set_pressure(1, 7);
        const auto in = fields.read(1);
        expect(that % in.value()[1] == 2.0);
        expect(that % in.gradient()[0, 1] == 4.0);
        expect(that % in.gradient()[1, 0] == 5.0);
        expect(that % in.divergence() == 7.0);
        decltype(fields)::Output out;
        out.set_pressure(8);
        out.set_source({9, 10});
        fields.store(1, out);
        expect(that % fields.divergence(1) == 8.0);
        expect(that % fields.value(1)[1] == 10.0);
        expect(that % fields.gradient(1)[0, 0] == 0.0);
        expect(that % fields.value(0)[0] == 0.0) << "other points stay as they are";
      };
};
}  // namespace

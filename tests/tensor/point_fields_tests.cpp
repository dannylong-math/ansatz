#include <boost/ut.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include <concepts>
#include <cstddef>
#include <tuple>
#include <type_traits>

namespace {
using namespace boost::ut;
namespace eval = ansatz::tensor::eval;
using ansatz::core::Simd;
using ansatz::linalg::SmallMatrix;
using ansatz::linalg::SmallVector;
using ansatz::tensor::PointFields;

// Neither order nor repetition gives another type, so that each set is compiled once.
static_assert(std::same_as<decltype(eval::value + eval::gradient),
                           decltype(eval::gradient + eval::value + eval::gradient)>);
static_assert(std::is_empty_v<decltype(eval::value + eval::gradient)>);
static_assert((eval::value + eval::gradient).contains(eval::gradient));
static_assert(not(eval::value + eval::gradient).contains(eval::divergence));
static_assert(not eval::value.contains(eval::value + eval::gradient));

constexpr int points = 4;
template <class Real, eval::TargetSet auto Read, eval::TargetSet auto Write = Read>
using Fields = PointFields<Real, 2, 2, points, Read, Write>;

template <class F> concept HasValue = requires(const F& f) { f.value(0); };
template <class F> concept HasGradient = requires(const F& f) { f.gradient(0); };
template <class F> concept HasDivergence = requires(const F& f) { f.divergence(0); };
template <class F>
concept TakesSource = requires(F& f, SmallVector<double, 2> s) { f.set_source(0, s); };
template <class F>
concept TakesFlux = requires(F& f, SmallMatrix<double, 2, 2> s) { f.set_flux(0, s); };
template <class F> concept TakesPressure = requires(F& f) { f.set_pressure(0, 1.0); };

using OnlyValue = Fields<double, eval::value>;
static_assert(HasValue<OnlyValue> and TakesSource<OnlyValue>);
static_assert(not HasGradient<OnlyValue> and not TakesFlux<OnlyValue>);
static_assert(not HasDivergence<OnlyValue> and not TakesPressure<OnlyValue>);
using OnlyDivergence = Fields<double, eval::divergence>;
static_assert(HasDivergence<OnlyDivergence> and TakesPressure<OnlyDivergence>);
static_assert(not HasValue<OnlyDivergence> and not HasGradient<OnlyDivergence>);

// What is only there for the integration cannot be read by mistake, and the reverse.
using ValueToFlux = Fields<double, eval::value, eval::gradient>;
static_assert(HasValue<ValueToFlux> and TakesFlux<ValueToFlux>);
static_assert(not HasGradient<ValueToFlux> and not TakesSource<ValueToFlux>);
static_assert(ValueToFlux::read_targets.contains(eval::value));
static_assert(not ValueToFlux::read_targets.contains(eval::gradient));
static_assert(ValueToFlux::write_targets.contains(eval::gradient));

// Nothing else is stored.
static_assert(sizeof(OnlyValue) == points * 2 * sizeof(double));
static_assert(sizeof(OnlyDivergence) == points * sizeof(double));
static_assert(sizeof(ValueToFlux) == points * 6 * sizeof(double));
static_assert(sizeof(Fields<Simd<double, 8>, eval::gradient>) == points * 4 * 64);

// Scratch memory of a kernel can hold them.
static_assert(std::is_trivially_copyable_v<ValueToFlux>);

// A divergence needs one component for each direction.
template <int Components, int Dimension>
concept CanDiverge =
    requires { typename PointFields<double, Dimension, Components, 1, eval::divergence>; };
static_assert(CanDiverge<3, 3> and not CanDiverge<1, 3> and not CanDiverge<3, 2>);

const suite<"point fields"> point_fields_suite = [] {
  tag("fn:ansatz::tensor::PointFields") / "gives what an evaluator stored"_test = []<class Real>() {
    PointFields<Real, 2, 3, points, eval::value + eval::gradient> fields;
    for (std::size_t c = 0; c < 3; ++c) {
      for (std::size_t q = 0; q < points; ++q) {
        fields.values(c)[q] = Real(static_cast<float>(100 * c + q));
        for (std::size_t d = 0; d < 2; ++d) {
          fields.derivatives(c, d)[q] = Real(static_cast<float>(1000 * (d + 1) + 100 * c + q));
        }
      }
    }
    const SmallVector<Real, 3> value = fields.value(2);
    const SmallMatrix<Real, 3, 2> gradient = fields.gradient(3);
    expect(ansatz::core::all_of(value[0] == Real(2)));
    expect(ansatz::core::all_of(value[2] == Real(202)));
    expect(ansatz::core::all_of(gradient[0, 0] == Real(1003)));
    expect(ansatz::core::all_of(gradient[1, 0] == Real(1103)));
    expect(ansatz::core::all_of(gradient[2, 1] == Real(2203)));
  } | std::tuple<double, float, Simd<double, 4>>{};

  tag("fn:ansatz::tensor::PointFields") / "stores what to integrate"_test = [] {
    Fields<double, eval::value + eval::gradient + eval::divergence> fields;
    fields.set_source(1, {5, 6});
    fields.set_flux(2, SmallMatrix<double, 2, 2>({{1, 2}, {3, 4}}));
    fields.set_pressure(3, 7);
    expect(that % fields.values(0)[1] == 5.0);
    expect(that % fields.values(1)[1] == 6.0);
    expect(that % fields.derivatives(0, 1)[2] == 2.0);
    expect(that % fields.derivatives(1, 0)[2] == 3.0);
    expect(that % fields.divergences()[3] == 7.0);
    expect(that % fields.divergence(3) == 7.0);
    expect(that % fields.values(0)[2] == 0.0) << "other points stay as they are";
  };

  tag("fn:ansatz::tensor::PointFields") / "stores a flux written as a formula"_test = [] {
    using Real = Simd<double, 2>;
    PointFields<Real, 2, 1, points, eval::value + eval::gradient> fields;
    fields.set_source(1, SmallVector<Real, 1>(3));
    fields.set_flux(1, SmallMatrix<Real, 1, 2>({{10, 20}}));
    const SmallVector<Real, 2> velocity{4, 5};
    const Real diffusivity = 0.5;
    const auto u = fields.value(1);
    const auto slope = fields.gradient(1);
    fields.set_flux(1, outer(u, velocity) - diffusivity * slope);
    expect(that % fields.derivatives(0, 0)[1][1] == 7.0);
    expect(that % fields.derivatives(0, 1)[1][1] == 5.0);
  };
};
}  // namespace

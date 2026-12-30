// The code about the Jacobian shown in website/src/content/docs/guides/tensor.mdx, between the
// markers //! [tag].

#include <boost/ut.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/sbp/quadrature.hpp>
//! [jacobian]
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>

namespace core = ansatz::core;
namespace eval = ansatz::tensor::eval;

// What the residual integrates at a point, the same function as above.
template <class Fields> struct DiffusionAndDecay {
  double diffusivity;

  Fields::Output operator()(const typename Fields::Input& at_point) const {
    const auto value = at_point.value();
    typename Fields::Output result;
    result.set_source(value.dot(value) * value);
    result.set_flux(diffusivity * at_point.gradient());
    return result;
  }
};

// The Jacobian of the residual at u, times v.
template <class Evaluator> struct JacobianAction {
  static constexpr auto targets = eval::value + eval::gradient;
  using Fields = Evaluator::template Fields<targets>;
  struct Scratch {
    Fields at_u;
    Fields fields;
  };
  Evaluator evaluator;
  double diffusivity;

  core::EvaluationError operator()(const auto& /*batch*/, const auto& in, Scratch& scratch,
                                   auto& out) const {
    const auto& [u, v] = in;
    auto& [at_u, fields] = scratch;
    evaluator.evaluate(u, at_u);
    evaluator.evaluate(v, fields);
    const DiffusionAndDecay<Fields> function{diffusivity};
    evaluator.for_each_point([&](std::size_t q) {
      fields.store(q, core::jvp(function, at_u.read(q), fields.read(q)).derivative);
    });
    evaluator.integrate(targets, fields, out);
    return core::EvaluationError::none;
  }
};
//! [jacobian]

#include <array>
#include <cstddef>
#include <tuple>

namespace {
using namespace boost::ut;

const suite<"tensor guide, derivatives"> tensor_derivatives_guide_suite = [] {
  // For u = 2 and v = x on the line from 0 to 1, integrated with each function of the basis.
  tag("fn:ansatz::core::jvp") / "gives the Jacobian of a kernel times a vector"_test = [] {
    using Real = core::Simd<double, 2>;
    using Basis = ansatz::tensor::LagrangeBasis<ansatz::sbp::Lobatto, 2, ansatz::sbp::Gauss, 2>;
    using Evaluator = ansatz::tensor::CellEvaluator<Basis, 1, 1, Real>;
    using Kernel = JacobianAction<Evaluator>;
    const Kernel kernel{.evaluator = Evaluator(std::array{1.0}), .diffusivity = 0.5};
    Kernel::Scratch scratch;
    const Evaluator::CellValues u{2, 2};
    const Evaluator::CellValues v{0, 1};
    Evaluator::CellValues out{};
    const auto error = kernel(0, std::tie(u, v), scratch, out);
    expect(error == core::EvaluationError::none);
    // The source is 3 u^2 v = 12 x, and the flux 0.5.
    expect(approx(out[0][0], 12.0 / 6 - 0.5, 1e-13));
    expect(approx(out[1][1], 12.0 / 3 + 0.5, 1e-13));
  };
};
}  // namespace

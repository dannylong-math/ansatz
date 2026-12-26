#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/composed_operators.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/vector.hpp>

#include "krylov_problems.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using Vector = linalg::Vector<double>;

// The two do not commute, so a product in the wrong order gives something else.
Matrix first() { return {{{1, 2}, {0, 3}}}; }
Matrix second() { return {{{0, 1}, {1, 1}}}; }

// Multiplies entry i by i + 1, whatever the size, and keeps the numbers in a vector of its own.
class Numbering {
 public:
  explicit Numbering(const linalg::Layout<>& layout) : layout_(layout) {}
  void create_storage(core::MemoryRegistry<>& /*registry*/) {
    factors_.push_back(layout_.create_vector<double>(core::Lifetime::scratch));
  }
  void after_resize() {
    for (std::size_t i = 0; i < factors_[0].values().size(); ++i) {
      factors_[0].values()[i] = static_cast<double>(i + 1);
    }
  }
  Evaluation apply(const Vector& x, Vector& y) {
    y.set_product(factors_[0], x);
    return core::ok();
  }

 private:
  linalg::Layout<> layout_;
  std::vector<Vector> factors_;
};

// Fails, but still counts how often it is applied.
struct Failing {
  std::string message;
  int applications = 0;
  Evaluation apply(const Vector& /*x*/, Vector& y) {
    ++applications;
    y.zero();
    return core::recoverable(core::EvaluationError::invalid_state, message);
  }
};

template <class A>
concept HasAfterResize = requires(A& a) { a.after_resize(); };

const suite<"composed operators"> composed_operators_suite = [] {
  tag("fn:ansatz::linalg::ScaledOperator::apply") / "multiplies the result by a number"_test = [] {
    System system(2);
    system.set(system.b, {1, 10});
    Matrix a = first();
    linalg::ScaledOperator scaled(-2, a);
    expect(bool(scaled.apply(system.b, system.x)));
    expect(that % system.solution() == std::vector{-42.0, -60.0});
    scaled.set_factor(0.5);
    expect(bool(scaled.apply(system.b, system.x)));
    expect(that % system.solution() == std::vector{10.5, 15.0});
    expect(that % a.applications == 2) << "it refers to the matrix instead of a copy";
  };

  tag("fn:ansatz::linalg::SumOperator::apply") / "adds the results of both"_test = [] {
    System system(2);
    system.set(system.b, {1, 10});
    Matrix a = first();
    Matrix b = second();
    linalg::SumOperator sum(a, b, system.layout);
    system.connect(sum);
    expect(bool(sum.apply(system.b, system.x)));
    expect(that % system.solution() == std::vector{31.0, 41.0});
    expect(that % a.applications == 1);
    expect(that % b.applications == 1);
  };

  tag("fn:ansatz::linalg::ComposedOperator::apply") / "applies the last one first"_test = [] {
    System system(2);
    system.set(system.b, {1, 10});
    Matrix a = first();
    Matrix b = second();
    linalg::ComposedOperator product(a, b, system.layout);
    system.connect(product);
    expect(bool(product.apply(system.b, system.x)));
    expect(that % system.solution() == std::vector{32.0, 33.0});
  };

  tag("fn:ansatz::linalg::ComposedOperator::apply") / "the vector between them can be another"_test = [] {
    System system(2);
    system.set(system.b, {1, 1});
    const linalg::Layout longer(system.registry.create_layout({.owned = 3}));
    Matrix to_longer{{{1, 0}, {0, 1}, {0.1, 0}}};
    Matrix back{{{1, 0, 0}, {0, 0, 1}}};
    linalg::ComposedOperator<Matrix&, Matrix&, linalg::Vector<float>> product(back, to_longer, longer);
    system.connect(product);
    expect(bool(product.apply(system.b, system.x)));
    expect(that % system.solution() == std::vector{1.0, double{0.1F}}) << "it was rounded to float";
  };

  tag("fn:ansatz::linalg::SumOperator") / tag("fn:ansatz::linalg::ComposedOperator") /
      tag("fn:ansatz::linalg::ScaledOperator") / "temporary parts are owned and connected"_test = [] {
    System system(2);
    system.set(system.b, {1, 10});
    // 2 A B + 3 (A + B)
    linalg::SumOperator nested(
        linalg::ScaledOperator(2, linalg::ComposedOperator(first(), second(), system.layout)),
        linalg::ScaledOperator(3, linalg::SumOperator(first(), second(), system.layout)), system.layout);
    system.registry.connect(nested, "nested");
    expect(bool(nested.apply(system.b, system.x)));
    expect(that % system.solution() == std::vector{64.0 + 93.0, 66.0 + 123.0});
    const core::MemoryReport report = system.registry.report();
    expect(that % report.clients.back().client == std::string("nested"));
    expect(that % report.clients.back().arrays == 3U) << "one for each of the sums and products";
  };

  tag("fn:ansatz::linalg::SumOperator::create_storage") / "parts with a name are connected once"_test = [] {
    System system(2);
    system.set(system.b, {1, 10});
    linalg::ComposedOperator product(first(), second(), system.layout);
    linalg::SumOperator sum(product, linalg::ScaledOperator(2, product), system.layout);
    system.connect(product);
    system.registry.connect(sum, "sum");
    expect(that % system.registry.report().clients.back().arrays == 1U);
    expect(bool(sum.apply(system.b, system.x)));
    expect(that % system.solution() == std::vector{96.0, 99.0});
  };

  tag("fn:ansatz::linalg::SumOperator::apply") / tag("fn:ansatz::linalg::ComposedOperator::apply") /
      "the first failure is returned after all parts were applied"_test = [] {
    System system(2);
    Failing a{"first"};
    Failing b{"second"};
    linalg::SumOperator sum(a, b, system.layout);
    linalg::ComposedOperator product(a, b, system.layout);
    linalg::ScaledOperator scaled(2, a);
    system.connect(sum);
    system.connect(product);
    const auto of_sum = sum.apply(system.b, system.x);
    expect(not of_sum) << fatal;
    expect(that % of_sum.error().message == std::string("first"));
    expect(that % b.applications == 1);
    const auto of_product = product.apply(system.b, system.x);
    expect(not of_product) << fatal;
    expect(that % of_product.error().message == std::string("second")) << "it is applied first";
    expect(that % a.applications == 2);
    expect(not scaled.apply(system.b, system.x));
  };

  tag("fn:ansatz::linalg::SumOperator::apply") / tag("fn:ansatz::linalg::ComposedOperator::apply") /
      "has to be connected first"_test = [] {
    System system(2);
    linalg::SumOperator sum(first(), second(), system.layout);
    linalg::ComposedOperator product(first(), second(), system.layout);
    expect(throws<core::FatalError>([&] { sum.apply(system.b, system.x).ignore(); }));
    expect(throws<core::FatalError>([&] { product.apply(system.b, system.x).ignore(); }));
  };

  tag("fn:ansatz::linalg::SumOperator::after_resize") / tag("fn:ansatz::linalg::ComposedOperator::after_resize") /
      tag("fn:ansatz::linalg::ScaledOperator::after_resize") / "work after a change of the size"_test = [] {
    System system(2);
    // 2 N N + N, where N multiplies entry i by i + 1
    linalg::SumOperator nested(
        linalg::ScaledOperator(2, linalg::ComposedOperator(Numbering(system.layout),
                                                           Numbering(system.layout), system.layout)),
        Numbering(system.layout), system.layout);
    system.connect(nested);
    for (const core::LocalIndex size : {100, 3}) {
      system.registry.resize(system.layout, {.owned = size},
                             []<class T>(std::span<const T>, std::span<T> to) { std::ranges::fill(to, T(1)); });
      expect(bool(nested.apply(system.b, system.x)));
      expect(that % system.x.values().size() == static_cast<std::size_t>(size)) << fatal;
      for (std::size_t i = 0; i < system.x.values().size(); ++i) {
        const auto n = static_cast<double>(i + 1);
        expect(that % system.x.values()[i] == 2 * n * n + n) << "i=" << i;
      }
    }
  };

  tag("fn:ansatz::linalg::ScaledOperator::after_resize") / "a part with a name is told by the registry"_test = [] {
    static_assert(HasAfterResize<linalg::ScaledOperator<Numbering>>);
    static_assert(not HasAfterResize<linalg::ScaledOperator<Numbering&>>);
    static_assert(not HasAfterResize<linalg::SumOperator<Matrix, Numbering&, Vector>>);
    static_assert(not HasAfterResize<linalg::ComposedOperator<Matrix, Matrix, Vector>>);
    expect(true) << "or this does not compile";
  };
};
}  // namespace

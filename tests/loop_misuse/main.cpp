// See CMakeLists.txt. If they did compile, the mistakes could silently give a derivative of zero:
// what a loop writes to a captured array counts as constant.
#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/for_each.hpp>
#include <ansatz/core/run_pass.hpp>
#ifdef ON_ALPAKA
#include <ansatz/core/alpaka.hpp>
#endif

#include <span>
#include <tuple>
#include <vector>

namespace core = ansatz::core;
using core::EvaluationError;
using core::LocalIndex;

struct Field {
  std::span<double> numbers;
  std::span<double> values() const { return numbers; }
};
struct OnePerCell {
  static constexpr int size = 1;
  LocalIndex operator()(LocalIndex cell, int /*i*/) const { return cell; }
};

int main(int count, char** /*arguments*/) {
#ifdef ON_ALPAKA
  const core::Context context{core::backend::Alpaka()};
#else
  const core::Context context;
#endif
  const core::IndexRange range{.begin = 0, .end = count};
  std::vector<double> numbers(static_cast<std::size_t>(count));
  double* const y = numbers.data();

  // Each fills the array with x^2 and returns the last number.
  [[maybe_unused]] const auto loop = [&](double x) {
    core::for_each(context, range, [=](LocalIndex i) {
      y[i] = x * x;
      return EvaluationError::none;
    }).ignore();
    return y[count - 1];
  };
  [[maybe_unused]] const auto primitive = [&](double x) {
    context.backend().for_each(range, [=](LocalIndex i) { y[i] = x * x; });
    context.backend().wait();
    return y[count - 1];
  };
  // Starts from a captured number, with a body that knows nothing of x and has a tuple, which is not
  // trivial to copy.
  double start = 0;
  const auto body = [from = &start, to = std::tuple(y)](LocalIndex i) {
    std::get<0>(to)[i] = *from * *from;
  };
  [[maybe_unused]] const auto body_from_outside = [&](double x) {
    start = x;
    context.backend().for_each(range, body);
    context.backend().wait();
    return y[count - 1];
  };
  [[maybe_unused]] const auto copy = [&](double x) {
    start = x * x;
    context.backend().copy(&start, 1, y);
    context.backend().wait();
    return y[0];
  };
  [[maybe_unused]] const auto pass = [&](double x) {
    Field field{numbers};
    const auto kernel = [x](const auto& /*batch*/, const auto& /*in*/, auto& out) {
      out[0] = x * x;
      return EvaluationError::none;
    };
    core::run_pass(context, core::CellBatches<4>(range), kernel, std::tuple{},
                   core::scatter_into<core::Combine::max>(field, OnePerCell{}))
        .ignore();
    return y[count - 1];
  };

#if defined(JVP_OF_LOOP)
  return core::jvp(loop, 2.0, 1.0).derivative > 1;
#elif defined(GRADIENT_OF_LOOP)
  return core::gradient(loop, 2.0) > 1;
#elif defined(JVP_OF_PRIMITIVE)
  return core::jvp(primitive, 2.0, 1.0).derivative > 1;
#elif defined(JVP_OF_BODY_FROM_OUTSIDE)
  return core::jvp(body_from_outside, 2.0, 1.0).derivative > 1;
#elif defined(GRADIENT_OF_COPY)
  return core::gradient(copy, 2.0) > 1;
#elif defined(GRADIENT_OF_PASS)
  return core::gradient(pass, 2.0) > 1;
#else
  context.backend().for_each(range, [=](LocalIndex i) {
    y[i] = core::gradient([=](double x) { return i * x * x; }, 2.0);
  });
  return loop(2.0) + primitive(2.0) + body_from_outside(2.0) + copy(2.0) + pass(2.0) > 1;
#endif
}

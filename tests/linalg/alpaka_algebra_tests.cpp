// Vector algebra on alpaka, compared bit by bit with that on the serial backend.
#include <boost/ut.hpp>
#include <ansatz/core/alpaka.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/basis.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../backend_checks.hpp"
#include "../held_alpaka.hpp"

#include <bit>
#include <cstdint>
#include <span>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::backend::Alpaka;
using core::backend::Serial;

using Early = Alpaka<alpaka::queueKind::NonBlocking>;

// Every function of vectors and bases, with numbers that are rounded. Returns all results as bits.
template <class B>
std::vector<std::uint64_t> run_algebra() {
  const core::Context context{B()};
  core::MemoryRegistry registry(context);
  const linalg::Layout layout(registry.create_layout({.owned = 2500}));
  auto x = layout.template create_vector<double>(core::Lifetime::scratch);
  auto y = layout.template create_vector<double>(core::Lifetime::scratch);
  auto z = layout.template create_vector<double>(core::Lifetime::scratch);
  auto single = layout.template create_vector<float>(core::Lifetime::scratch);
  linalg::Basis basis = layout.template create_basis<float>(5);
  registry.allocate();
  std::vector<std::uint64_t> bits;
  const auto store = [&bits](double number) { bits.push_back(std::bit_cast<std::uint64_t>(number)); };
  const auto store_values = [&store](const auto& v) {
    for (const auto value : v.values()) { store(value); }
  };

  x.set_random(1);
  z.set_random(2);
  y = 0.3 * x + 0.7 * z;
  y += 0.1 * y - z;
  store_values(y);
  z.set_error_weights(x, 1e-3, 1e-2);
  y.set_product(y, z);
  store_values(y);
  y.set_quotient(x, z);
  y *= 0.3;
  single = y;
  store_values(single);
  y = single;
  for (int j = 0; j < basis.size(); ++j) { basis.set(j, 0.1 * (j + 1), x); }
  store_values(basis[4]);
  std::vector<double> products(5);
  basis.multi_dot(y, products);
  for (const double product : products) { store(product); }
  y.add_scaled_basis(products, basis);
  store_values(y);
  const std::vector<double> ones(9, 0.1);
  const std::vector<const linalg::Vector<double, B>*> nine(9, &x);  // more terms than a fast loop has
  z.set_linear_combination(std::span<const double>(ones),
                           std::span<const linalg::Vector<double, B>* const>(nine));
  store_values(z);
  for (const double number : {x.dot(y), y.norm(), y.wrms_norm(z), y.max_norm(),
                              y.weighted_max_norm(x), double{single.norm()}}) {
    store(number);
  }
  y.zero();
  store_values(y);
  return bits;
}

const suite<"algebra on alpaka"> alpaka_algebra_suite = [] {
  tag("fn:ansatz::linalg::Vector") / tag("fn:ansatz::linalg::Basis") /
      "vector algebra gives the same bits as on the serial backend"_test = []<class B>() {
    const auto want = run_algebra<Serial>();
    expect(run_algebra<B>() == want);
    // Another order changes the sums, so the comparison above could fail.
    expect(run_algebra<Backward>() != want);
  } | std::tuple<Alpaka<>, Early, HeldAlpaka>{};
};
}  // namespace

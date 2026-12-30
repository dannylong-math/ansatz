#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/block_basis.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../allocation_counter.hpp"
#include "../child_process.hpp"
#include "../recording_backend.hpp"
#include "../recording_communication.hpp"
#include "../vector_archetypes.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::Lifetime;

static_assert(not linalg::KrylovVector<linalg::BlockVector<archetype::DistributedVector>>,
              "a basis of blocks takes the place of several of ansatz::linalg::Basis");

// The first block has 3 values and the second one 2000, each with a ghost. Value i of all these is
// x_i = i, and that of basis vector j is i + j.
template <class T, class S>
struct Numbers {
  using Communication = RecordingCommunication<>;
  using Layout = linalg::Layout<RecordingBackend, Communication>;
  using Block = linalg::Vector<S, RecordingBackend, Communication>;

  explicit Numbers(int count) : basis(layout.template create_basis<T>(count)) {
    registry.allocate();
    for (int j = 0; j < count; ++j) {
      set(j);
      basis.set(j, 1, x);
    }
    set(0);
  }

  // Sets value i of x to i + shift.
  void set(double shift) {
    for (Block& block : x.blocks()) {
      for (S& value : block.owned_values()) { value = static_cast<S>(shift++); }
    }
  }

  core::Context<RecordingBackend, Communication> context{RecordingBackend(), Communication()};
  core::MemoryRegistry<RecordingBackend, Communication> registry{context};
  linalg::BlockLayout<Layout> layout{
      std::vector{Layout(registry.create_layout({.owned = 3, .ghost = 1}, {.headroom = 0})),
                  Layout(registry.create_layout({.owned = 2000, .ghost = 1}, {.headroom = 0}))}};
  linalg::BlockVector<Block> x = layout.template create_vector<S>(Lifetime::scratch);
  linalg::BlockBasis<T, RecordingBackend, Communication> basis;
};

// Basis, then vectors.
using Precisions = std::tuple<std::tuple<double, double>, std::tuple<float, double>,
                              std::tuple<double, float>, std::tuple<float, float>>;

const suite<"block basis"> block_basis_suite = [] {
  tag("fn:ansatz::linalg::BlockLayout::create_basis") / "counts as one array for each block"_test = [] {
    const Numbers<float, double> n(5);
    const core::MemoryReport report = n.registry.report();
    expect(that % report.clients.front().arrays == 4U) << "two for x, two for the basis";
    expect(that % report.clients.front().scratch == 8U * (4 + 2001) + 5U * 4 * (4 + 2001));
    expect(that % n.basis.size() == 5);
  };

  tag("fn:ansatz::linalg::BlockBasis::set") / "stores a multiple of all blocks"_test = []<class Types>() {
    using T = std::tuple_element_t<0, Types>;
    Numbers<T, std::tuple_element_t<1, Types>> n(3);
    n.x[0].values().back() = 100;
    n.basis.set(1, 0.5, n.x);
    expect(that % n.basis[1][0].values()[2] == T(1));
    expect(that % n.basis[1][1].values()[0] == T(1.5));
    expect(that % n.basis[1][1].values()[1999] == T(1001));
    expect(that % n.basis[1][0].values()[3] == T(0)) << "owned values only";
    n.basis.set(2, -1, n.basis[1]);
    expect(that % n.basis[2][1].values()[0] == T(-1.5));
    expect(that % n.basis[0][1].values()[0] == T(3)) << "the others stay";
  } | Precisions{};

  tag("fn:ansatz::linalg::BlockBasis::set") / "rounds once, at the end"_test = [] {
    Numbers<float, double> n(1);
    n.x[1].values()[0] = 1e60;  // neither number fits a float
    n.basis.set(0, 1e-60, n.x);
    expect(that % n.basis[0][1].values()[0] == 1.0F);
  };

  tag("fn:ansatz::linalg::BlockBasis::multi_dot") / "gives the products over all blocks with one message"_test =
      []<class Types>() {
    for (const int count : {1, 2, 5, 33, 40}) {
      const Numbers<std::tuple_element_t<0, Types>, std::tuple_element_t<1, Types>> n(count);
      std::vector<double> products(static_cast<std::size_t>(count), -1.0);
      auto& reductions = n.context.communication().log->reductions;
      reductions.clear();
      n.basis.multi_dot(n.x, products);
      expect(that % reductions == std::vector{products.size()});
      // The sums of i^2 and of i for i < 2003.
      constexpr double sum = 2003.0 * 2002 / 2;
      constexpr double sum_of_squares = sum * 4005 / 3;
      for (std::size_t j = 0; j < products.size(); ++j) {
        expect(that % products[j] == sum_of_squares + static_cast<double>(j) * sum) << "j=" << j;
      }
    }
  } | Precisions{};

  tag("fn:ansatz::linalg::BlockBasis::local_multi_dot") / "takes the first vectors, and sends nothing"_test = [] {
    const Numbers<double, double> n(3);
    auto& log = *n.context.communication().log;
    log.reductions.clear();
    std::array products{-1.0, -1.0, -1.0};
    n.basis.local_multi_dot(n.x, std::span(products).first(2));
    expect(that % products[1] == n.x.dot(n.basis[1]));
    expect(that % products[2] == -1.0);
    expect(that % log.reductions.size() == 1U) << "that of dot";
  };

  tag("fn:ansatz::linalg::BlockVector::add_scaled_basis") / "adds a multiple of each of the first vectors"_test =
      []<class Types>() {
    using S = std::tuple_element_t<1, Types>;
    Numbers<std::tuple_element_t<0, Types>, S> n(6);
    n.x[1].values().back() = 7;
    // x_i = i + 2 i - (i + 1) + (i + 2) + 0 + (i + 4) = 4 i + 5
    n.x.add_scaled_basis(std::array{2.0, -1.0, 1.0, 0.0, 1.0}, n.basis);
    expect(that % n.x[0].values()[2] == S(13));
    expect(that % n.x[1].values()[0] == S(17));
    expect(that % n.x[1].values()[1999] == S(4 * 2002 + 5));
    expect(that % n.x[1].values().back() == S(7)) << "ghost values are not changed";
    n.x.add_scaled_basis({}, n.basis);
    expect(that % n.x[1].values()[0] == S(17));
  } | Precisions{};

  tag("fn:ansatz::linalg::BlockBasis") / "combines many vectors in one loop for each block"_test = [] {
    Numbers<double, double> n(32);
    auto& log = *n.context.backend().log;
    std::array<double, 32> products{};
    log.reductions = 0;
    log.loops = 0;
    expect(that % count_allocations([&] {
             n.basis.local_multi_dot(n.x, products);
             n.x.add_scaled_basis(products, n.basis);
           }) == 0);
    expect(that % log.reductions == 2);
    expect(that % log.loops == 2);
  };

  tag("fn:ansatz::linalg::BlockBasis") / "survives a move and a change of the size"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout one(registry.create_layout({.owned = 2}));
    const linalg::BlockLayout layout(one, 2);
    linalg::BlockBasis first = layout.create_basis<float>(2);
    linalg::BlockBasis basis = std::move(first);
    auto x = layout.create_vector<double>(Lifetime::persistent);
    registry.allocate();
    registry.resize(one, {.owned = 100}, []<class T>(std::span<const T>, std::span<T> to) {
      for (T& value : to) { value = 1; }
    });
    basis.set(0, 2, x);
    basis.set(1, 3, x);
    std::array products{0.0, 0.0};
    basis.multi_dot(x, products);
    expect(that % products == std::array{400.0, 600.0});
  };

  tag("fn:ansatz::linalg::BlockBasis") / "checks the layouts and the numbers of vectors"_test = [] {
    expect_asserts("different layout", [] {
      Numbers<double, double> n(2);
      const linalg::BlockLayout other(n.layout.blocks()[0], 2);
      const auto x = other.create_vector<double>(Lifetime::scratch);
      n.basis.set(0, 1, x);
    });
    expect_asserts("different layout", [] {
      Numbers<double, double> n(2);
      const linalg::BlockLayout other(n.layout.blocks()[0], 2);
      other.create_vector<double>(Lifetime::scratch).add_scaled_basis(std::array{1.0}, n.basis);
    });
    expect_asserts("no such vector", [] { std::ignore = Numbers<double, double>(2).basis[2]; });
    expect_asserts("more products", [] {
      std::array<double, 3> products{};
      const Numbers<double, double> n(2);
      n.basis.local_multi_dot(n.x, products);
    });
    expect_asserts("more coefficients", [] {
      Numbers<double, double> n(2);
      n.x.add_scaled_basis(std::array{1.0, 1.0, 1.0}, n.basis);
    });
  };
};
}  // namespace

#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/basis.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../allocation_counter.hpp"
#include "../child_process.hpp"
#include "../recording_backend.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <numeric>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::Lifetime;
using core::LocalIndex;

static_assert(not std::is_copy_constructible_v<linalg::Basis<double>>);
static_assert(not std::is_copy_assignable_v<linalg::Basis<double>>);
static_assert(std::is_nothrow_move_constructible_v<linalg::Basis<double>>);
static_assert(std::is_nothrow_move_assignable_v<linalg::Basis<double>>);

template <class T>
std::vector<T> copy_of(std::span<const T> values) {
  return {values.begin(), values.end()};
}

template <class T>
T take(T& object) {
  return std::move(object);
}

// A basis whose vector j has the values j, j + 1, ..., and a vector x with the values 0, 1, ...
// The ghost values of x are far larger, so that they would show up in every result. Those of the
// basis are copies of the last owned value.
template <class T, class S>
struct Numbers {
  Numbers(LocalIndex owned, int count)
      : layout(registry.create_layout({.owned = owned, .ghost = owned > 0 ? 3 : 0}), neighbors(owned)),
        basis(layout.template create_basis<T>(count)),
        x(layout.template create_vector<S>(Lifetime::scratch)) {
    registry.allocate();
    std::ranges::fill(x.values(), S(1e9));
    for (int j = 0; j < count; ++j) {
      std::iota(x.owned_values().begin(), x.owned_values().end(), static_cast<S>(j));
      basis.set(j, 1, x);
      basis[j].refresh_ghosts();
    }
    std::iota(x.owned_values().begin(), x.owned_values().end(), S(0));
  }

  static std::vector<linalg::GhostNeighbor> neighbors(LocalIndex owned) {
    if (owned == 0) { return {}; }
    return {{.rank = 0,
             .send = {owned - 1, owned - 1, owned - 1},
             .receive = {.begin = owned, .end = owned + 3}}};
  }

  core::Context<RecordingBackend> context{RecordingBackend()};
  core::MemoryRegistry<RecordingBackend> registry{context};
  linalg::Layout<RecordingBackend> layout;
  linalg::Basis<T, RecordingBackend> basis;
  linalg::Vector<S, RecordingBackend> x;
};

// Around the sizes at which a fast loop could treat the last values differently.
constexpr std::array<LocalIndex, 11> sizes{0, 1, 7, 8, 9, 1023, 1024, 1025, 1031, 2048, 2500};
constexpr std::array counts{1, 2, 3, 4, 5, 8, 31, 32, 33, 37, 70};

// Basis, then vectors.
using Precisions = std::tuple<std::tuple<double, double>, std::tuple<float, double>,
                              std::tuple<double, float>, std::tuple<float, float>>;

// A solver with a basis of single precision and a work vector.
struct Solver {
  linalg::Layout<RecordingBackend> layout;
  std::optional<linalg::Basis<float, RecordingBackend>> basis{};
  std::optional<linalg::Vector<double, RecordingBackend>> work{};

  void create_storage(core::MemoryRegistry<RecordingBackend>& /*registry*/) {
    basis = layout.create_basis<float>(31);
    work = layout.create_vector<double>(Lifetime::scratch);
  }
};

const suite<"basis"> basis_suite = [] {
  tag("fn:ansatz::linalg::Layout::create_basis") / "counts as one scratch array of its client"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    Solver solver{.layout = linalg::Layout(registry.create_layout({.owned = 90, .ghost = 10}, {.headroom = 0}))};
    registry.connect(solver, "solver");
    const core::MemoryReport report = registry.allocate();
    expect(that % report.clients.size() == 1U) << fatal;
    expect(that % report.clients[0].arrays == 2U) << "the basis and the work vector";
    expect(that % report.clients[0].scratch == 31U * 400U + 800U);
    expect(that % report.clients[0].persistent == 0U);
    expect(that % context.backend().log->allocated == std::vector<std::size_t>{31 * 400, 800});
    expect(that % solver.basis->size() == 31);
    expect(solver.basis->layout() == solver.layout);
  };

  tag("fn:ansatz::linalg::Basis::set") / "stores a multiple of a vector of any precision"_test =
      []<class Types>() {
        using T = std::tuple_element_t<0, Types>;  // of the basis
        using S = std::tuple_element_t<1, Types>;
        const core::Context context{RecordingBackend()};
        core::MemoryRegistry registry(context);
        const linalg::Layout layout(registry.create_layout({.owned = 3, .ghost = 1}));
        linalg::Basis basis = layout.create_basis<T>(3);
        auto x = layout.create_vector<S>(Lifetime::scratch);
        registry.allocate();
        std::ranges::copy(std::vector<S>{2, 4, 6, 100}, x.values().begin());
        basis.set(1, 0.5, x);
        expect(that % context.backend().log->finished_loops == context.backend().log->loops);
        basis.set(2, -1, basis[1]);
        expect(that % copy_of(basis[0].values()) == std::vector<T>{0, 0, 0, 0});
        expect(that % copy_of(basis[1].values()) == std::vector<T>{1, 2, 3, 0}) << "owned values only";
        expect(that % copy_of(basis[2].values()) == std::vector<T>{-1, -2, -3, 0});
        x = 2 * x;
        expect(that % basis[1].values()[0] == T(1)) << "the basis has values of its own";
      } | Precisions{};

  tag("fn:ansatz::linalg::Basis::set") / "rounds once, at the end"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 1}));
    linalg::Basis basis = layout.create_basis<float>(1);
    auto x = layout.create_vector<double>(Lifetime::scratch);
    registry.allocate();
    x.values()[0] = 1e60;  // neither number fits a float
    basis.set(0, 1e-60, x);
    expect(that % basis[0].values()[0] == 1.0F);
  };

  tag("fn:ansatz::linalg::Basis::operator[]") / "a basis vector works like any other"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 2}));
    linalg::Basis basis = layout.create_basis<double>(2);
    auto x = layout.create_vector<double>(Lifetime::scratch);
    registry.allocate();
    std::ranges::copy(std::vector{3.0, 4.0}, x.values().begin());
    basis.set(0, 1, x);
    basis.set(1, 2, x);
    expect(that % basis[0].norm() == 5.0);
    expect(that % basis[0].dot(basis[1]) == 50.0);
    x = basis[1] - basis[0];
    expect(that % copy_of(std::as_const(x).values()) == std::vector{3.0, 4.0});
  };

  tag("fn:ansatz::linalg::Basis::multi_dot") / "gives the product with each vector"_test =
      []<class Types>() {
        for (const LocalIndex size : sizes) {
          for (const int count : counts) {
            Numbers<std::tuple_element_t<0, Types>, std::tuple_element_t<1, Types>> n(size, count);
            std::vector<double> products(static_cast<std::size_t>(count), -1.0);
            n.basis.multi_dot(n.x, products);
            // The sum of i (i + j) for all i below the size.
            const double sum = 0.5 * size * (size - 1.0);
            const double sum_of_squares = sum * (2.0 * size - 1) / 3;
            for (int j = 0; j < count; ++j) {
              expect(that % products[static_cast<std::size_t>(j)] == sum_of_squares + j * sum)
                  << "size=" << size << "count=" << count << "j=" << j;
            }
          }
        }
      } | Precisions{};

  tag("fn:ansatz::linalg::Basis::multi_dot") / "takes the first vectors if fewer are asked for"_test = [] {
    const Numbers<double, double> n(3, 40);
    std::array products{-1.0, -1.0, -1.0};
    n.basis.multi_dot(n.x, std::span(products).first(2));
    expect(that % products[0] == 5.0);
    expect(that % products[1] == 8.0);
    expect(that % products[2] == -1.0);
    n.basis.multi_dot(n.basis[39], std::span(products).first(1));
    expect(that % products[0] == 122.0) << "40 + 2 * 41, with a vector of the basis itself";
  };

  tag("fn:ansatz::linalg::Basis::multi_dot") / "keeps the precision of the vector"_test = [] {
    Numbers<float, double> n(9, 1);  // more than one SIMD register, and a rest
    std::ranges::fill(n.x.owned_values(), 1.0);
    n.basis.set(0, 1, n.x);
    std::ranges::fill(n.x.owned_values(), 1 + 0x1p-40);
    std::array product{0.0};
    n.basis.multi_dot(n.x, product);
    expect(that % product[0] == 9 + 9 * 0x1p-40);
  };

  tag("fn:ansatz::linalg::Basis::multi_dot") / "reads the vector once for up to 32 products"_test = [] {
    const Numbers<double, double> n(3000, 65);
    const auto& log = *n.context.backend().log;
    std::array<double, 65> products{};
    for (const std::size_t count : {1U, 32U, 33U, 65U}) {
      const int before = log.reductions;
      n.basis.multi_dot(n.x, std::span(products).first(count));
      expect(that % (log.reductions - before) == static_cast<int>((count + 31) / 32)) << "count=" << count;
      expect(that % log.last_reduction_size > 1) << "all products of a chunk come before the next one";
      expect(that % log.last_reduction_size < 3000);
    }
  };

  tag("fn:ansatz::linalg::Basis::multi_dot") / "a product does not depend on what else is asked for"_test = [] {
    Numbers<double, double> n(3000, 37);
    for (std::size_t i = 0; i < 3000; ++i) { n.x.values()[i] = std::sin(static_cast<double>(i)); }
    for (int j = 0; j < 37; ++j) { n.basis.set(j, 0.1, n.x); }  // all the same
    std::vector<double> first(1);
    n.basis.multi_dot(n.x, first);
    for (const std::size_t count : {3U, 4U, 7U, 32U, 37U}) {
      std::vector<double> products(count);
      n.basis.multi_dot(n.x, products);
      expect(that % products == std::vector(count, first[0])) << "count=" << count;
    }
  };

  tag("fn:ansatz::linalg::Basis::multi_dot") / "allocates nothing"_test = [] {
    const Numbers<double, double> n(100, 40);
    std::array<double, 40> products{};
    expect(that % count_allocations([&] { n.basis.multi_dot(n.x, products); }) == 0);
  };

  tag("fn:ansatz::linalg::Vector::add_scaled_basis") / "adds a multiple of each vector"_test =
      []<class Types>() {
        for (const LocalIndex size : sizes) {
          for (const int count : counts) {
            Numbers<std::tuple_element_t<0, Types>, std::tuple_element_t<1, Types>> n(size, count);
            std::vector<double> coefficients(static_cast<std::size_t>(count));
            std::iota(coefficients.begin(), coefficients.end(), 1.0);
            n.x.add_scaled_basis(coefficients, n.basis);
            // i plus the sum of (j + 1) (j + i) for all j below the count.
            const double sum = 0.5 * count * (count + 1.0);
            const double constant = count * (count + 1.0) * (count - 1.0) / 3;
            bool all_equal = true;
            for (LocalIndex i = 0; i < size; ++i) {
              all_equal = all_equal and
                          static_cast<double>(n.x.values()[static_cast<std::size_t>(i)]) == constant + i * (sum + 1);
            }
            expect(all_equal) << "size=" << size << "count=" << count;
            const auto ghosts = n.x.values().subspan(n.x.owned_values().size());
            expect(std::ranges::count(ghosts, 1e9F) == std::ssize(ghosts)) << "they are left alone";
          }
        }
      } | Precisions{};

  tag("fn:ansatz::linalg::Vector::add_scaled_basis") / "is one loop that allocates nothing"_test = [] {
    Numbers<double, double> n(3000, 40);
    const std::vector<double> coefficients(35, 1.0);  // for the first vectors of the basis
    const int loops_before = n.context.backend().log->loops;
    expect(that % count_allocations([&] { n.x.add_scaled_basis(coefficients, n.basis); }) == 0);
    expect(that % n.context.backend().log->loops == loops_before + 1);
    expect(that % n.context.backend().log->last_loop_size > 1) << "all vectors of a chunk come before the next one";
    expect(that % n.context.backend().log->last_loop_size < 3000);
    expect(that % n.context.backend().log->finished_loops == loops_before + 1);
    expect(that % n.x.values()[2] == 667.0) << "2 + the sum of (j + 2) for all j below 35";
    n.x.add_scaled_basis({}, n.basis);
    expect(that % n.x.values()[2] == 667.0) << "without coefficients nothing changes";
  };

  tag("fn:ansatz::linalg::Vector::add_scaled_basis") / "works in the higher precision"_test = [] {
    Numbers<float, double> n(1, 1);
    n.x.values()[0] = 1;
    n.basis.set(0, 1, n.x);
    n.x.add_scaled_basis(std::array{0x1p-40}, n.basis);
    expect(that % n.x.values()[0] == 1 + 0x1p-40);

    Numbers<double, float> m(1, 1);
    m.x.values()[0] = 1;
    m.basis.set(0, 1 + 0x1p-30, m.x);
    m.x.add_scaled_basis(std::array{-1.0}, m.basis);
    expect(that % m.x.values()[0] == -0x1p-30F) << "the difference is rounded, not the term";
  };

  tag("fn:ansatz::linalg::Basis") / "follows its layout and can be moved"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 2}));
    linalg::Basis first = layout.create_basis<double>(3);
    auto x = layout.create_vector<double>(Lifetime::persistent);
    registry.allocate();
    registry.resize(layout, {.owned = 50}, []<class T>(std::span<const T>, std::span<T> to) {
      std::ranges::fill(to, T(1));
    });
    linalg::Basis basis = std::move(first);
    basis.set(1, 7, x);
    basis.set(2, 9, x);
    expect(that % copy_of(basis[1].values()) == std::vector(50, 7.0));
    expect(that % copy_of(basis[2].values()) == std::vector(50, 9.0));
  };

  tag("fn:ansatz::linalg::Basis") / "misuse is caught"_test = [] {
    const auto run = [](auto use) {
      return [use] {
        const core::Context context;
        core::MemoryRegistry registry(context);
        const linalg::Layout layout(registry.create_layout({.owned = 2}));
        const linalg::Layout other(registry.create_layout({.owned = 2}));
        linalg::Basis basis = layout.create_basis<double>(3);
        auto x = other.create_vector<double>(Lifetime::scratch);
        registry.allocate();
        use(basis, x);
      };
    };
    expect_asserts("no such vector", run([](auto& basis, auto& /*x*/) { static_cast<void>(basis[3]); }));
    expect_asserts("no such vector", run([](auto& basis, auto& /*x*/) { static_cast<void>(basis[-1]); }));
    expect_asserts("a different layout", run([](auto& basis, auto& x) { basis.set(0, 1, x); }));
    expect_asserts("a different layout", run([](auto& basis, auto& x) {
                     std::array<double, 2> products{};
                     basis.multi_dot(x, products);
                   }));
    expect_asserts("more products than", run([](auto& basis, auto& /*x*/) {
                     std::array<double, 4> products{};
                     basis.multi_dot(basis[0], products);
                   }));
    expect_asserts("a different layout", run([](auto& basis, auto& x) {
                     x.add_scaled_basis(std::array{1.0}, basis);
                   }));
    expect_asserts("more coefficients than", run([](auto& basis, auto& /*x*/) {
                     auto y = basis.layout().template create_vector<double>(Lifetime::scratch);
                     y.add_scaled_basis(std::array{1.0, 1.0, 1.0, 1.0}, basis);
                   }));
    expect_asserts("moved from", run([](auto& basis, auto& /*x*/) {
                     const linalg::Basis moved = take(basis);
                     static_cast<void>(basis.layout().shape());
                   }));
  };
};
}  // namespace

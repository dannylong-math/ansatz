#include <boost/ut.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/core/vector.hpp>

#include "vector_archetypes.hpp"
#include "vector_checks.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <tuple>
#include <type_traits>
#include <vector>

// A small vector, which may need more than its bytes to be copied.
template <bool trivial>
struct SmallOrNot : ansatz::core::VectorOperators<SmallOrNot<trivial>>,
                    archetype::NamedFunctions<double> {
  using value_type = double;
  using ansatz::core::VectorOperators<SmallOrNot>::operator=;
  SmallOrNot() = default;
  double& operator[](std::size_t i);
  const double& operator[](std::size_t i) const;
  std::conditional_t<trivial, int, std::vector<int>> more;
};
template <>
struct std::tuple_size<SmallOrNot<true>> : std::integral_constant<std::size_t, 4> {};
template <>
struct std::tuple_size<SmallOrNot<false>> : std::integral_constant<std::size_t, 4> {};
static_assert(ansatz::core::SmallVector<SmallOrNot<true>>);
static_assert(not ansatz::core::SmallVector<SmallOrNot<false>>);

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using Batch = core::Simd<double, 2>;

static_assert(core::Vector<archetype::Vector<>>);
static_assert(core::Vector<archetype::Vector<Batch>>);
static_assert(core::DistributedVector<archetype::DistributedVector>);
static_assert(core::SmallVector<archetype::SmallVector<float>>);
static_assert(core::SmallVector<archetype::SmallVector<Batch>>);
static_assert(not core::SmallVector<archetype::DistributedVector>);
static_assert(not core::DistributedVector<archetype::SmallVector<>>);
static_assert(not core::SmallVector<archetype::Vector<>>);
static_assert(not core::DistributedVector<archetype::Vector<>>);
static_assert(not core::Vector<double>);
static_assert(not core::Vector<std::vector<double>>);

// Has the named functions, but no operators.
struct WithoutOperators : archetype::NamedFunctions<double> {
  using value_type = double;
};
static_assert(not core::Vector<WithoutOperators>);

// Forgot to name the assignment of the base class.
struct WithoutAssignment : core::VectorOperators<WithoutAssignment>,
                           archetype::NamedFunctions<double> {
  using value_type = double;
  WithoutAssignment() = default;
};
static_assert(not core::Vector<WithoutAssignment>);

// Lacks one part of core::Vector, or gives a reduction the wrong type. Nothing is defined, as
// concepts only look at declarations.
enum class Part {
  none, zero, copy, scale, add_scaled, sum_of_any_size, sum_of_fixed_size, assignment, plus, minus,
  add, subtract, multiply, dot, norm, wrms_norm, weighted_max_norm
};

template <Part missing>
struct Incomplete : core::VectorOperators<Incomplete<missing>> {
  using value_type = double;
  using Sum = core::LinearCombination<Incomplete, 1>;
  using core::VectorOperators<Incomplete>::operator=;
  static constexpr bool has(Part part) { return part != missing; }
  template <Part part>
  using Reduced = std::conditional_t<has(part), double, float>;

  void zero() requires(has(Part::zero));
  void copy(const Incomplete& x) requires(has(Part::copy));
  void scale(double a) requires(has(Part::scale));
  void add_scaled(double a, const Incomplete& x) requires(has(Part::add_scaled));
  template <std::size_t N>
    requires(has(N == std::dynamic_extent ? Part::sum_of_any_size : Part::sum_of_fixed_size))
  void set_linear_combination(std::span<const double, N> a, std::span<const Incomplete* const, N> x);
  Reduced<Part::dot> dot(const Incomplete& x) const;
  Reduced<Part::norm> norm() const;
  Reduced<Part::wrms_norm> wrms_norm(const Incomplete& weights) const;
  Reduced<Part::weighted_max_norm> weighted_max_norm(const Incomplete& weights) const;

  // These hide the operators of the base class, or are preferred to them.
  void operator+=(const Sum& x) requires(has(Part::add));
  void operator-=(const Sum& x) requires(has(Part::subtract));
  void operator*=(double a) requires(has(Part::multiply));
  friend void operator+(const Sum& a, const Sum& b) requires(not has(Part::plus)) = delete;
  friend void operator-(const Incomplete& x) requires(not has(Part::minus)) = delete;
  std::conditional_t<has(Part::assignment), int, const int> prevents_assignment = 0;
};

template <Part... missing>
constexpr int accepted = (0 + ... + (core::Vector<Incomplete<missing>> ? 1 : 0));
static_assert(accepted<Part::none> == 1);
static_assert(accepted<Part::zero, Part::copy, Part::scale, Part::add_scaled> == 0);
static_assert(accepted<Part::sum_of_any_size, Part::sum_of_fixed_size> == 0);
static_assert(accepted<Part::assignment, Part::plus, Part::minus> == 0);
static_assert(accepted<Part::add, Part::subtract, Part::multiply> == 0);
static_assert(accepted<Part::dot, Part::norm, Part::wrms_norm, Part::weighted_max_norm> == 0);

// A vector with a layout, which may have a copy constructor.
template <class V>
struct LayoutOf {
  template <std::same_as<double> T>
  V create_vector(core::Lifetime lifetime) const;
  const core::Context<>& context() const;
};
template <bool copyable, class Functions = archetype::DistributedFunctions>
struct WithLayout : core::VectorOperators<WithLayout<copyable, Functions>>, Functions {
  using value_type = double;
  using layout_type = LayoutOf<WithLayout>;
  using core::VectorOperators<WithLayout>::operator=;
  WithLayout(const WithLayout&) requires copyable = default;
  WithLayout(WithLayout&&) = default;
  WithLayout& operator=(const WithLayout&) = default;
  WithLayout& operator=(WithLayout&&) = default;
  ~WithLayout() = default;
  const layout_type& layout() const;
};
static_assert(core::DistributedVector<WithLayout<false>>);
static_assert(core::Vector<WithLayout<true>>);
static_assert(not core::DistributedVector<WithLayout<true>>);
static_assert(core::Vector<WithLayout<false, archetype::NamedFunctions<double>>>);
static_assert(not core::DistributedVector<WithLayout<false, archetype::NamedFunctions<double>>>);

template <class V>
void write(V& vector, const std::array<double, 4>& numbers) {
  for (std::size_t i = 0; i < 4; ++i) {
    vector.numbers[i] = static_cast<typename V::value_type>(numbers[i]);
  }
}

double number(double x) { return x; }
double number(Batch x) {
  expect(that % x[0] == x[1]);
  return x[0];
}

const auto read = [](const auto& vector) {
  std::vector<double> numbers;
  numbers.reserve(4);
  for (const auto& x : vector.numbers) { numbers.push_back(number(x)); }
  return numbers;
};

template <class V>
void check(V& y, V& x, V& z) {
  check_vector(
      y, x, z, [](V& vector, const auto& numbers) { write(vector, numbers); }, read,
      [](auto result) { return number(result); });
}

template <class T>
void check_minimal_vector() {
  archetype::Vector<T> y({});
  archetype::Vector<T> x({});
  archetype::Vector<T> z({});
  check(y, x, z);
}

template <class T>
void check_small_vector() {
  archetype::SmallVector<T> y;
  archetype::SmallVector<T> x;
  archetype::SmallVector<T> z;
  check(y, x, z);
}

const suite<"vector"> vector_suite = [] {
  tag("fn:ansatz::core::VectorOperators") /
      "every operator has the meaning it has in mathematics"_test = [] {
    check_minimal_vector<double>();
    check_minimal_vector<Batch>();
  };

  tag("fn:ansatz::core::VectorOperators") / "works for vectors that a layout creates"_test = [] {
    const archetype::Layout layout(4);
    auto y = layout.create_vector<double>(core::Lifetime::scratch);
    auto x = layout.create_vector<double>(core::Lifetime::scratch);
    auto z = layout.create_vector<double>(core::Lifetime::scratch);
    check(y, x, z);
  };

  tag("fn:ansatz::core::VectorOperators") / "works for small vectors"_test = [] {
    check_small_vector<double>();
    check_small_vector<float>();
    check_small_vector<Batch>();
  };

  tag("fn:ansatz::core::VectorOperators") / "a small vector is reset with empty braces"_test = [] {
    archetype::SmallVector<> x;
    x[0] = 1;
    x[3] = 2;
    x = {};
    expect(that % read(x) == std::vector<double>(4, 0.0));
  };
};
}  // namespace

// Archetypes: for each vector concept, a type with exactly the members that the concept lists.
//
// Instantiate an algorithm with the archetype of the concept it asks for. If it uses anything that
// the concept does not promise, it does not compile.
//
// They work, with four values, and note which named functions are called.
#pragma once

#include <ansatz/core/math.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/core/vector_operators.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace archetype {

// The calls of set_linear_combination, add_scaled, scale and copy since the test cleared it.
inline std::vector<std::string> calls;

// The named functions. `numbers` is for the tests, and is not part of any concept.
template <class T>
struct NamedFunctions {
  std::array<T, 4> numbers{};

  void zero() { numbers.fill(T(0)); }
  void copy(const NamedFunctions& x) {
    calls.emplace_back("copy");
    numbers = x.numbers;
  }
  void scale(const T& a) {
    calls.emplace_back("scale");
    for (T& number : numbers) { number *= a; }
  }
  void add_scaled(const T& a, const NamedFunctions& x) {
    calls.emplace_back("add_scaled");
    for (std::size_t i = 0; i < 4; ++i) { numbers[i] += a * x.numbers[i]; }
  }
  template <class Self>
  void set_linear_combination(this Self& self,
                              std::type_identity_t<std::span<const T>> coefficients,
                              std::type_identity_t<std::span<const Self* const>> vectors) {
    calls.push_back("set_linear_combination of " + std::to_string(vectors.size()));
    for (std::size_t i = 0; i < 4; ++i) {
      T sum = 0;
      for (std::size_t k = 0; k < vectors.size(); ++k) {
        sum += coefficients[k] * vectors[k]->numbers[i];
      }
      self.numbers[i] = sum;
    }
  }
  [[nodiscard]] T dot(const NamedFunctions& x) const {
    T sum = 0;
    for (std::size_t i = 0; i < 4; ++i) { sum += numbers[i] * x.numbers[i]; }
    return sum;
  }
  [[nodiscard]] T norm() const { return ansatz::core::sqrt(dot(*this)); }
  [[nodiscard]] T wrms_norm(const NamedFunctions& weights) const {
    T sum = 0;
    for (std::size_t i = 0; i < 4; ++i) {
      const T scaled = numbers[i] * weights.numbers[i];
      sum += scaled * scaled;
    }
    return ansatz::core::sqrt(sum / T(4));
  }
  [[nodiscard]] T weighted_max_norm(const NamedFunctions& weights) const {
    T largest = 0;
    for (std::size_t i = 0; i < 4; ++i) {
      largest = ansatz::core::max(largest, ansatz::core::abs(numbers[i] * weights.numbers[i]));
    }
    return largest;
  }
};

// Neither copied nor moved nor created without arguments, as core::Vector promises none of it.
template <class T = double>
class Vector : public ansatz::core::VectorOperators<Vector<T>>, public NamedFunctions<T> {
 public:
  using value_type = T;
  using ansatz::core::VectorOperators<Vector>::operator=;

  explicit Vector(const std::array<T, 4>& numbers) : NamedFunctions<T>{numbers} {}
  Vector(const Vector&) = delete;
  Vector& operator=(const Vector& other) {
    if (this != &other) { this->copy(other); }
    return *this;
  }
  ~Vector() = default;
};

class DistributedVector;

class Layout {
 public:
  explicit Layout(int /*size*/) {}
  template <std::same_as<double> T>
  [[nodiscard]] DistributedVector create_vector(ansatz::core::Lifetime lifetime) const;
};

class DistributedVector : public ansatz::core::VectorOperators<DistributedVector>,
                          public NamedFunctions<double> {
 public:
  using value_type = double;
  using layout_type = Layout;
  using ansatz::core::VectorOperators<DistributedVector>::operator=;

  DistributedVector(const DistributedVector&) = delete;
  DistributedVector(DistributedVector&&) = default;
  DistributedVector& operator=(const DistributedVector& other) = default;
  DistributedVector& operator=(DistributedVector&&) = default;
  ~DistributedVector() = default;

  [[nodiscard]] const Layout& layout() const { return layout_; }

 private:
  friend class Layout;
  explicit DistributedVector(const Layout& layout) : layout_(layout) {}
  Layout layout_;
};

template <std::same_as<double> T>
DistributedVector Layout::create_vector(ansatz::core::Lifetime /*lifetime*/) const {
  return DistributedVector(*this);
}

template <class T = double>
class SmallVector : public ansatz::core::VectorOperators<SmallVector<T>>,
                    public NamedFunctions<T> {
 public:
  using value_type = T;
  using ansatz::core::VectorOperators<SmallVector>::operator=;

  SmallVector() = default;

  T& operator[](std::size_t i) { return this->numbers[i]; }
  const T& operator[](std::size_t i) const { return this->numbers[i]; }
};

}  // namespace archetype

template <>
struct std::tuple_size<archetype::SmallVector<double>> : std::integral_constant<std::size_t, 4> {};
template <>
struct std::tuple_size<archetype::SmallVector<float>> : std::integral_constant<std::size_t, 4> {};
template <>
struct std::tuple_size<archetype::SmallVector<ansatz::core::Simd<double, 2>>>
    : std::integral_constant<std::size_t, 4> {};

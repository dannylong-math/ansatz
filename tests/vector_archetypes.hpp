// A vector with four values, which notes the named functions that are called.
#pragma once

#include <ansatz/core/math.hpp>
#include <ansatz/core/vector_operators.hpp>

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace archetype {

// The calls of set_linear_combination, add_scaled, scale and copy since the test cleared it.
inline std::vector<std::string> calls;

// The named functions. `numbers` is for the tests.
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

}  // namespace archetype

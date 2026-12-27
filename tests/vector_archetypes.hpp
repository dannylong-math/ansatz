// Archetypes: for each vector concept, a type with exactly the members that the concept lists.
//
// Instantiate an algorithm with the archetype of the concept it asks for. If it uses anything that
// the concept does not promise, it does not compile.
//
// They work, with four values, and note which named functions are called.
#pragma once

#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/max_over_ranks.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/core/sum_over_ranks.hpp>
#include <ansatz/core/vector_operators.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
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

// What a vector needs in addition if it is divided among ranks. This one is on a single rank.
struct DistributedFunctions : NamedFunctions<double> {
  struct Done {
    void wait() const {}
  };
  void set_product(const DistributedFunctions& w, const DistributedFunctions& x) {
    for (std::size_t i = 0; i < 4; ++i) { numbers[i] = w.numbers[i] * x.numbers[i]; }
  }
  void set_quotient(const DistributedFunctions& x, const DistributedFunctions& w) {
    for (std::size_t i = 0; i < 4; ++i) { numbers[i] = x.numbers[i] / w.numbers[i]; }
  }
  void set_error_weights(const DistributedFunctions& x, double relative, double absolute) {
    for (std::size_t i = 0; i < 4; ++i) {
      numbers[i] = 1 / (relative * std::abs(x.numbers[i]) + absolute);
    }
  }
  void set_random(std::uint64_t seed) {
    for (std::size_t i = 0; i < 4; ++i) {
      numbers[i] = std::sin(static_cast<double>((7 * seed + i + 1) * (i + 2)));
    }
  }
  [[nodiscard]] double max_norm() const {
    double largest = 0;
    for (const double number : numbers) { largest = std::max(largest, std::abs(number)); }
    return largest;
  }
  void refresh_ghosts() const {}
  [[nodiscard]] Done start_refresh_ghosts() const { return {}; }
  void reset_ghosts(ansatz::core::Combine /*combine*/) {}
  void combine_ghosts(ansatz::core::Combine /*combine*/) {}
  [[nodiscard]] Done start_combine_ghosts(ansatz::core::Combine /*combine*/) { return {}; }

  [[nodiscard]] ansatz::core::LocalSum<double> local_dot(const DistributedFunctions& x) const {
    return {{dot(x)}};
  }
  [[nodiscard]] ansatz::core::LocalNorm<double> local_norm() const { return {{dot(*this)}}; }
  [[nodiscard]] ansatz::core::LocalRootMeanSquare<double> local_wrms_norm(
      const DistributedFunctions& weights) const {
    const double mean = wrms_norm(weights);
    return {{4 * mean * mean, 4}};
  }
  [[nodiscard]] ansatz::core::LocalMaxNorm<double> local_max_norm() const {
    return ansatz::core::LocalMaxNorm<double>::of(max_norm());
  }
  [[nodiscard]] ansatz::core::LocalMaxNorm<double> local_weighted_max_norm(
      const DistributedFunctions& weights) const {
    return ansatz::core::LocalMaxNorm<double>::of(weighted_max_norm(weights));
  }
};

class DistributedVector;
class Basis;

class Layout {
 public:
  [[nodiscard]] static const ansatz::core::Context<>& context() {
    static const ansatz::core::Context<> context;
    return context;
  }
  // Products with a basis have relative errors up to `product_error`, each a different one.
  explicit Layout(int /*size*/, double product_error = 0) : product_error_(product_error) {}
  template <std::same_as<double> T>
  [[nodiscard]] DistributedVector create_vector(ansatz::core::Lifetime lifetime) const;
  template <std::same_as<double> T>
  [[nodiscard]] Basis create_basis(int count) const;

 private:
  friend class Basis;
  double product_error_;
};

class DistributedVector : public ansatz::core::VectorOperators<DistributedVector>,
                          public DistributedFunctions {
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

  // For Krylov methods, along with Basis.
  void add_scaled_basis(std::span<const double> coefficients, const Basis& basis);

 private:
  friend class Layout;
  explicit DistributedVector(const Layout& layout) : layout_(layout) {}
  Layout layout_;
};

template <std::same_as<double> T>
DistributedVector Layout::create_vector(ansatz::core::Lifetime /*lifetime*/) const {
  return DistributedVector(*this);
}

// What ansatz::linalg::KrylovVector asks for in addition.
class Basis {
 public:
  Basis(const Basis&) = delete;
  Basis(Basis&&) = default;
  Basis& operator=(const Basis&) = delete;
  Basis& operator=(Basis&&) = default;
  ~Basis() = default;

  const DistributedVector& operator[](int j) const { return vectors_[static_cast<std::size_t>(j)]; }
  void set(int j, double a, const DistributedVector& x) {
    vectors_[static_cast<std::size_t>(j)] = a * x;
  }
  void local_multi_dot(const DistributedVector& x, std::span<double> products) const {
    ++product_calls_;
    for (std::size_t j = 0; j < products.size(); ++j) {
      const double error = product_error_ * std::sin(3 * product_calls_ + static_cast<double>(j));
      products[j] = (1 + error) * vectors_[j].dot(x);
    }
  }

 private:
  friend class Layout;
  Basis(const Layout& layout, int count) : product_error_(layout.product_error_) {
    for (int j = 0; j < count; ++j) {
      vectors_.push_back(layout.create_vector<double>(ansatz::core::Lifetime::scratch));
    }
  }
  std::vector<DistributedVector> vectors_;
  double product_error_;
  mutable int product_calls_ = 0;
};

template <std::same_as<double> T>
Basis Layout::create_basis(int count) const {
  return Basis(*this, count);
}

inline void DistributedVector::add_scaled_basis(std::span<const double> coefficients,
                                                const Basis& basis) {
  for (std::size_t j = 0; j < coefficients.size(); ++j) {
    *this += coefficients[j] * basis[static_cast<int>(j)];
  }
}

template <class T = double>
class SmallVector : public ansatz::core::VectorOperators<SmallVector<T>>,
                    public NamedFunctions<T> {
 public:
  using value_type = T;
  using ansatz::core::VectorOperators<SmallVector>::operator=;

  SmallVector() = default;

  static constexpr std::size_t size() { return 4; }
  T& operator[](std::size_t i) { return this->numbers[i]; }
  const T& operator[](std::size_t i) const { return this->numbers[i]; }
};

}  // namespace archetype

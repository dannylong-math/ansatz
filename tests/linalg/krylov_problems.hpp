// Linear systems for tests of Krylov methods, and what they need to run on one rank.
#pragma once

#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/basis.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/vector.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <ostream>
#include <span>
#include <vector>

namespace ansatz::linalg {
inline std::ostream& operator<<(std::ostream& out, LinearSolveError error) {
  return out << to_string(error);
}
}  // namespace ansatz::linalg

using Evaluation = ansatz::core::Result<void, ansatz::core::EvaluationError>;

// A dense matrix for vectors on one rank. It counts how often it is applied.
struct Matrix {
  std::vector<std::vector<double>> rows;
  int applications = 0;

  template <class In, class Out>
  Evaluation apply(const In& x, Out& y) {
    ++applications;
    const std::span from = x.owned_values();
    const std::span to = y.owned_values();
    for (std::size_t i = 0; i < rows.size(); ++i) {
      double sum = 0;
      for (std::size_t j = 0; j < from.size(); ++j) { sum += rows[i][j] * double{from[j]}; }
      to[i] = static_cast<typename Out::value_type>(sum);
    }
    return ansatz::core::ok();
  }

  // The 2-norm of w * (b - A x), computed without the solver.
  [[nodiscard]] double residual(const auto& b, const auto& x, std::span<const double> w = {}) const {
    double sum = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      double r = double{b.values()[i]};
      for (std::size_t j = 0; j < rows.size(); ++j) { r -= rows[i][j] * double{x.values()[j]}; }
      sum += r * r * (w.empty() ? 1 : w[i] * w[i]);
    }
    return std::sqrt(sum);
  }
};

inline Matrix diagonal(const std::vector<double>& numbers) {
  Matrix a{std::vector(numbers.size(), std::vector<double>(numbers.size()))};
  for (std::size_t i = 0; i < numbers.size(); ++i) { a.rows[i][i] = numbers[i]; }
  return a;
}

// Diffusion and transport between n cells in a row. It is not symmetric.
inline Matrix transport(std::size_t n) {
  Matrix a{std::vector(n, std::vector<double>(n))};
  for (std::size_t i = 0; i < n; ++i) {
    a.rows[i][i] = 2.1;
    if (i > 0) { a.rows[i][i - 1] = -1.3; }
    if (i + 1 < n) { a.rows[i][i + 1] = -0.7; }
  }
  return a;
}

// Diffusion between n cells in a row. Symmetric, with eigenvalues between `shift` and 4 + `shift`.
inline Matrix diffusion(std::size_t n, double shift = 0) {
  Matrix a{std::vector(n, std::vector<double>(n))};
  for (std::size_t i = 0; i < n; ++i) {
    a.rows[i][i] = 2 + shift;
    if (i > 0) { a.rows[i][i - 1] = -1; }
    if (i + 1 < n) { a.rows[i][i + 1] = -1; }
  }
  return a;
}

// Leaves NaN in the output of the n-th application, and reports a failure or forgets to.
struct FailsAt {
  Matrix matrix;
  int failing;
  bool is_reported = true;

  template <class V>
  Evaluation apply(const V& x, V& y) {
    auto result = matrix.apply(x, y);
    if (matrix.applications != failing) { return result; }
    std::ranges::fill(y.owned_values(), std::numeric_limits<typename V::value_type>::quiet_NaN());
    if (!is_reported) { return result; }
    return result.and_also([] {
      return Evaluation(ansatz::core::recoverable(ansatz::core::EvaluationError::invalid_state, "no density"));
    });
  }
};

// Multiplies each entry of an archetype::DistributedVector by its own number.
struct Stretch {
  std::array<double, 4> factors;

  template <class V>
  Evaluation apply(const V& x, V& y) {
    for (std::size_t i = 0; i < 4; ++i) { y.numbers[i] = factors[i] * x.numbers[i]; }
    return ansatz::core::ok();
  }
};

// The identity. Counts how often it is told of a change of the size.
struct CountsResizes {
  int* resizes;

  template <class Registry>
  void create_storage(Registry& /*registry*/) {}
  void after_resize() { ++*resizes; }
  template <class V>
  Evaluation apply(const V& x, V& y) {
    y = x;
    return ansatz::core::ok();
  }
};

// Moves each entry to the next place. GMRES makes no progress until it has all n vectors.
inline Matrix shift(std::size_t n) {
  Matrix a{std::vector(n, std::vector<double>(n))};
  for (std::size_t i = 0; i < n; ++i) { a.rows[(i + 1) % n][i] = 1; }
  return a;
}

// A right-hand side and a solution of n values, and the memory for a solver.
template <class T = double>
struct System {
  explicit System(std::size_t n)
      : layout(registry.create_layout({.owned = static_cast<ansatz::core::LocalIndex>(n)})) {
    registry.allocate();
  }

  // Connects the solver and returns it.
  template <class Solver>
  Solver& connect(Solver& solver) {
    registry.connect(solver);
    return solver;
  }

  // Gives all vectors another size, with the value 1 in each entry.
  void resize(ansatz::core::LocalIndex size) {
    registry.resize(layout, {.owned = size}, []<class S>(std::span<const S>, std::span<S> to) {
      std::ranges::fill(to, S(1));
    });
  }

  static void set(auto& vector, const std::vector<double>& numbers) {
    for (std::size_t i = 0; i < numbers.size(); ++i) {
      vector.owned_values()[i] = static_cast<T>(numbers[i]);
    }
  }
  [[nodiscard]] std::vector<double> solution() const {
    return {x.owned_values().begin(), x.owned_values().end()};
  }

  ansatz::core::Context<> context;
  ansatz::core::MemoryRegistry<> registry{context};
  ansatz::linalg::Layout<> layout;
  ansatz::linalg::Vector<T> b = layout.template create_vector<T>(ansatz::core::Lifetime::persistent);
  ansatz::linalg::Vector<T> x = layout.template create_vector<T>(ansatz::core::Lifetime::persistent);
  ansatz::linalg::Vector<T> scale = layout.template create_vector<T>(ansatz::core::Lifetime::persistent);
};

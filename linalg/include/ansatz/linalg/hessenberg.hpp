/// @file
/// The small least-squares problem inside of GMRES.
#pragma once

#include <cassert>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

namespace ansatz::linalg::detail {

// Finds the y with the smallest |beta e_0 - H y|, where e_0 = (1, 0, ...) and the matrix H grows by
// one column at a time. Column k has k + 2 numbers, and 0 below them.
//
// Each new column is rotated so that H becomes upper triangular. What the rotations leave in the
// last row is the residual, so it is known without computing y.
//
// All ranks do the same with the same numbers.
class HessenbergLeastSquares {
public:
  explicit HessenbergLeastSquares(int most_columns)
      : rows_(static_cast<std::size_t>(most_columns) + 1), triangle_(rows_ * (rows_ - 1)),
        rotated_(rows_), rotations_(rows_ - 1) {}

  // Removes all columns.
  void start(double beta) {
    size_ = 0;
    rotated_[0] = beta;
  }

  [[nodiscard]] std::size_t size() const { return size_; }

  // The smallest norm for the columns so far.
  [[nodiscard]] double residual_norm() const { return std::abs(rotated_[size_]); }

  // Adds a column. If its last number is 0, it can depend on the columns before it, up to a
  // relative error of `rounding`. It is of no use then, is left out, and the result is false.
  [[nodiscard]] bool add_column(std::span<const double> column, double rounding) {
    const Rotation rotation = rotate(column);
    double* const r = &triangle_[size_ * rows_];
    if (column[size_ + 1] == 0) {
      double squares = 0;
      for (std::size_t i = 0; i <= size_; ++i) squares += r[i] * r[i];
      if (std::abs(r[size_]) <= rounding * std::sqrt(squares)) return false;
    }
    rotations_[size_] = rotation;
    rotated_[size_ + 1] = -rotation.s * rotated_[size_];
    rotated_[size_] *= rotation.c;
    ++size_;
    return true;
  }

  // The norm of the residual if this column was added.
  [[nodiscard]] double residual_norm_with(std::span<const double> column) {
    return std::abs(rotate(column).s * rotated_[size_]);
  }

  // Computes y, with one number for each column.
  // TODO(blas): trsv.
  void solve(std::span<double> y) const {
    assert(y.size() == size_);
    for (std::size_t i = size_; i-- > 0;) {
      double sum = rotated_[i];
      for (std::size_t j = i + 1; j < size_; ++j) sum -= triangle_[j * rows_ + i] * y[j];
      y[i] = sum / triangle_[i * rows_ + i];
    }
  }

private:
  struct Rotation {
    double c;
    double s;
  };

  // Applies all rotations to a column, and one more that makes its last number 0. The result is
  // stored behind the last column. Returns the new rotation.
  // TODO(blas): rot and rotg.
  Rotation rotate(std::span<const double> column) {
    assert(size_ + 1 < rows_ && column.size() == size_ + 2);
    double* const r = &triangle_[size_ * rows_];
    double last = column[0];
    for (std::size_t i = 0; i < size_; ++i) {
      const auto [c, s] = rotations_[i];
      r[i] = c * last + s * column[i + 1];
      last = -s * last + c * column[i + 1];
    }
    r[size_] = std::hypot(last, column[size_ + 1]);
    if (r[size_] == 0) return {.c = 1, .s = 0};
    return {.c = last / r[size_], .s = column[size_ + 1] / r[size_]};
  }

  std::size_t rows_;                // the most that H can have
  std::size_t size_ = 0;            // number of columns so far
  std::vector<double> triangle_;    // the rotated H, column by column
  std::vector<double> rotated_;     // the right-hand side after the rotations
  std::vector<Rotation> rotations_; // one for each column
};

} // namespace ansatz::linalg::detail

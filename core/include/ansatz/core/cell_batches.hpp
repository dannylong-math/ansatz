/// @file
/// Cells in groups that are computed at once, one cell in each lane of a `Simd`.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/index.hpp>

#include <bit>
#include <cassert>
#include <concepts>
#include <type_traits>

namespace ansatz::core {

/// The cells that one call of a kernel computes.
///
/// - `lanes` is the number of lanes, known at compile time. It is a power of two.
/// - `size()` is the number of cells, from 1 to `lanes`. They are in the first lanes.
/// - `batch[lane]` is the cell in a lane. A lane without a cell gives one of the other cells, so
///   that a kernel finds a valid state in every lane.
template <class B>
concept CellBatch = requires(const B& batch, int lane) {
  typename std::bool_constant<(B::lanes > 0)>;
  { batch.size() } -> std::same_as<int>;
  { batch[lane] } -> std::same_as<LocalIndex>;
};

/// Batches of cells that a loop can go through.
///
/// `size()` is the number of batches, and `batches[i]` one of them, which is a `CellBatch`. It
/// is copied into the loop, so it should be small and refer to the tables that it needs.
template <class B>
concept CellBatchList = std::copy_constructible<B> && requires(const B& batches, LocalIndex i) {
  { batches.size() } -> std::same_as<LocalIndex>;
  { batches[i] } -> CellBatch;
};

/// Divides cells with consecutive numbers into batches of `N`. The last one may have fewer.
///
/// @tparam N Number of lanes, a power of two.
template <int N>
  requires(N > 0) && (std::has_single_bit(static_cast<unsigned>(N)))
class CellBatches {
public:
  /// Consecutive cells, one in each lane.
  class Batch {
  public:
    /// Number of lanes.
    static constexpr int lanes = N;

    /// How many lanes have a cell of their own.
    ///
    /// @return The number of cells, at least 1.
    [[nodiscard]] ANSATZ_FUNCTION int size() const noexcept { return size_; }

    /// The cell in a lane.
    ///
    /// @param lane Number of the lane.
    /// @return The cell. Lanes from `size()` on repeat the last one.
    /// @pre `lane` is at least 0 and less than `lanes`.
    [[nodiscard]] ANSATZ_FUNCTION LocalIndex operator[](int lane) const {
      assert(lane >= 0 && lane < N);
      return first_ + (lane < size_ ? lane : size_ - 1);
    }

  private:
    friend class CellBatches;

    /// Describes a batch.
    ///
    /// @param first Its first cell.
    /// @param size How many cells it has.
    ANSATZ_FUNCTION Batch(LocalIndex first, int size) noexcept : first_(first), size_(size) {}

    LocalIndex first_; ///< The cell in the first lane.
    int size_;         ///< How many cells there are.
  };

  /// Divides a range of cells.
  ///
  /// @param cells The cells.
  /// @pre `cells.begin` is not negative and not larger than `cells.end`.
  explicit CellBatches(IndexRange cells) : cells_(cells) {
    assert(cells.begin >= 0 && cells.begin <= cells.end);
  }

  /// How many batches there are.
  ///
  /// @return The number of batches, 0 if there are no cells.
  [[nodiscard]] ANSATZ_FUNCTION LocalIndex size() const noexcept {
    const LocalIndex cells = cells_.end - cells_.begin;
    return cells / N + (cells % N == 0 ? 0 : 1);
  }

  /// One batch.
  ///
  /// @param batch Its number.
  /// @return The cells in it.
  /// @pre `batch` is at least 0 and less than `size()`.
  [[nodiscard]] ANSATZ_FUNCTION Batch operator[](LocalIndex batch) const {
    assert(batch >= 0 && batch < size());
    const LocalIndex first = cells_.begin + batch * N;
    const LocalIndex rest = cells_.end - first;
    return Batch(first, rest < N ? static_cast<int>(rest) : N);
  }

private:
  IndexRange cells_; ///< All cells.
};

} // namespace ansatz::core

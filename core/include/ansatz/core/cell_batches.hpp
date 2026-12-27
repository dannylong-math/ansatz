/// @file
/// Cells in groups that are computed at once, one cell in each lane of a `Simd`.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/index.hpp>

#include <bit>
#include <cassert>
#include <concepts>
#include <span>
#include <type_traits>
#include <utility>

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

/// Batches of which the first ones need no values of other ranks.
///
/// `interior_size()` is the number of batches at the start of the list whose cells read no ghost
/// values. `ansatz::core::run_pass` can compute them while the ghost values are on their way. They
/// may still write results to ghost entries.
///
/// If a pass reads several fields, this holds for all of them. A number that is too small does no
/// harm.
template <class B>
concept InteriorFirstBatchList = CellBatchList<B> && requires(const B& batches) {
  { batches.interior_size() } -> std::same_as<LocalIndex>;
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

/// Divides the cells of a list into batches of `N`, in the order of the list. The last one may have
/// fewer.
///
/// Put the cells that read no ghost values first, and say how many they are. Then a pass can
/// compute them before the ghost values are there, see `InteriorFirstBatchList`.
///
/// ```cpp
/// // Eight cells in a row, of which the first and the last one read values of other ranks.
/// const std::vector<core::LocalIndex> cells{1, 2, 3, 4, 5, 6, 0, 7};
/// const core::ListedCellBatches<4> batches(cells, 6); // the first of the two batches is interior
/// ```
///
/// @tparam N Number of lanes, a power of two.
template <int N>
  requires(N > 0) && (std::has_single_bit(static_cast<unsigned>(N)))
class ListedCellBatches {
public:
  /// Cells that are next to each other in the list, one in each lane.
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
      return cells_[lane < size_ ? lane : size_ - 1];
    }

  private:
    friend class ListedCellBatches;

    /// Describes a batch.
    ///
    /// @param cells Its first cell in the list.
    /// @param size How many cells it has.
    ANSATZ_FUNCTION Batch(const LocalIndex* cells, int size) noexcept
        : cells_(cells), size_(size) {}

    const LocalIndex* cells_; ///< The cell in the first lane, followed by the others.
    int size_;                ///< How many cells there are.
  };

  /// Divides a list of cells.
  ///
  /// @param cells The cells. The list has to live, and stay the same, as long as the batches are
  ///   used.
  /// @param interior_cells How many cells at the start of the list read no ghost values.
  /// @pre `interior_cells` is not negative and not larger than the number of cells, which a
  ///   `LocalIndex` can count.
  ListedCellBatches(std::span<const LocalIndex> cells, LocalIndex interior_cells)
      : cells_(cells.data()), count_(static_cast<LocalIndex>(cells.size())),
        interior_cells_(interior_cells) {
    assert(std::in_range<LocalIndex>(cells.size()));
    assert(interior_cells >= 0 && interior_cells <= count_);
  }

  /// How many batches there are.
  ///
  /// @return The number of batches, 0 if there are no cells.
  [[nodiscard]] ANSATZ_FUNCTION LocalIndex size() const noexcept {
    return count_ / N + (count_ % N == 0 ? 0 : 1);
  }

  /// How many batches at the start have only cells that read no ghost values.
  ///
  /// One batch may have cells of both kinds. It does not count, so that no lanes stay empty between
  /// the two kinds.
  ///
  /// @return The number of batches.
  [[nodiscard]] ANSATZ_FUNCTION LocalIndex interior_size() const noexcept {
    return interior_cells_ == count_ ? size() : interior_cells_ / N;
  }

  /// One batch.
  ///
  /// @param batch Its number.
  /// @return The cells in it.
  /// @pre `batch` is at least 0 and less than `size()`.
  [[nodiscard]] ANSATZ_FUNCTION Batch operator[](LocalIndex batch) const {
    assert(batch >= 0 && batch < size());
    const LocalIndex first = batch * N;
    const LocalIndex rest = count_ - first;
    return Batch(cells_ + first, rest < N ? static_cast<int>(rest) : N);
  }

private:
  // TODO: a GPU needs the list in its own memory.
  const LocalIndex* cells_;   ///< The list.
  LocalIndex count_;          ///< How many cells it has.
  LocalIndex interior_cells_; ///< How many of them read no ghost values.
};

} // namespace ansatz::core

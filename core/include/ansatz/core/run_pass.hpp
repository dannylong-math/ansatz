/// @file
/// Passes over the cells of a grid: a kernel computes a batch of cells at once from values that
/// are gathered for it, and its results are combined into a field.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/for_each.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/kernel_scratch.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/simd.hpp>

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <source_location>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

namespace ansatz::core {

/// How the results of neighboring cells for the same value of a field are combined.
enum class Combine : std::uint8_t {
  add, ///< Their sum, added to what the field held before.
  max, ///< The largest of them and of what the field held before. NaN if any of them is.
};

/// Where the values of a cell are in a field.
///
/// - `size` is the number of values of each cell, known at compile time. If a point has several
///   components, each counts.
/// - `map(cell, i)` is the place of value `i` in the field, from 0 to `size - 1`. Kernels find it
///   at `i` in their array.
///
/// It can look the place up in a table, or compute it on a regular grid. It is copied into the
/// loop, so it should be small and refer to its table.
template <class M>
concept CellMap = std::copy_constructible<M> && requires(const M& map, LocalIndex cell, int i) {
  typename std::bool_constant<(M::size > 0)>;
  { map(cell, i) } -> std::same_as<LocalIndex>;
};

/// Something that holds numbers of a field and gives access to them with `values()`, such as
/// `ansatz::core::Array`.
///
/// For a field that is only read, use the `const` type.
template <class F>
concept CellField = requires(F& field) { std::span(field.values()); };

/// A field whose numbers can be changed, so that a pass can write it.
template <class F>
concept WritableCellField =
    CellField<F> &&
    !std::is_const_v<typename decltype(std::span(std::declval<F&>().values()))::element_type>;

namespace detail {

template <CellField F>
using FieldNumber = std::remove_const_t<
    typename decltype(std::span(std::declval<F&>().values()))::element_type>;

// The values of a batch: one Simd for each value of a cell, one lane for each cell.
template <class T, int Lanes, CellMap Map>
using LocalValues = std::array<Simd<T, Lanes>, static_cast<std::size_t>(Map::size)>;

// What the loop needs to read a field. Unlike Gather, it holds the address of the numbers.
template <class T, CellMap Map>
struct GatherLoop {
  std::span<const T> values;
  Map map;

  template <CellBatch Batch>
  [[nodiscard]] ANSATZ_FUNCTION LocalValues<T, Batch::lanes, Map>
  operator()(const Batch& batch) const {
    LocalValues<T, Batch::lanes, Map> local;
    // TODO(benchmarks): look up the places for all lanes at once, with a table ordered that way.
    for (int i = 0; i < Map::size; ++i) {
      local[static_cast<std::size_t>(i)] = Simd<T, Batch::lanes>([&](int lane) {
        const auto place = static_cast<std::size_t>(map(batch[lane], i));
        assert(place < values.size() && "a map leads outside of a field that a pass reads");
        return values[place];
      });
    }
    return local;
  }
};

// What the loop needs to write a field.
template <Combine combine, class T, CellMap Map>
struct ScatterLoop {
  std::span<T> values;
  Map map;

  // Changes nothing when it is combined with a field.
  template <int Lanes>
  [[nodiscard]] static ANSATZ_FUNCTION LocalValues<T, Lanes, Map> neutral() {
    LocalValues<T, Lanes, Map> local;
    local.fill(combine == Combine::add ? T(0) : -std::numeric_limits<T>::infinity());
    return local;
  }

  // One lane after the other, as cells in the same batch can share a value.
  // TODO: if batches run at the same time, as on a GPU, this has to be atomic, or the backend
  // must only run batches together that share no values.
  template <CellBatch Batch>
  ANSATZ_FUNCTION void operator()(const Batch& batch,
                                  const LocalValues<T, Batch::lanes, Map>& local) const {
    // Almost all batches are full. A number of lanes known at compile time makes them faster.
    if (batch.size() == Batch::lanes) {
      scatter(batch, local, std::integral_constant<int, Batch::lanes>());
    } else {
      scatter(batch, local, batch.size());
    }
  }

  template <CellBatch Batch>
  ANSATZ_FUNCTION void scatter(const Batch& batch, const LocalValues<T, Batch::lanes, Map>& local,
                               auto cells) const {
    for (int i = 0; i < Map::size; ++i) {
      for (int lane = 0; lane < cells; ++lane) {
        const auto place = static_cast<std::size_t>(map(batch[lane], i));
        assert(place < values.size() && "a map leads outside of the field that a pass writes");
        const T value = local[static_cast<std::size_t>(i)][lane];
        T& target = values[place];
        if constexpr (combine == Combine::add) {
          target += value;
        } else if (value > target || value != value) { // the second is true for NaN
          target = value;
        }
      }
    }
  }
};

// Whether two arrays have a number in common.
template <class T, class U>
[[nodiscard]] bool overlap(std::span<const T> a, std::span<U> b) {
  const std::less<const void*> before; // unlike <, defined for addresses in different arrays
  return !a.empty() && !b.empty() && before(a.data(), b.data() + b.size()) &&
         before(b.data(), a.data() + a.size());
}

template <CellBatch Batch>
[[nodiscard]] std::string describe_cells(const Batch& batch) {
  std::string text = "cells " + std::to_string(batch[0]);
  for (int lane = 1; lane < batch.size(); ++lane) text += ", " + std::to_string(batch[lane]);
  return text;
}

} // namespace detail

/// A field that a pass reads, and where each cell finds its values. `gather_from` creates it.
///
/// @tparam Field Type of the field.
/// @tparam Map Type of the map.
template <class Field, CellMap Map>
  requires CellField<const Field>
class Gather {
public:
  /// Type of the numbers.
  using value_type = detail::FieldNumber<const Field>;

  /// Refers to a field.
  ///
  /// @param field The field, which has to live longer than this object.
  /// @param map Where the values of each cell are.
  Gather(const Field& field, Map map) : field_(&field), map_(std::move(map)) {}

  /// What a loop needs. It is only valid as long as the memory of the field stays the same.
  ///
  /// @return A function that takes a batch and returns its values.
  [[nodiscard]] detail::GatherLoop<value_type, Map> loop() const {
    return {.values = std::span(field_->values()), .map = map_};
  }

private:
  const Field* field_; ///< The field.
  Map map_;            ///< Where the values of each cell are.
};

/// The field that a pass writes, and where each cell puts its results. `scatter_into` creates it.
///
/// @tparam combine How results for the same value are combined.
/// @tparam Field Type of the field.
/// @tparam Map Type of the map.
template <Combine combine, WritableCellField Field, CellMap Map>
class Scatter {
public:
  /// Type of the numbers.
  using value_type = detail::FieldNumber<Field>;

  /// Refers to a field.
  ///
  /// @param field The field, which has to live longer than this object.
  /// @param map Where the values of each cell are.
  Scatter(Field& field, Map map) : field_(&field), map_(std::move(map)) {}

  /// What a loop needs. It is only valid as long as the memory of the field stays the same.
  ///
  /// @return A function that takes a batch and its results.
  [[nodiscard]] detail::ScatterLoop<combine, value_type, Map> loop() const {
    return {.values = std::span(field_->values()), .map = map_};
  }

private:
  Field* field_; ///< The field.
  Map map_;      ///< Where the values of each cell are.
};

/// States that a pass reads a field.
///
/// The result refers to the field. Create it in the call of `run_pass` if the field is a temporary
/// object, as that ends with the statement.
///
/// @param field The field. It has to live until the pass is done.
/// @param map Where the values of each cell are.
/// @return What `run_pass` takes in its list of fields to read.
template <class Field, CellMap Map>
  requires CellField<const Field>
[[nodiscard]] Gather<Field, Map> gather_from(const Field& field, Map map) {
  return Gather<Field, Map>(field, std::move(map));
}

/// States that a pass writes a field.
///
/// @tparam combine How results for the same value are combined.
/// @param field The field. It has to live until the pass is done.
/// @param map Where the results of each cell go.
/// @return What `run_pass` takes as the field to write.
template <Combine combine, WritableCellField Field, CellMap Map>
[[nodiscard]] Scatter<combine, Field, Map> scatter_into(Field& field, Map map) {
  return Scatter<combine, Field, Map>(field, std::move(map));
}

/// Runs a kernel for all batches of cells, on the backend of the context.
///
/// ```cpp
/// return core::run_pass(
///     context, core::CellBatches<4>({0, cells}),
///     [](const auto& batch, const auto& in, auto& out) {
///       const auto& [u, viscosity] = in;       // one array for each field that is read
///       out[0] = viscosity[0] * (u[0] - u[1]); // each element is a Simd, with a lane per cell
///       out[1] = viscosity[0] * (u[1] - u[0]);
///       return core::EvaluationError::none;
///     },
///     std::tuple{core::gather_from(u, nodes), core::gather_from(viscosity, per_cell)},
///     core::scatter_into<core::Combine::add>(residual, nodes));
/// ```
///
/// The kernel takes three arguments:
///
/// - the `CellBatch`,
/// - a `std::tuple` with an array of `Simd` for each field in `reads`, in the same order,
/// - an array of `Simd` for its results. They start at 0 for `Combine::add` and at minus infinity
///   for `Combine::max`, so results that it does not write change nothing.
///
/// It returns `EvaluationError::none` or what went wrong.
///
/// The last batch may have fewer cells than lanes. Its other lanes repeat one of the cells, and
/// their results are dropped. Only a kernel that combines lanes has to take care of that itself.
///
/// The results are combined with what the field holds, so set it to the right start before the
/// first pass that writes it, such as 0 for a sum. The kernel runs for every batch, also after
/// one failed, but the results of a failing batch are dropped. After a failure, the field is
/// therefore incomplete.
///
/// Neighboring cells write to the same place, so two batches must not write at the same time. This
/// is the case with all backends that exist, as they run one batch after another. A backend that
/// runs several at once needs atomic operations here, or an order in which batches that run
/// together share no values. Neither maps nor kernels have to change for that.
///
/// Sums depend on the order of the batches in their last digits. It is the same in every run.
///
/// Only this rank is looked at: ghost values that are read have to be up to date, results for
/// ghost values stay on this rank, and the other ranks do not know about a failure.
///
/// @param context Where to run.
/// @param batches The cells, as a `CellBatchList` such as `CellBatches`.
/// @param kernel Computes one batch. It is copied and called as `const`, in any order of the
///   batches.
/// @param reads A `std::tuple` of what `gather_from` returns, for each field that the kernel
///   reads. It may be empty.
/// @param write The field for the results, from `scatter_into`.
/// @param where Where the result was created. Leave it out to use the place of the call.
/// @return A success, or a failure with the code of the first failing batch and a message that
///   names the batch and its cells.
/// @pre `kernel` does not throw, and the field that is written shares no numbers with those that
///   are read.
// TODO: with several ranks, refresh the ghost values of `reads` before the loop and combine those
// of `write` with their owners after it, also if a batch failed. Both have the fields for that.
template <Backend B, Communication C, CellBatchList Batches, std::copy_constructible Kernel,
          class... Fields, CellMap... Maps, Combine combine, WritableCellField Output,
          CellMap OutputMap>
Result<void, EvaluationError>
run_pass(const Context<B, C>& context, const Batches& batches, const Kernel& kernel,
         const std::tuple<Gather<Fields, Maps>...>& reads,
         const Scatter<combine, Output, OutputMap>& write,
         std::source_location where = std::source_location::current()) {
  const auto scatter = write.loop();
  const auto gathers =
      std::apply([](const auto&... read) { return std::tuple(read.loop()...); }, reads);
  std::apply(
      [&](const auto&... gather) {
        assert((!detail::overlap(gather.values, scatter.values) && ...) &&
               "a pass writes a field that it reads");
      },
      gathers);

  const auto [index, error] = detail::find_first_failure(
      context.backend(), {.begin = 0, .end = batches.size()},
      [batches, kernel, gathers, scatter] ANSATZ_FUNCTION(LocalIndex i) {
        const CellBatch auto batch = batches[i];
        const auto in = std::apply(
            [&](const auto&... gather) { return std::tuple(gather(batch)...); }, gathers);
        auto out = scatter.template neutral<decltype(batch)::lanes>();
        const std::same_as<EvaluationError> auto failure = kernel(batch, in, out);
        if (failure == EvaluationError::none) scatter(batch, out);
        return failure;
      });
  if (error == EvaluationError::none) return ok(where);
  return recoverable(error,
                     std::string(to_string(error)) + " in batch " + std::to_string(index) + " (" +
                         detail::describe_cells(batches[index]) + ")",
                     where);
}

/// Runs a kernel that needs scratch memory for all batches of cells.
///
/// It does the same as the form without scratch memory. The kernel takes one more argument, a
/// reference to its `Scratch`, in front of the array for its results:
/// `kernel(batch, in, scratch, out)`.
///
/// At the start of a batch, the scratch memory holds whatever an earlier one left there. A kernel
/// therefore writes each number before it reads it.
///
/// @param context Where to run.
/// @param batches The cells, as a `CellBatchList` such as `CellBatches`.
/// @param kernel Computes one batch. It is copied and called as `const`, in any order of the
///   batches.
/// @param scratch The memory for this type of kernel. Only one pass can use it at a time.
/// @param reads A `std::tuple` of what `gather_from` returns, for each field that the kernel
///   reads. It may be empty.
/// @param write The field for the results, from `scatter_into`.
/// @param where Where the result was created. Leave it out to use the place of the call.
/// @return A success, or a failure with the code of the first failing batch and a message that
///   names the batch and its cells.
/// @pre `kernel` does not throw, the field that is written shares no numbers with those that are
///   read, no other pass is using `scratch`, and `MemoryRegistry::allocate` was called.
template <Backend B, Communication C, CellBatchList Batches, KernelWithScratch Kernel,
          class... Fields, CellMap... Maps, Combine combine, WritableCellField Output,
          CellMap OutputMap>
  requires std::copy_constructible<Kernel>
Result<void, EvaluationError>
run_pass(const Context<B, C>& context, const Batches& batches, const Kernel& kernel,
         KernelScratch<Kernel, B, C>& scratch, const std::tuple<Gather<Fields, Maps>...>& reads,
         const Scatter<combine, Output, OutputMap>& write,
         std::source_location where = std::source_location::current()) {
  const auto memory = scratch.start_pass();
  return run_pass(
      context, batches,
      [kernel, memory = memory.get()] ANSATZ_FUNCTION(
          const auto& batch, const auto& in, auto& out) { return kernel(batch, in, *memory, out); },
      reads, write, where);
}

} // namespace ansatz::core

/// @file
/// Passes over the cells of a grid: a kernel computes a batch of cells at once from values that
/// are gathered for it, and its results are combined into a field.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/for_each.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/kernel_scratch.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/ranks_in_step.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/simd.hpp>

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

namespace ansatz::core {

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

/// A field with ghost values that `ansatz::core::run_pass` renews before it reads them.
///
/// `field.start_refresh_ghosts()` starts to get the values of their owners. It returns an object
/// whose `wait()` returns once they are there. The object exists until the last of them was read.
/// `ansatz::core::DistributedVector` promises the same.
template <class F>
concept RefreshableField =
    CellField<const F> && requires(const F& field) { field.start_refresh_ghosts().wait(); };

/// A field with ghost values that a pass may read where their owners have them, without a copy.
///
/// - `field.start_reading()` starts to get ghost values, like `start_refresh_ghosts()`. The object
///   that it returns has the same `wait()`. Its end says that this rank reads them no more, so that
///   their owners can change them.
/// - `field.ghost_places()` says where to read each ghost value: how many numbers behind the first
///   one in `field.values()`, or in front of it if negative. It is empty if all are at their usual
///   places.
///
/// `ansatz::core::run_pass` prefers these functions. Maps stay the same, as it looks up the places
/// itself. Between the start and the end, a rank starts only what belongs to the same pass.
template <class F>
concept InPlaceField = RefreshableField<F> && requires(const F& field) {
  field.start_reading().wait();
  { field.ghost_places() } -> std::same_as<std::span<const LocalIndex>>;
};

/// A field in which `ansatz::core::run_pass` can write results for entries of other ranks.
///
/// - `field.reset_ghosts(combine)` gives the ghost entries values that change nothing.
/// - `field.start_combine_ghosts(combine)` starts to combine them into the values of their owners.
///   It returns an object whose `wait()` returns once that is done.
///
/// `ansatz::core::DistributedVector` promises the same.
template <class F>
concept CombinableField = WritableCellField<F> && requires(F& field, Combine combine) {
  field.reset_ghosts(combine);
  field.start_combine_ghosts(combine).wait();
};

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
  // Where the last of these values are instead, see InPlaceField. Empty if they are at their places.
  // TODO: a GPU needs them in its own memory.
  std::span<const LocalIndex> ghost_places;
  Map map;

  // The value that a map finds at a place, if there are ghost places. A branch would keep the lookups
  // from being vectorized, so values that are at their places read a ghost place too, for nothing.
  // TODO: passes of order 1 still take 10 to 15 % longer than without the lookup. A table for each
  // map that already has the final places would avoid that, but needs more memory.
  [[nodiscard]] ANSATZ_FUNCTION T at(std::size_t place) const {
    assert(place < values.size() && "a map leads outside of a field that a pass reads");
    const std::size_t first_ghost = values.size() - ghost_places.size();
    const bool is_ghost = place >= first_ghost;
    const std::ptrdiff_t ghost_place = ghost_places[is_ghost ? place - first_ghost : 0];
    return values.data()[is_ghost ? ghost_place : static_cast<std::ptrdiff_t>(place)];
  }

  template <CellBatch Batch>
  [[nodiscard]] ANSATZ_FUNCTION LocalValues<T, Batch::lanes, Map>
  operator()(const Batch& batch) const {
    // Decided once for the batch, so that other fields do not pay for the lookup.
    if (ghost_places.empty()) {
      return gather(batch, [this] ANSATZ_FUNCTION(std::size_t place) {
        assert(place < values.size() && "a map leads outside of a field that a pass reads, "
                                        "or to a ghost value in an interior batch");
        return values[place];
      });
    }
    return gather(batch, [this] ANSATZ_FUNCTION(std::size_t place) { return at(place); });
  }

  template <CellBatch Batch, class At>
  [[nodiscard]] ANSATZ_FUNCTION LocalValues<T, Batch::lanes, Map> gather(const Batch& batch,
                                                                         const At& find) const {
    LocalValues<T, Batch::lanes, Map> local;
    // TODO(benchmarks): look up the places for all lanes at once, with a table ordered that way.
    for (int i = 0; i < Map::size; ++i) {
      local[static_cast<std::size_t>(i)] = Simd<T, Batch::lanes>([&](int lane) {
        return find(static_cast<std::size_t>(map(batch[lane], i)));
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
    local.fill(neutral_value<T>(combine));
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
    // One zero for all values. With is_nan for each of them, some passes took a third longer.
    [[maybe_unused]] const T zero = detail::with_unknown_origin(T(0));
    for (int i = 0; i < Map::size; ++i) {
      for (int lane = 0; lane < cells; ++lane) {
        const auto place = static_cast<std::size_t>(map(batch[lane], i));
        assert(place < values.size() && "a map leads outside of the field that a pass writes");
        const T value = local[static_cast<std::size_t>(i)][lane];
        T& target = values[place];
        if constexpr (combine == Combine::add) {
          target += value;
        } else if (const T same = value + zero; value > target || same != same) {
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

template <class A, class B>
[[nodiscard]] bool is_same_object(const A& a, const B& b) noexcept {
  if constexpr (std::same_as<A, B>) {
    return &a == &b;
  } else {
    return false;
  }
}

// Stands for the refresh of a field that needs none.
struct NoRefresh {
  void wait() const noexcept {}
};

// Starts to refresh the ghost values of a field, unless one of those before it is the same field.
template <class Field, class... Before>
[[nodiscard]] auto start_refresh(const Field& field, const Before&... before) {
  if constexpr (InPlaceField<Field>) {
    std::optional<decltype(field.start_reading())> reading;
    if (!(is_same_object(field, before) || ...)) reading.emplace(field.start_reading());
    return reading;
  } else if constexpr (RefreshableField<Field>) {
    std::optional<decltype(field.start_refresh_ghosts())> refresh;
    if (!(is_same_object(field, before) || ...)) refresh.emplace(field.start_refresh_ghosts());
    return refresh;
  } else {
    return std::optional<NoRefresh>();
  }
}

// Starts to refresh the ghost values of all fields, each of them once. The result waits for them.
template <class... Fields>
[[nodiscard]] auto start_refreshes(const Fields&... fields) {
  const std::tuple all(&fields...);
  return [&]<std::size_t... Field>(std::index_sequence<Field...>) {
    const auto start = [&]<std::size_t... Before>(const auto* field,
                                                  std::index_sequence<Before...>) {
      return start_refresh(*field, *std::get<Before>(all)...);
    };
    // Braces keep the order, which has to be the same on all ranks.
    return std::tuple{start(std::get<Field>(all), std::make_index_sequence<Field>())...};
  }(std::index_sequence_for<Fields...>());
}

// How many batches at the start of a list read no ghost values, as far as the list knows.
template <CellBatchList Batches>
[[nodiscard]] LocalIndex count_interior(const Batches& batches) {
  if constexpr (InteriorFirstBatchList<Batches>) {
    const LocalIndex interior = batches.interior_size();
    assert(interior >= 0 && interior <= batches.size());
    return interior;
  } else {
    return 0;
  }
}

} // namespace detail

/// How a pass runs. It has no influence on the results.
struct PassOptions {
  /// Compute the interior batches of an `InteriorFirstBatchList` while the ghost values are on
  /// their way, instead of waiting first. Other lists do not tell which batches these are.
  ///
  /// What it gains depends on how much moves in the meantime. Many MPI libraries only move large
  /// messages on while the program calls them, and copies between ranks that share memory are made
  /// when the pass waits. So other ranks may wait for one that is busy with its interior batches. If
  /// it has many more of them than they have, the pass can take up to twice as long.
  // TODO(benchmarks): find out where it helps, also if the ranks have different shares of interior
  // cells, and whether to call MPI between batches.
  bool compute_while_waiting = true;
};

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

  /// The field.
  ///
  /// @return A reference to it.
  [[nodiscard]] const Field& field() const noexcept { return *field_; }

  /// What a loop needs. It is only valid as long as the memory of the field stays the same.
  ///
  /// @return A function that takes a batch and returns its values.
  [[nodiscard]] detail::GatherLoop<value_type, Map> loop() const {
    std::span<const LocalIndex> ghost_places;
    if constexpr (InPlaceField<Field>) ghost_places = field_->ghost_places();
    return {.values = std::span(field_->values()), .ghost_places = ghost_places, .map = map_};
  }

  /// The same for batches that read no ghost values. It needs no look-up of their places, and
  /// builds with assertions check that no ghost value is read.
  ///
  /// @return A function that takes a batch and returns its values.
  [[nodiscard]] detail::GatherLoop<value_type, Map> interior_loop() const {
    const detail::GatherLoop<value_type, Map> all = loop();
    std::size_t owned = all.values.size() - all.ghost_places.size();
    if constexpr (requires { std::span(field_->owned_values()); }) {
      owned = std::span(field_->owned_values()).size();
    }
    return {.values = all.values.first(owned), .ghost_places = {}, .map = map_};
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

  /// The field.
  ///
  /// @return A reference to it.
  [[nodiscard]] Field& field() const noexcept { return *field_; }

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
/// Sums depend on the order of the batches in their last digits. It is that of the list in every
/// run, also if some batches are computed before the ghost values are there.
///
/// With several ranks, all of them run the same pass, each with its own cells or none. The pass
/// takes care of ghost values:
///
/// - Those of a `RefreshableField` get the values of their owners before the kernel reads them.
///   Those of an `InPlaceField` may instead be read where their owners have them. Then the field
///   does not get them, so a loop of your own has to refresh them itself.
/// - The first batches of an `InteriorFirstBatchList` read no ghost values. By default, they are
///   computed while those are on their way, see `PassOptions`.
/// - Results for the ghost entries of a `CombinableField` are combined into the values of their
///   owners, in the order of the ranks, so each run gives the same result. What they held
///   before does not count.
///
/// Other fields, such as an `ansatz::core::Array`, stay as they are on each rank. A field that
/// never changes is refreshed in every pass as well. If its cells need no values of other ranks,
/// keep it in an array or in a vector without ghost entries, which sends no message.
///
/// @warning Only the ranks on which a kernel failed return a failure. The others took part in all
/// messages and return a success. A rank that then leaves out the next pass lets them wait
/// forever. So do not return early, and do not use `and_then`: `Result::and_also` runs the next
/// pass also after a failure. At the end, let all ranks agree, see `agree_on_failure`. Builds with
/// assertions stop with a fatal error if one rank starts a pass and another one something else.
///
/// @param context Where to run.
/// @param batches The cells, as a `CellBatchList` such as `CellBatches`.
/// @param kernel Computes one batch. It is copied and called as `const`, in any order of the
///   batches.
/// @param reads A `std::tuple` of what `gather_from` returns, for each field that the kernel
///   reads. It may be empty.
/// @param write The field for the results, from `scatter_into`.
/// @param options How the pass runs.
/// @param where Where the result was created. Leave it out to use the place of the call.
/// @return A success, or a failure with the code of the first failing batch and a message that
///   names the batch and its cells, by their numbers on this rank, and the rank if there are
///   several.
/// @pre `kernel` does not throw or communicate with other ranks, the field that is written shares
///   no numbers with those that are read, and none of the fields is in an exchange of ghost values
///   that was started before.
template <Backend B, Communication C, CellBatchList Batches, std::copy_constructible Kernel,
          class... Fields, CellMap... Maps, Combine combine, WritableCellField Output,
          CellMap OutputMap>
Result<void, EvaluationError>
run_pass(const Context<B, C>& context, const Batches& batches, const Kernel& kernel,
         const std::tuple<Gather<Fields, Maps>...>& reads,
         const Scatter<combine, Output, OutputMap>& write, PassOptions options = {},
         std::source_location where = std::source_location::current()) {
  static_assert(!RefreshableField<Output> || CombinableField<Output>,
                "The field that a pass writes has ghost values, but no functions to combine them");
  if constexpr ((RefreshableField<Fields> || ...) || CombinableField<Output>) {
    detail::check_in_step(context.communication(), detail::Step::pass, where);
  }
  const auto scatter = write.loop();
  const auto gathers =
      std::apply([](const auto&... read) { return std::tuple(read.loop()...); }, reads);
  std::apply(
      [&]([[maybe_unused]] const auto&... gather) {
        assert((!detail::overlap(gather.values, scatter.values) && ...) &&
               "a pass writes a field that it reads");
      },
      gathers);

  // Fails with the first failing batch of a part, or with none.
  const auto compute = [&](IndexRange part, const auto& gather_batch) {
    return detail::find_first_failure(
        context.backend(), part,
        [kernel, batches, gather_batch, scatter] ANSATZ_FUNCTION(LocalIndex i) {
          const CellBatch auto batch = batches[i];
          const auto in = std::apply(
              [&](const auto&... gather) { return std::tuple(gather(batch)...); }, gather_batch);
          auto out = scatter.template neutral<decltype(batch)::lanes>();
          const std::same_as<EvaluationError> auto failure = kernel(batch, in, out);
          if (failure == EvaluationError::none) scatter(batch, out);
          return failure;
        });
  };
  const auto [index, error] = [&] {
    // They end after the loops, which tells the owners that nobody reads the values anymore. This
    // matters for fields whose ghost values are not copies.
    auto refreshes = std::apply(
        [](const auto&... read) { return detail::start_refreshes(read.field()...); }, reads);
    if constexpr (CombinableField<Output>) write.field().reset_ghosts(combine);
    // Two parts of the same list, so neither the order nor the numbers of the batches change.
    const LocalIndex interior =
        options.compute_while_waiting ? detail::count_interior(batches) : 0;
    detail::FirstFailure first{.index = 0, .error = EvaluationError::none};
    if (interior > 0) {
      const auto interior_gathers = std::apply(
          [](const auto&... read) { return std::tuple(read.interior_loop()...); }, reads);
      first = compute({.begin = 0, .end = interior}, interior_gathers);
    }
    std::apply([](auto&... refresh) { ((refresh ? refresh->wait() : void()), ...); }, refreshes);
    const auto rest = compute({.begin = interior, .end = batches.size()}, gathers);
    return first.error != EvaluationError::none ? first : rest;
  }();
  // Also after a failure, as the other ranks count on it.
  if constexpr (CombinableField<Output>) write.field().start_combine_ghosts(combine).wait();
  if (error == EvaluationError::none) return ok(where);
  std::string message = std::string(to_string(error)) + " in batch " + std::to_string(index) +
                        " (" + detail::describe_cells(batches[index]) + ")";
  const C& communication = context.communication();
  if (communication.size() > 1) message += " on rank " + std::to_string(communication.rank());
  return recoverable(error, std::move(message), where);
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
/// @param options How the pass runs.
/// @param where Where the result was created. Leave it out to use the place of the call.
/// @return A success, or a failure with the code of the first failing batch and a message that
///   names the batch and its cells, by their numbers on this rank, and the rank if there are
///   several.
/// @pre `kernel` does not throw or communicate with other ranks, the field that is written shares
///   no numbers with those that are read, no other pass is using `scratch`, and
///   `MemoryRegistry::allocate` was called.
template <Backend B, Communication C, CellBatchList Batches, KernelWithScratch Kernel,
          class... Fields, CellMap... Maps, Combine combine, WritableCellField Output,
          CellMap OutputMap>
  requires std::copy_constructible<Kernel>
Result<void, EvaluationError>
run_pass(const Context<B, C>& context, const Batches& batches, const Kernel& kernel,
         KernelScratch<Kernel, B, C>& scratch, const std::tuple<Gather<Fields, Maps>...>& reads,
         const Scatter<combine, Output, OutputMap>& write, PassOptions options = {},
         std::source_location where = std::source_location::current()) {
  const auto memory = scratch.start_pass();
  return run_pass(
      context, batches,
      [kernel, memory = memory.get()] ANSATZ_FUNCTION(
          const auto& batch, const auto& in, auto& out) { return kernel(batch, in, *memory, out); },
      reads, write, options, where);
}

} // namespace ansatz::core

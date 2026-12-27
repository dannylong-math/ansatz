// Changes of the size of a layout on several ranks, with all ways to share memory.
#include <boost/ut.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>

#include "pretended_nodes.hpp"
#include "recording_backend.hpp"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace {
int windows = 0;  // how often this rank took part in an allocation of shared memory
}

// The MPI library offers each function under a second name, so that programs can replace the first.
extern "C" int MPI_Win_allocate_shared(MPI_Aint size, int unit, MPI_Info info, MPI_Comm ranks,
                                       void* start, MPI_Win* window) {
  ++windows;
  return PMPI_Win_allocate_shared(size, unit, info, ranks, start, window);
}

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::Lifetime;
using core::LocalIndex;
using core::Sharing;

struct Setup {
  Sharing sharing;
  int nodes;
  [[nodiscard]] std::string name() const {
    return "sharing " + std::to_string(static_cast<int>(sharing)) + ", nodes " + std::to_string(nodes);
  }
};
constexpr std::array setups{Setup{Sharing::messages, 1},    Setup{Sharing::shared_copy, 1},
                            Setup{Sharing::shared_copy, 2}, Setup{Sharing::in_place, 1},
                            Setup{Sharing::in_place, 2}};

constexpr LocalIndex size_at_start = 5000;  // several pages, so that rounding adds little room

// Keeps the values that fit, and leaves 0 in the new entries.
constexpr auto keep = []<class T>(std::span<const T> from, std::span<T> to) {
  std::ranges::copy(from.first(std::min(from.size(), to.size())), to.begin());
};

// Two arrays that keep their values, and one that does not.
struct Fields {
  explicit Fields(const Setup& setup)
      : context{RecordingBackend(), PretendedNodes(setup.nodes)},
        layout(registry.create_layout({.owned = size_at_start, .ghost = 3}, {.sharing = setup.sharing})) {
    registry.allocate();
  }

  [[nodiscard]] int rank() const { return context.communication().rank(); }
  [[nodiscard]] int size() const { return context.communication().size(); }
  // How often this rank has obtained memory of its own or together with others.
  [[nodiscard]] std::size_t allocations() const {
    return context.backend().log->allocated.size() + static_cast<std::size_t>(windows);
  }

  void fill() {
    for (std::size_t i = 0; i < doubles.values().size(); ++i) { doubles.values()[i] = number(i); }
    for (std::size_t i = 0; i < floats.values().size(); ++i) {
      floats.values()[i] = static_cast<float>(-number(i));
    }
    std::ranges::fill(scratch.values(), -1.0);
  }

  // After fill() and a resize from `before` entries with `keep`.
  void expect_kept(LocalIndex before, const std::string& where) const {
    const auto owned = static_cast<std::size_t>(layout.shape().owned);
    const auto kept = std::min(owned, static_cast<std::size_t>(before));
    bool doubles_right = true;
    bool floats_right = true;
    for (std::size_t i = 0; i < doubles.values().size(); ++i) {
      const double want = i < kept ? number(i) : 0;
      doubles_right = doubles_right and doubles.values()[i] == want;
      floats_right = floats_right and floats.values()[i] == static_cast<float>(-want);
    }
    expect(doubles_right) << where;
    expect(floats_right) << where;
    expect(that % scratch.values().size() == owned + 3) << where;
  }

  [[nodiscard]] double number(std::size_t i) const {
    return static_cast<double>((i * 10) + static_cast<std::size_t>(rank()) + 1);
  }

  core::Context<RecordingBackend, PretendedNodes> context;
  core::MemoryRegistry<RecordingBackend, PretendedNodes> registry{context};
  core::Layout<RecordingBackend, PretendedNodes> layout;
  core::Array<double, RecordingBackend, PretendedNodes> doubles{layout.create_array<double>(Lifetime::persistent)};
  core::Array<float, RecordingBackend, PretendedNodes> floats{layout.create_array<float>(Lifetime::persistent)};
  core::Array<double, RecordingBackend, PretendedNodes> scratch{layout.create_array<double>(Lifetime::scratch)};
};

const suite<"resize on several ranks"> resize_ranks_suite = [] {
  tag("fn:ansatz::core::MemoryRegistry::resize") /
      "within the room to grow, every rank keeps its place and none allocates"_test = [](const Setup& setup) {
    Fields fields(setup);
    const std::size_t allocations = fields.allocations();
    const double* const work = fields.scratch.values().data();
    std::vector<const double*> places;
    LocalIndex before = size_at_start;
    for (const int step : {1, 2, 3, 4, 5, 6}) {
      places.push_back(fields.doubles.values().data());
      fields.fill();
      // Some ranks grow while others shrink, and one may lose all its entries.
      const bool grows = (fields.rank() + step) % 2 == 0;
      const LocalIndex now = grows ? size_at_start + (100 * step) : (6 - step) * 900;
      fields.registry.resize(fields.layout, {.owned = now, .ghost = 3}, keep);
      fields.expect_kept(before, setup.name() + ", step " + std::to_string(step));
      before = now;
    }
    expect(that % fields.allocations() == allocations) << setup.name();
    expect(fields.scratch.values().data() == work) << setup.name();
    // The array and the spare one take turns.
    for (std::size_t i = 2; i < places.size(); ++i) { expect(places[i] == places[i - 2]) << setup.name(); }
  } | setups;

  tag("fn:ansatz::core::MemoryRegistry::resize") /
      "if one rank outgrows its room, just those that share its memory allocate"_test = [](const Setup& setup) {
    Fields fields(setup);
    LocalIndex before = size_at_start;
    for (int large = 0; large < fields.size(); ++large) {
      const std::string where = setup.name() + ", rank " + std::to_string(large);
      const std::size_t allocations = fields.allocations();
      fields.fill();
      const bool grows = fields.rank() == large;
      const LocalIndex now = grows ? 5 * size_at_start : before - 100;
      fields.registry.resize(fields.layout, {.owned = now, .ghost = 3}, keep);
      fields.expect_kept(before, where);
      const bool shares = setup.sharing != Sharing::messages and (large - fields.rank()) % setup.nodes == 0;
      const std::size_t arrays = 5;  // with two spares
      expect(that % (fields.allocations() - allocations) == (grows or shares ? arrays : 0)) << where;

      // Now there is room again, also on the ranks that only took part.
      fields.fill();
      before = now + (now / 6);
      fields.registry.resize(fields.layout, {.owned = grows ? before : size_at_start, .ghost = 3}, keep);
      fields.expect_kept(now, where);
      if (not grows) { before = size_at_start; }
      expect(that % (fields.allocations() - allocations) == (grows or shares ? arrays : 0)) << where;
    }
  } | setups;

  // One rank may need new memory for it and another one not.
  tag("fn:ansatz::core::MemoryRegistry::resize") / "a transfer can move values between ranks"_test =
      [](const Setup& setup) {
    Fields fields(setup);
    const PretendedNodes& ranks = fields.context.communication();
    const int next = (fields.rank() + 1) % fields.size();
    const int previous = (fields.rank() + fields.size() - 1) % fields.size();
    // How many entries a rank has after some steps. They only move on by one rank in each.
    const auto entries = [&](int rank, int step) {
      return static_cast<LocalIndex>(10 + (3000 * ((rank + (fields.size() * step) - step) % fields.size())));
    };
    fields.registry.resize(fields.layout, {.owned = entries(fields.rank(), 0), .ghost = 3}, keep);
    fields.fill();
    for (int step = 1; step <= fields.size(); ++step) {
      const auto move_on = [&]<class T>(std::span<const T> from, std::span<T> to) {
        std::vector<core::comm::Neighbor<T>> messages{{next, from, {}}, {previous, {}, to}};
        if (next == previous) { messages = {{next, from, to}}; }
        ranks.start_exchange(messages).wait();
      };
      fields.registry.resize(fields.layout, {.owned = entries(fields.rank(), step), .ghost = 3}, move_on);
    }
    // Each value has gone round once.
    fields.expect_kept(entries(fields.rank(), 0), setup.name());
  } | setups;
};
}  // namespace

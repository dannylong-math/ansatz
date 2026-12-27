// Random programs in which entries move between ranks, appear and disappear. Each program runs with
// every way to share memory at once. All of them have to give the same bits, and the values of a
// serial program up to rounding.
#include <boost/ut.hpp>
#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../pretended_nodes.hpp"
#include "../ways_to_share.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::LocalIndex;
using core::backend::Serial;
using Random = std::minstd_rand;
using Values = std::vector<double>;  // of all entries on all ranks

LocalIndex draw(Random& random, LocalIndex from, LocalIndex to) {
  return from + static_cast<LocalIndex>(random() % static_cast<unsigned>(to - from + 1));
}
double draw_real(Random& random) { return static_cast<double>(draw(random, -1000, 1000)) / 3001.0; }

void pause(Random& random) {
  if (draw(random, 0, 3) == 0) {
    std::this_thread::sleep_for(std::chrono::microseconds(draw(random, 0, 300)));
  }
}

// How the entries of a periodic row are divided among the ranks: the first one of each rank, and the
// end of the last rank.
using Parts = std::vector<LocalIndex>;

std::size_t place(LocalIndex index) { return static_cast<std::size_t>(index); }
LocalIndex count(const Parts& parts, int rank) { return parts[place(rank) + 1] - parts[place(rank)]; }

// The entries before the first and behind the last one of a rank, in increasing order.
std::vector<LocalIndex> ghosts(const Parts& parts, int rank) {
  if (count(parts, rank) == 0) { return {}; }
  const LocalIndex all = parts.back();
  std::vector<LocalIndex> result{(parts[place(rank)] + all - 1) % all, parts[place(rank) + 1] % all};
  std::ranges::sort(result);
  return result;
}

std::vector<linalg::GhostNeighbor> neighbors(const Parts& parts, int here) {
  const auto is_owned = [&](LocalIndex entry, int rank) {
    return entry >= parts[place(rank)] and entry < parts[place(rank) + 1];
  };
  std::vector<linalg::GhostNeighbor> result;
  LocalIndex next = count(parts, here);
  for (int other = 0; other + 1 < std::ssize(parts); ++other) {
    linalg::GhostNeighbor neighbor{.rank = other, .send = {}, .receive = {.begin = next, .end = next}};
    for (const LocalIndex ghost : ghosts(parts, other)) {
      if (is_owned(ghost, here)) { neighbor.send.push_back(ghost - parts[place(here)]); }
    }
    for (const LocalIndex ghost : ghosts(parts, here)) { neighbor.receive.end += is_owned(ghost, other) ? 1 : 0; }
    next = neighbor.receive.end;
    result.push_back(neighbor);
  }
  return result;
}

// Where a cell finds its entry and the ones before and behind it.
struct Around {
  static constexpr int size = 3;
  const LocalIndex* places;
  LocalIndex operator()(LocalIndex cell, int i) const { return places[(3 * cell) + i]; }
};
struct Itself {
  static constexpr int size = 1;
  LocalIndex operator()(LocalIndex cell, int /*i*/) const { return cell; }
};

// Fields on a row of entries, of which each rank has a part that changes.
class Row {
 public:
  template <class T>
  using Vector = linalg::Vector<T, Serial, PretendedNodes>;

  Row(Parts parts, const core::LayoutOptions& options, int nodes)
      : context_(Serial(), PretendedNodes(nodes)), parts_(std::move(parts)),
        layout_(registry_.create_layout(shape(), options), neighbors(parts_, rank())) {
    registry_.allocate();
    find_places();
  }

  Vector<double>& u() { return u_; }
  Vector<float>& v() { return v_; }

  // Moves the entries to other ranks. Those behind the old end are new, and 0.
  void resize(const Parts& parts) {
    const Parts old = std::exchange(parts_, parts);
    const PretendedNodes& ranks = context_.communication();
    const auto move = [&]<class T>(std::span<const T> from, std::span<T> to) {
      // The entries that both a rank of the first parts and one of the second have.
      const auto overlap = [](auto values, const Parts& mine, int here, const Parts& others, int other) {
        const LocalIndex begin = std::max(mine[place(here)], others[place(other)]);
        const LocalIndex end = std::min(mine[place(here) + 1], others[place(other) + 1]);
        return begin < end ? values.subspan(place(begin - mine[place(here)]), place(end - begin))
                           : values.first(0);
      };
      std::vector<core::comm::Neighbor<T>> messages;
      messages.reserve(place(ranks.size()));
      for (int other = 0; other < ranks.size(); ++other) {
        messages.push_back({other, overlap(from, old, rank(), parts, other),
                            overlap(to, parts, rank(), old, other)});
      }
      ranks.start_exchange(messages).wait();
    };
    registry_.resize(layout_, shape(), move);
    layout_.replace_neighbors(neighbors(parts_, rank()));
    find_places();
  }

  // Sets each value of `out` to a combination of the values around it in `in`. Either a cell reads
  // these three, or it adds its own to three results.
  template <class In, class Out>
  void pass(const In& in, Out& out, const std::array<double, 3>& factors, bool writes_to_ghosts,
            const std::function<void()>& when_reading) const {
    using T = typename In::value_type;
    using S = typename Out::value_type;
    const Around around{around_.data()};
    const core::CellBatches<4> cells({.begin = 0, .end = count(parts_, rank())});
    out.zero();
    const auto run = [&](const auto& reads, const auto& writes, const auto& kernel) {
      expect(static_cast<bool>(core::run_pass(
          context_, cells,
          [&kernel, &when_reading](const auto& /*batch*/, const auto& values, auto& results) {
            when_reading();
            kernel(std::get<0>(values), results);
            return core::EvaluationError::none;
          },
          std::tuple{core::gather_from(in, reads)}, core::scatter_into<core::Combine::add>(out, writes))));
    };
    const auto times = [&](int i, const auto& value) {
      return core::Simd<S, 4>([&](int lane) {
        return static_cast<S>(factors[place(i)] * static_cast<double>(static_cast<T>(value[lane])));
      });
    };
    if (writes_to_ghosts) {
      run(Itself(), around, [&](const auto& values, auto& results) {
        for (int i = 0; i < 3; ++i) { results[2 - i] = times(i, values[0]); }
      });
    } else {
      run(around, Itself(), [&](const auto& values, auto& results) {
        results[0] = times(0, values[0]) + times(1, values[1]) + times(2, values[2]);
      });
    }
  }

 private:
  [[nodiscard]] int rank() const { return context_.communication().rank(); }
  [[nodiscard]] core::Shape shape() const {
    return {.owned = count(parts_, rank()), .ghost = static_cast<LocalIndex>(ghosts(parts_, rank()).size())};
  }

  void find_places() {
    const LocalIndex own = count(parts_, rank());
    const std::vector<LocalIndex> behind = ghosts(parts_, rank());
    const auto ghost = [&](LocalIndex entry) {
      return own + static_cast<LocalIndex>(std::ranges::distance(behind.begin(), std::ranges::find(behind, entry)));
    };
    const LocalIndex begin = parts_[place(rank())];
    const LocalIndex all = parts_.back();
    around_.clear();
    for (LocalIndex i = 0; i < own; ++i) {
      around_.push_back(i == 0 ? ghost((begin + all - 1) % all) : i - 1);
      around_.push_back(i);
      around_.push_back(i + 1 == own ? ghost((begin + own) % all) : i + 1);
    }
  }

  core::Context<Serial, PretendedNodes> context_;
  core::MemoryRegistry<Serial, PretendedNodes> registry_{context_};
  Parts parts_;
  linalg::Layout<Serial, PretendedNodes> layout_;
  Vector<double> u_{layout_.create_vector<double>(core::Lifetime::persistent)};
  Vector<float> v_{layout_.create_vector<float>(core::Lifetime::persistent)};
  std::vector<LocalIndex> around_;
};

// Other parts of the row. Some fit into the room that each rank has, and others do not.
Parts change(Parts parts, Random& random) {
  const auto size = static_cast<LocalIndex>(std::ssize(parts));
  switch (draw(random, 0, 5)) {
    case 0:  // any parts, with empty ones among them
      parts.back() = draw(random, 1, draw(random, 0, 1) == 0 ? 10 : 12000);
      for (LocalIndex i = 1; i + 1 < size; ++i) { parts[place(i)] = draw(random, 0, parts.back()); }
      std::ranges::sort(parts);
      return parts;
    case 1:  // one rank gets many new entries
      for (LocalIndex i = draw(random, 1, size - 1); i < size; ++i) { parts[place(i)] += 5000; }
      return parts;
    case 2:  // all have the same number, so the sizes of some stay as they are
      for (LocalIndex i = 0; i < size; ++i) { parts[place(i)] = 700 * i; }
      return parts;
    default:  // the borders move a little, as at an interface
      for (LocalIndex i = 1; i < size; ++i) {
        const LocalIndex end = i + 1 < size ? parts[place(i) + 1] : parts.back() + 20;
        parts[place(i)] = std::clamp(parts[place(i)] + draw(random, -20, 20), parts[place(i) - 1], end);
      }
      parts.back() = std::max(parts.back(), LocalIndex{1});
      return parts;
  }
}

Values serial_pass(const Values& in, const std::array<double, 3>& factors) {
  const std::size_t n = in.size();
  Values out(n);
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = factors[0] * in[(i + n - 1) % n] + factors[1] * in[i] + factors[2] * in[(i + 1) % n];
  }
  return out;
}

constexpr double tolerance = 1e-4;  // `v` is rounded to float

template <class V>
void compare(const V& got, const V& reference, const Values& want, LocalIndex begin, const std::string& where) {
  using Bits = std::conditional_t<sizeof(typename V::value_type) == 4, std::uint32_t, std::uint64_t>;
  const auto bits = [](auto value) { return std::bit_cast<Bits>(value); };
  expect(std::ranges::equal(got.owned_values(), reference.owned_values(), {}, bits, bits)) << where << "bits";
  double error = 0;
  std::size_t i = place(begin);
  for (const auto value : got.owned_values()) { error = std::max(error, std::abs(value - want[i++])); }
  expect(that % error < tolerance) << where;
}

const suite<"random resizes"> random_resizes_suite = [] {
  tag("fn:ansatz::core::MemoryRegistry::resize") / tag("fn:ansatz::linalg::Layout::replace_neighbors") /
      tag("slow") / "all ways to share memory give the same bits"_test = [](unsigned seed) {
    const PretendedNodes ranks(1);
    const int rank = ranks.rank();
    Random all(seed);
    Random own((100 * seed) + static_cast<unsigned>(rank) + 1);
    Parts parts(place(ranks.size()) + 1);
    std::iota(parts.begin(), parts.end(), 0);
    const int nodes = draw(all, 1, 3);
    std::array rows{Row(parts, sends_messages, 1), Row(parts, copies_with_barrier, nodes),
                    Row(parts, copies_with_counters, nodes), Row(parts, in_place_with_barrier, nodes),
                    Row(parts, in_place_with_counters, nodes)};
    Values u(place(parts.back()));
    Values v = u;
    for (int step = 0; step < 100; ++step) {
      const std::string where = "seed " + std::to_string(seed) + ", step " + std::to_string(step);
      const int what = draw(all, 0, 5);
      if (what <= 2) {
        parts = change(parts, all);
        u.resize(place(parts.back()));
        v.resize(place(parts.back()));
        for (Row& row : rows) {
          pause(own);
          row.resize(parts);
        }
      } else if (what == 3) {
        for (double& value : u) { value = draw_real(all); }
        for (Row& row : rows) {
          std::ranges::copy(std::span(u).subspan(place(parts[place(rank)]), place(count(parts, rank))),
                            row.u().owned_values().begin());
        }
      } else {
        std::array factors{draw_real(all), draw_real(all), draw_real(all)};
        const double sum = std::abs(factors[0]) + std::abs(factors[1]) + std::abs(factors[2]);
        for (double& factor : factors) { factor /= std::max(sum, 0.01); }  // so that no value grows
        const bool writes_to_ghosts = draw(all, 0, 1) == 0;
        const auto slow = [&] { if (draw(own, 0, 200) == 0) { pause(own); } };
        for (Row& row : rows) {
          if (what == 4) { row.pass(row.u(), row.v(), factors, writes_to_ghosts, slow); }
          else { row.pass(row.v(), row.u(), factors, writes_to_ghosts, slow); }
        }
        (what == 4 ? v : u) = serial_pass(what == 4 ? u : v, factors);
      }
      for (Row& row : rows) {
        compare(std::as_const(row.u()), std::as_const(rows[0].u()), u, parts[place(rank)], where);
        compare(std::as_const(row.v()), std::as_const(rows[0].v()), v, parts[place(rank)], where);
      }
    }
  } | std::array{1U, 2U, 3U, 4U};
};
}  // namespace

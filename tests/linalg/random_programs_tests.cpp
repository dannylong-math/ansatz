// Random programs with random delays, compared with a program that computes them on one rank.
//
// All ranks draw the same steps, but each pauses, waits for exchanges, and gets values to change
// them at places of its own. All numbers are whole, so sums do not depend on their order. Loops that
// the program does not wait for set new values.
#include <boost/ut.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/linalg/basis.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../ways_to_share.hpp"
#include "ring.hpp"
#include "ring_pass.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using Random = std::minstd_rand;
using Values = std::vector<double>;  // of all entries on all ranks

constexpr std::size_t count = std::size_t{Ring::entries} * Ring::components;

int draw(Random& random, int from, int to) {
  return from + static_cast<int>(random() % static_cast<unsigned>(to - from + 1));
}

// A pause of up to 0.3 ms, but not each time.
void pause(Random& random) {
  if (draw(random, 0, 3) == 0) {
    std::this_thread::sleep_for(std::chrono::microseconds(draw(random, 0, 300)));
  }
}

// Vectors on one ring, and what they should hold.
class Program {
 public:
  static constexpr int vectors = 4;

  Program(bool some_ranks_empty, const core::LayoutOptions& options, int nodes, Random& own)
      : ring_(some_ranks_empty, options, nodes), own_(own) {
    for (int k = 0; k < vectors; ++k) { create(); }
  }

  void do_step(Random& all) {
    pause(own_);
    act_alone();
    const auto a = static_cast<double>(draw(all, -2, 2));
    const auto b = static_cast<double>(draw(all, -2, 2));
    const std::size_t from = pick(all);
    const std::size_t to = (from + static_cast<std::size_t>(draw(all, 1, vectors - 1))) % vectors;
    const bool writes_at_once = draw(all, 0, 1) == 0;
    if (largest(want_[from]) > 1e9) { return write(from, all); }
    switch (draw(all, 0, 10)) {
      case 0: return write(to, all);
      case 1: return add(a, from, b, to);
      case 2:
      case 3:
      case 4: return pass(a, from, b, to, false);
      case 5: return pass(a, from, b, to, true);
      case 6: return refresh(from);
      case 7: return pass_from_basis(a, from, b, to);
      case 8: return check_dot(from, to);
      case 9:
        pass_alone(a, from, b);
        return writes_at_once ? write(from, all) : act_alone();
      default: return draw(all, 0, 3) == 0 ? resize(draw(all, 1, 3000)) : replace(from);
    }
  }

  void finish() {
    for (std::size_t k = 0; k < vectors; ++k) {
      wait(k);
      check(k, "at the end");
    }
  }

 private:
  using Exchange = decltype(std::declval<Ring::Vector<double>>().start_refresh_ghosts());

  static std::size_t pick(Random& random) {
    return static_cast<std::size_t>(draw(random, 0, vectors - 1));
  }
  static double largest(const Values& values) {
    return std::abs(*std::ranges::max_element(values, {}, [](double v) { return std::abs(v); }));
  }
  static Values neighbors(double a, const Values& in, double b) {
    Values out(count);
    for (std::size_t i = 0; i < count; ++i) {
      constexpr std::size_t next = Ring::components;
      out[i] = a * in[(i + count - next) % count] + b * in[(i + next) % count];
    }
    return out;
  }
  // The places of this rank's values among all.
  static std::vector<std::size_t> places(const std::vector<int>& entries) {
    std::vector<std::size_t> result;
    for (const int entry : entries) {
      for (int c = 0; c < Ring::components; ++c) {
        result.push_back(static_cast<std::size_t>((entry * Ring::components) + c));
      }
    }
    return result;
  }

  void create() {
    got_.push_back(std::make_unique<Ring::Vector<double>>(ring_.create_vector<double>()));
    want_.emplace_back(count);
    exchanges_.emplace_back();
  }

  // What no other rank takes part in.
  void act_alone() {
    const std::size_t k = pick(own_);
    switch (draw(own_, 0, 5)) {
      case 0: return wait(k);
      case 1:  // waits until the others have read it
        if (not exchanges_[k]) { (void)got_[k]->values(); }
        return;
      case 2: return check(k, "alone");
      default: return;
    }
  }

  void check(std::size_t k, const std::string& when) const {
    ring_.backend().wait();
    const auto owned = std::as_const(*got_[k]).owned_values();
    Values want;
    for (const std::size_t place : places(ring_.owned(ring_.rank()))) {
      want.push_back(want_[k][place]);
    }
    expect(std::ranges::equal(owned, want)) << "vector" << k << when;
  }

  void wait(std::size_t k) {
    std::optional<Exchange>& exchange = exchanges_[k];
    if (not exchange) { return; }
    exchange->wait();
    exchange.reset();
    const auto ghosts = std::as_const(*got_[k]).values().subspan(got_[k]->layout().shape().owned *
                                                                 std::size_t{Ring::components});
    Values want;
    for (const std::size_t place : places(ring_.ghosts(ring_.rank()))) {
      want.push_back(want_[k][place]);
    }
    expect(std::ranges::equal(ghosts, want)) << "ghosts of vector" << k;
  }

  void write(std::size_t k, Random& all) {
    wait(k);
    for (double& value : want_[k]) { value = draw(all, -100, 100); }
    Values numbers;
    for (const std::size_t place : places(ring_.owned(ring_.rank()))) {
      numbers.push_back(want_[k][place]);
    }
    // Nobody waits for this loop, so what comes next has to.
    ring_.backend().for_each(
        {.begin = 0, .end = static_cast<core::LocalIndex>(numbers.size())},
        [numbers, to = got_[k]->owned_values().data()](core::LocalIndex i) {
          to[i] = numbers[static_cast<std::size_t>(i)];
        });
  }

  void add(double a, std::size_t from, double b, std::size_t to) {
    wait(to);
    *got_[to] = a * *got_[from] + b * *got_[to];
    for (std::size_t i = 0; i < count; ++i) {
      want_[to][i] = a * want_[from][i] + b * want_[to][i];
    }
  }

  // Each rank chooses on its own, as it makes no difference to the others.
  core::PassOptions options() { return {.compute_while_waiting = draw(own_, 0, 2) != 0}; }

  // Either each entry reads its neighbors, or it writes to them.
  void pass(double a, std::size_t from, double b, std::size_t to, bool writes_to_ghosts) {
    wait(from);
    wait(to);
    const auto slow = [this] { pause(own_); };
    expect(static_cast<bool>(
        writes_to_ghosts ? cells_.add_to_neighbors(b, a, *got_[from], *got_[to], slow, options())
                         : cells_.combine_neighbors(a, b, *got_[from], *got_[to], slow, options())));
    want_[to] = neighbors(a, want_[from], b);
  }

  // Its end makes no ranks wait for each other.
  void pass_alone(double a, std::size_t from, double b) {
    wait(from);
    LocalResults results(ring_);
    expect(static_cast<bool>(
        cells_.combine_neighbors(a, b, *got_[from], results, [this] { pause(own_); }, options())));
    const Values all = neighbors(a, want_[from], b);
    Values want;
    for (const std::size_t place : places(ring_.owned(ring_.rank()))) { want.push_back(all[place]); }
    expect(results.numbers == want) << "results of vector" << from;
  }

  void pass_from_basis(double a, std::size_t from, double b, std::size_t to) {
    wait(to);
    basis_.set(1, 2, *got_[from]);
    expect(static_cast<bool>(
        cells_.combine_neighbors(a, b, basis_[1], *got_[to], [this] { pause(own_); }, options())));
    want_[to] = neighbors(2 * a, want_[from], 2 * b);
  }

  void refresh(std::size_t k) {
    wait(k);
    exchanges_[k].emplace(got_[k]->start_refresh_ghosts());
  }

  void check_dot(std::size_t j, std::size_t k) const {
    double want = 0;
    for (std::size_t i = 0; i < count; ++i) { want += want_[j][i] * want_[k][i]; }
    const double size = largest(want_[j]) * largest(want_[k]) * count;
    if (size > 1e15) { return; }  // the sum depends on the order
    expect(that % got_[j]->dot(*got_[k]) == want);
  }

  void resize(core::LocalIndex size) {
    for (std::size_t k = 0; k < vectors; ++k) { wait(k); }
    ring_.resize_and_back(size * (ring_.rank() + 1));
    for (Values& values : want_) { std::ranges::fill(values, 0.0); }
  }

  void replace(std::size_t k) {
    wait(k);
    *got_[k] = ring_.create_vector<double>();
    std::ranges::fill(want_[k], 0.0);
  }

  Ring ring_;
  Random& own_;
  RingCells cells_{ring_};
  std::vector<std::unique_ptr<Ring::Vector<double>>> got_;
  linalg::Basis<double, Ring::Backend, Ring::Mpi> basis_{ring_.layout().create_basis<double>(2)};
  std::vector<Values> want_;
  std::vector<std::optional<Exchange>> exchanges_;
};

const suite<"random programs"> stress_suite = [] {
  tag("fn:ansatz::linalg::Vector::start_reading") / tag("fn:ansatz::linalg::Vector::values") /
      tag("fn:ansatz::core::run_pass") / tag("slow") / "give the values of a serial program"_test =
      [](unsigned seed) {
        const auto rank = static_cast<unsigned>(PretendedNodes(1).rank());
        Random all(seed);
        Random own((100 * seed) + rank + 1);
        // Several groups of ranks that share memory, whose steps come in any order.
        // Some wait for each other with a barrier, and others with counters.
        const bool odd = seed % 2 == 1;
        Program a(false, odd ? in_place_with_counters : in_place_with_barrier, draw(all, 1, 2), own);
        Program b(true, odd ? in_place_with_barrier : in_place_with_counters, draw(all, 1, 3), own);
        Program c(draw(all, 0, 1) == 0, seed > 2 ? copies_with_barrier : copies_with_counters, 1, own);
        const std::array programs{&a, &b, &a, &b, &c};
        for (int step = 0; step < 400; ++step) {
          programs[static_cast<std::size_t>(draw(all, 0, 4))]->do_step(all);
        }
        a.finish();
        b.finish();
        c.finish();
      } |
      std::array{1U, 2U, 3U, 4U};
};
}  // namespace

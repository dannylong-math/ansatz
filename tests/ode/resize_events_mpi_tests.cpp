#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/block_basis.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "stepper_setup.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace nonlin = ansatz::nonlin;
namespace ode = ansatz::ode;
using Mpi = core::comm::Mpi;
using Vector = linalg::Vector<double, core::backend::Serial, Mpi>;

constexpr int entries = 12;  // on a periodic row
using Values = std::array<double, entries>;

// How the entries are divided among the ranks, each of which has some that follow each other.
constexpr int divisions = 4;
int owner(int division, int entry, int ranks) {
  switch (division) {
    case 0: return entry * ranks / entries;
    case 1: return 0;  // the other ranks have none
    case 2: return ranks - 1;
    default: return entry * ((ranks + 1) / 2) / entries * 2;  // none on every second rank
  }
}

// u' = a - u + 0.1 sin(t) k u b, where a and b are the values before and after u. The ranks can hand
// entries to each other between two steps.
class MovingRing {
 public:
  explicit MovingRing(ode::Method method, core::Sharing sharing = core::Sharing::messages)
      : sharing_(sharing), stepper({.end_time = 0.5, .time_step = 0.125, .method = method}, layout_) {
    newton_.add_linear_solver(gmres_);
    stepper
        .add_explicit_residual([this](double t, const Vector& state, Vector& u_dot) -> ode::EvaluationResult {
          state.refresh_ghosts();
          for (std::size_t i = 0; i < u_dot.owned_values().size(); ++i) {
            u_dot.owned_values()[i] += rate(t, state, i);
          }
          return core::ok();
        })
        .add_implicit_residual([this](double t, const Vector& state, const Vector& u_dot,
                                      Vector& out) -> ode::EvaluationResult {
          state.refresh_ghosts();
          for (std::size_t i = 0; i < out.owned_values().size(); ++i) {
            out.owned_values()[i] += u_dot.owned_values()[i] - rate(t, state, i);
          }
          return core::ok();
        })
        .add_jvp([this](double t, const Vector& state, const Vector&, const Vector& v,
                        const Vector& v_dot, Vector& out) -> ode::EvaluationResult {
          v.refresh_ghosts();
          for (std::size_t i = 0; i < out.owned_values().size(); ++i) {
            const auto [before, here, after] = around(state, i);
            const auto [d_before, d_here, d_after] = around(v, i);
            out.owned_values()[i] += v_dot.owned_values()[i] - d_before + d_here -
                                     0.1 * std::sin(t) * k_.owned_values()[i] * (d_here * after + here * d_after);
          }
          return core::ok();
        })
        .add_preconditioner(diagonal_, Never(), Never())
        .add_nonlinear_solver(newton_);
    registry_.connect(gmres_);
    registry_.connect(newton_);
    registry_.connect(stepper);
    registry_.allocate();
    for (std::size_t i = 0; i < u.owned_values().size(); ++i) {
      u.owned_values()[i] = 1 + 0.1 * (first_ + static_cast<double>(i));
      k_.owned_values()[i] = std::cos(first_ + static_cast<double>(i));
    }
  }

  // Divides the entries in another way, and hands the values of each vector to their new owners.
  void divide(int division) {
    const int old_first = first_;
    set_division(division);
    registry_.resize(layout_, shape(), [&]<class T>(std::span<const T> from, std::span<T> to) {
      std::array<T, entries> all{};
      std::ranges::copy(from, all.begin() + old_first);
      context_.communication().sum(all);
      std::ranges::copy(std::span(all).subspan(static_cast<std::size_t>(first_), to.size()), to.begin());
    });
    layout_.replace_neighbors(neighbors());
  }

  // The state of all ranks.
  [[nodiscard]] Values all_values() const {
    Values all{};
    std::ranges::copy(u.owned_values(), all.begin() + first_);
    context_.communication().sum(all);
    return all;
  }
  [[nodiscard]] int rank() const { return context_.communication().rank(); }
  [[nodiscard]] int size() const { return context_.communication().size(); }

 private:
  struct Never {
    static bool is_due(const ode::StepStatistics&) { return false; }
  };
  // The inverse for each entry alone, in a vector that no resize converts. Each function needs all ranks.
  struct Diagonal {
    ode::EvaluationResult update_state(double, const Vector& state, const Vector&) {
      state.refresh_ghosts();
      for (double& value : slopes.owned_values()) { value = 1; }
      return core::ok();
    }
    ode::EvaluationResult update_shift(double new_shift) {
      shift = new_shift;
      expect(slopes.norm() > 0.0) << "after update_state";
      return core::ok();
    }
    ode::EvaluationResult apply(const Vector& r, Vector& z) const {
      for (std::size_t i = 0; i < z.owned_values().size(); ++i) {
        z.owned_values()[i] = r.owned_values()[i] / (shift + slopes.owned_values()[i]);
      }
      return core::ok();
    }
    Vector slopes;
    double shift = 0;
  };

  linalg::Layout<core::backend::Serial, Mpi> create_layout() {
    set_division(0);
    return linalg::Layout(registry_.create_layout(shape(), {.sharing = sharing_}), neighbors());
  }
  void set_division(int division) {
    std::vector<int> owned;
    for (int entry = 0; entry < entries; ++entry) {
      if (owner(division, entry, size()) == rank()) { owned.push_back(entry); }
    }
    division_ = division;
    first_ = owned.empty() ? 0 : owned.front();
    count_ = static_cast<int>(owned.size());
  }
  // The entries before the first and after the last one of a rank, sorted, and so by their owner.
  [[nodiscard]] std::vector<int> ghosts(int rank) const {
    std::vector<int> owned;
    for (int entry = 0; entry < entries; ++entry) {
      if (owner(division_, entry, size()) == rank) { owned.push_back(entry); }
    }
    if (owned.empty()) { return {}; }
    std::vector<int> result{(owned.front() + entries - 1) % entries, (owned.back() + 1) % entries};
    std::ranges::sort(result);
    return result;
  }
  [[nodiscard]] core::Shape shape() const {
    return {.owned = static_cast<core::LocalIndex>(count_),
            .ghost = static_cast<core::LocalIndex>(ghosts(rank()).size())};
  }
  [[nodiscard]] std::vector<linalg::GhostNeighbor> neighbors() const {
    std::vector<linalg::GhostNeighbor> result;
    core::LocalIndex next = shape().owned;
    for (int other = 0; other < size(); ++other) {
      linalg::GhostNeighbor neighbor{.rank = other, .send = {}, .receive = {.begin = next, .end = next}};
      for (const int ghost : ghosts(other)) {
        if (owner(division_, ghost, size()) == rank()) {
          neighbor.send.push_back(static_cast<core::LocalIndex>(ghost - first_));
        }
      }
      for (const int ghost : ghosts(rank())) {
        next += owner(division_, ghost, size()) == other ? 1 : 0;
      }
      neighbor.receive.end = next;
      result.push_back(std::move(neighbor));
    }
    return result;
  }

  // An own value with those of the entries before and after it.
  [[nodiscard]] std::array<double, 3> around(const Vector& vector, std::size_t i) const {
    const auto value = [&](int entry) {
      const int inside = (entry + entries) % entries;
      if (inside >= first_ and inside < first_ + count_) {
        return vector.values()[static_cast<std::size_t>(inside - first_)];
      }
      const std::vector<int> outside = ghosts(rank());
      const auto place = std::ranges::find(outside, inside) - outside.begin();
      return vector.values()[static_cast<std::size_t>(count_ + place)];
    };
    const int entry = first_ + static_cast<int>(i);
    return {value(entry - 1), value(entry), value(entry + 1)};
  }
  [[nodiscard]] double rate(double t, const Vector& state, std::size_t i) const {
    const auto [before, here, after] = around(state, i);
    return before - here + (0.1 * std::sin(t) * k_.owned_values()[i] * here * after);
  }

  int division_ = 0;
  int first_ = 0;  // the first entry of this rank, and how many it has
  int count_ = 0;
  core::Context<core::backend::Serial, Mpi> context_{core::backend::Serial(), Mpi()};
  core::MemoryRegistry<core::backend::Serial, Mpi> registry_{context_};
  core::Sharing sharing_;
  linalg::Layout<core::backend::Serial, Mpi> layout_ = create_layout();
  Vector k_ = layout_.create_vector<double>(core::Lifetime::persistent);  // unknown to the event
  Diagonal diagonal_{.slopes = layout_.create_vector<double>(core::Lifetime::scratch)};

 public:
  Vector u = layout_.create_vector<double>(core::Lifetime::persistent);
  ode::TimeStepper<Vector> stepper;

 private:
  using Slab = linalg::BlockVector<Vector>;
  linalg::Gmres<Slab> gmres_{{.start_from_zero = true}, stepper.slab_layout()};
  nonlin::NewtonSolver<Slab> newton_{{}, stepper.slab_layout()};
};

const std::vector methods{ode::Method::ssprk3, ode::Method::backward_euler, ode::Method::radau_slab};

const suite<"resize events on several ranks"> resize_events_mpi_suite = [] {
  tag("fn:ansatz::ode::TimeStepper::add_resize_event") /
      "ranks can hand unknowns to each other between two steps"_test = [](ode::Method method) {
    MovingRing fixed(method);
    expect(static_cast<bool>(fixed.stepper.solve(fixed.u))) << fatal;
    const Values want = fixed.all_values();

    for (const core::Sharing sharing : {core::Sharing::messages, core::Sharing::in_place}) {
      MovingRing moving(method, sharing);
      int events = 0;
      moving.stepper.add_resize_event([&](double, Vector&) -> ode::EvaluationResult {
        moving.divide(++events % divisions);
        return core::ok();
      }, core::Always());
      expect(static_cast<bool>(moving.stepper.solve(moving.u))) << fatal;
      expect(that % events == 5) << "at the start and after each of 4 steps";
      const Values got = moving.all_values();
      for (std::size_t i = 0; i < want.size(); ++i) {
        if (method == ode::Method::ssprk3) {
          expect(that % got.at(i) == want.at(i)) << "the same bits, i=" << i;
        } else {  // the solvers add up numbers in another order
          constexpr double tolerance = 1e-7;
          expect(approx(got.at(i), want.at(i), tolerance)) << "i=" << i;
        }
      }
      const std::size_t updates = method == ode::Method::ssprk3 ? 0 : 4;
      expect(that % moving.stepper.statistics().state_updates == updates) << "in each step";
    }
  } | methods;

  tag("fn:ansatz::ode::TimeStepper::add_resize_event") /
      "all ranks see a failure of an event on one of them"_test = [](ode::Method method) {
    const int last_rank = Mpi().size() - 1;
    for (const int bad_rank : {0, last_rank}) {
      MovingRing ring(method);
      int later = 0;
      ring.stepper
          .add_resize_event([&](double t, Vector&) -> ode::EvaluationResult {
            ring.divide(1);  // on all ranks, also if one of them has failed
            if (t < 0.25 or ring.rank() != bad_rank) { return core::ok(); }
            return core::recoverable(core::EvaluationError::invalid_state, "no mesh");
          }, core::Always())
          .add_resize_event([&](double, Vector&) -> ode::EvaluationResult {
            ++later;
            ring.divide(2);
            return core::ok();
          }, core::Always());
      const FailedRun failed = failed_run(ring.stepper, ring.u);
      const std::string expected =
          ring.rank() == bad_rank ? "no mesh" : "rank " + std::to_string(bad_rank);
      expect(failed.message.contains(expected)) << failed.message;
      expect(not failed.is_fatal);
      expect(that % ring.stepper.statistics().step == 2U);
      expect(that % later == 2) << "not after the failure, on no rank";
    }
  } | methods;
};
}  // namespace

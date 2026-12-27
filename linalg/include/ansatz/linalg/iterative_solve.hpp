/// @file
/// What the iterative solvers of linear systems have in common: when a solve ends, and with which
/// error.
#pragma once

#include <ansatz/core/agree_on_failure.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/monitors.hpp>
#include <ansatz/core/ranks_in_step.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/linear_solver.hpp>

#include <array>
#include <cmath>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

namespace ansatz::linalg::detail {

// How the iterations between two computed residuals ended.
struct CycleEnd {
  // Why the method cannot continue, as the end of a sentence that starts with its name. Empty if it
  // can. If the cycle made progress, another one is tried nevertheless, unless this is final.
  std::string_view obstacle;
  bool is_final = false;
  // Whether the limit of the iterations came too early to expect progress.
  bool is_cut_short = false;
};

// A solve that runs in cycles. Each one iterates with an estimate of the residual, then the
// residual is computed from the new solution. Only that decides whether the system is solved.
//
// All ranks do the same with the same numbers.
template <core::DistributedVector V>
class IterativeSolve {
public:
  using layout_type = typename V::layout_type;
  using Evaluation = core::Result<void, core::EvaluationError>;

  // The name of the method is for messages.
  IterativeSolve(std::string_view name, int max_iterations, const layout_type& layout)
      : name_(name), max_iterations_(max_iterations), layout_(layout) {}

  // Runs cycles until the residual is within the tolerance, or until that is hopeless.
  //
  // - `start()` returns the norm of the residual of x.
  // - `cycle(norm)` iterates, starting with this residual, and returns a `CycleEnd`.
  // - `finish()` sets `next` to the new solution, and returns the norm of its residual, which is
  //   where the next cycle starts.
  //
  // They return a `core::Result` with a `LinearSolveError`. x changes only to a solution with a
  // smaller residual.
  template <class Start, class Cycle, class Finish>
  core::Result<void, LinearSolveError> run(V& x, const V& next, double tolerance, Start start,
                                           Cycle cycle, Finish finish) {
    if (!(tolerance >= 0)) core::fatal("the tolerance of " + name_ + " has to be 0 or positive");
    statistics = {};
    const core::Result<double, LinearSolveError> first = start();
    if (!first) return core::Failure(first.error());
    double norm = first.value();
    statistics.initial_residual_norm = norm;
    statistics.residual_norm = norm;
    monitors.notify(statistics);

    while (norm > tolerance) {
      const core::Result<CycleEnd, LinearSolveError> ended = cycle(norm);
      statistics.residual_norm = norm; // that of x, which has not changed yet
      if (!ended) return core::Failure(ended.error());
      const core::Result<double, LinearSolveError> next_norm = finish();
      if (!next_norm) return core::Failure(next_norm.error());

      // Less than this in a whole cycle would take forever. It may also be only rounding.
      constexpr double least_progress = 1e-3;
      const bool has_progress = next_norm.value() < (1 - least_progress) * norm;
      if (next_norm.value() < norm) {
        x = next;
        norm = next_norm.value();
        statistics.residual_norm = norm;
      }
      if (norm <= tolerance) break;
      const CycleEnd& end = ended.value();
      const bool is_out_of_iterations = statistics.step == max_iterations_;
      if (!end.obstacle.empty() && (end.is_final || !has_progress)) {
        return failure(LinearSolveError::breakdown, end.obstacle, tolerance);
      }
      if (!has_progress && !(is_out_of_iterations && end.is_cut_short)) {
        return failure(LinearSolveError::stagnation, "makes no progress", tolerance);
      }
      if (is_out_of_iterations) {
        return failure(LinearSolveError::max_iterations, "used all iterations", tolerance);
      }
      ++statistics.restarts;
    }
    return core::ok();
  }

  // Counts an iteration, after which the norm of the residual should be this one.
  void finish_step(double norm) {
    ++statistics.step;
    statistics.residual_norm = norm;
    monitors.notify(statistics);
  }

  // Replaces each number by its sum over all ranks, with one message.
  void sum_over_ranks(std::span<double> numbers) const {
    const auto& communication = layout_.context().communication();
    core::detail::check_in_step(communication, core::detail::Step::sum);
    communication.sum(numbers);
  }

  // The norm of a residual, with the sum of its squares on this rank, and whether this rank could
  // compute it. The norm is finite.
  core::Result<double, LinearSolveError> norm_of_residual(double squares,
                                                          Evaluation evaluated) const {
    std::array numbers{squares, evaluated ? 0.0 : 1.0};
    sum_over_ranks(numbers);
    if (numbers[1] > 0) return failed(std::move(evaluated));
    if (!std::isfinite(numbers[0])) return not_finite();
    return std::sqrt(numbers[0]);
  }

  // Tells all ranks why an operator failed on one of them, with what happened on this rank.
  core::Failure<LinearSolveError> failed(Evaluation evaluated) const {
    auto agreed = core::agree_on_failure(layout_.context(), std::move(evaluated));
    return std::move(agreed)
        .transform_error([](core::EvaluationError /*error*/) {
          return LinearSolveError::evaluation_failed;
        })
        .error();
  }

  // Says that the numbers became useless.
  core::Failure<LinearSolveError> not_finite() const {
    return core::recoverable(LinearSolveError::breakdown,
                             "a vector in " + name_ + " has a norm that is not finite");
  }

  LinearSolveStatistics statistics;               // of the last solve
  core::Monitors<LinearSolveStatistics> monitors; // told about each iteration

private:
  // Says why the tolerance was not reached.
  core::Failure<LinearSolveError> failure(LinearSolveError error, std::string_view reason,
                                          double tolerance) const {
    std::ostringstream message;
    message << name_ << ' ' << reason << ": after " << statistics.step
            << " iterations, the norm of the residual is " << statistics.residual_norm
            << ", and the tolerance " << tolerance;
    return core::recoverable(error, message.str());
  }

  std::string name_;
  int max_iterations_;
  layout_type layout_;
};

} // namespace ansatz::linalg::detail

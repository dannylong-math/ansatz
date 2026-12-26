#include <boost/ut.hpp>
#include <ansatz/core/agree_on_failure.hpp>
#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/core/sum_over_ranks.hpp>
#include <ansatz/linalg/basis.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../child_process.hpp"
#include "ring.hpp"

#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::Combine;
using core::EvaluationError;
using Status = core::Result<void, EvaluationError>;
using Action = std::function<void()>;

struct Itself {
  static constexpr int size = 1;
  core::LocalIndex operator()(core::LocalIndex cell, int /*i*/) const { return cell; }
};

struct Array {
  std::vector<double> numbers;
  std::span<double> values() { return numbers; }
  std::span<const double> values() const { return numbers; }
};

// Fails if a value is negative.
template <class Input, class Output>
Status copy(const auto& context, const Input& u, Output& out, core::LocalIndex cells) {
  return core::run_pass(
      context, core::CellBatches<4>({0, cells}),
      [](const auto& /*batch*/, const auto& in, auto& local) {
        local = std::get<0>(in);
        return core::any_of(local[0] < 0) ? EvaluationError::invalid_state : EvaluationError::none;
      },
      std::tuple{core::gather_from(u, Itself())}, core::scatter_into<Combine::add>(out, Itself()));
}

// What an action reports, if it ends with a fatal error.
std::string error_of(const Action& action) {
  try {
    action();
  } catch (const core::FatalError& error) {
    return std::string(error.message());
  }
  return "no error";
}

const suite<"ranks in step"> ranks_in_step_suite = [] {
  const Ring ring(false);
  const auto& context = ring.layout().context();
  auto u = ring.create_vector<double>();
  auto out = ring.create_vector<double>();
  const bool is_first = ring.rank() == 0;
  const auto pass = [&] { return copy(context, u, out, 1); };

  tag("fn:ansatz::core::run_pass") / "an early return on one rank ends the run"_test = [&] {
    if (not has_assertions) {
      expect(true);
      return;
    }
    const auto two_passes = [&]() -> Status {
      if (auto first = pass(); not first) { return first; }
      return pass();
    };
    u.values()[0] = is_first ? -1 : 1;
    const std::string error = error_of([&] {
      const Status result = two_passes();
      (void)core::sum_over_ranks(context, out.local_norm(), core::local_count(not result));
    });
    const std::string here = is_first ? "a sum over all ranks" : "a pass over cells";
    expect(that % error == "the ranks went separate ways: this one starts " + here +
                               ", and another one something else");
  };

  tag("fn:ansatz::core::run_pass") / tag("fn:ansatz::core::sum_over_ranks") /
      tag("fn:ansatz::core::start_sum_over_ranks") / tag("fn:ansatz::core::agree_on_failure") /
      tag("fn:ansatz::linalg::Vector::start_refresh_ghosts") /
      tag("fn:ansatz::linalg::Vector::start_combine_ghosts") /
      tag("fn:ansatz::linalg::Vector::weighted_max_norm") /
      "whatever one rank does alone ends the run"_test = [&] {
    if (not has_assertions) {
      expect(true);
      return;
    }
    u.values()[0] = 1;
    const std::vector<Action> steps{
        [&] { pass().ignore(); },
        [&] { (void)u.norm(); },
        [&] { (void)core::start_sum_over_ranks(context, u.local_norm()).wait(); },
        [&] { core::agree_on_failure(context, Status(core::ok())).ignore(); },
        [&] { u.refresh_ghosts(); },
        [&] { u.combine_ghosts(Combine::add); },
        [&] { (void)u.weighted_max_norm(u); },
        [&] {
          core::MemoryRegistry registry(context);
          const ansatz::linalg::Layout other(registry.create_layout({.owned = 1}), {});
        },
        [&] {
          core::MemoryRegistry registry(context);
          (void)registry.create_layout({.owned = 1}, {.sharing = core::Sharing::shared_copy});
        },
    };
    const std::size_t count = steps.size();
    for (std::size_t i = 0; i < count; ++i) {
      for (std::size_t j = 0; j < count; ++j) {
        const std::string error = error_of(steps[is_first ? i : j]);
        expect(error.starts_with(i == j ? "no error" : "the ranks went separate ways"))
            << "steps" << i << "and" << j << error;
      }
    }
  };

  tag("fn:ansatz::linalg::Basis::multi_dot") / "a product with a basis is a sum over all ranks"_test =
      [&] {
        if (not has_assertions) {
          expect(true);
          return;
        }
        ansatz::core::MemoryRegistry registry(context);
        const ansatz::linalg::Layout layout(registry.create_layout({.owned = 1}));
        const auto basis = layout.create_basis<double>(1);
        const auto x = layout.create_vector<double>(ansatz::core::Lifetime::scratch);
        registry.allocate();
        double product = 0;
        const std::string error = error_of([&] {
          if (is_first) {
            basis.multi_dot(x, std::span(&product, 1));
          } else {
            pass().ignore();
          }
        });
        expect(error.starts_with("the ranks went separate ways")) << error;
      };

  // Such a pass sends no messages, so no other rank waits for it.
  tag("fn:ansatz::core::run_pass") / "one rank may run a pass on its own arrays alone"_test = [&] {
    const Array in{{1, 2, 3}};
    Array result{{0, 0, 0}};
    if (is_first) { expect(static_cast<bool>(copy(context, in, result, 3))); }
    expect(that % result.numbers == (is_first ? in.numbers : std::vector<double>(3)));
  };
};
}  // namespace

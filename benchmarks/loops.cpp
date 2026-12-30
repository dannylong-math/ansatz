// Loops on alpaka next to the loops of ansatz itself. Each rank runs its own, all at the same time.
//
// alpaka uses one thread here, so it cannot be faster. This shows what it costs to start a loop.
#include "cell_pass.hpp"
#include "commit.hpp"
#include "program.hpp"

#include <ansatz/core/alpaka.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/index.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace {
namespace benchmarks = ansatz::benchmarks;
namespace core = ansatz::core;
using benchmarks::Amount;
using core::LocalIndex;
using Serial = core::backend::Serial;
using Alpaka = core::backend::Alpaka<>;
// Loops run in a thread of alpaka, and the program waits for each of them.
using AlpakaThread = core::backend::Alpaka<alpaka::queueKind::NonBlocking>;

struct Variants {
  std::vector<benchmarks::Variant> adding;
  std::vector<benchmarks::Variant> products;
};

template <class Backend>
void add_variants(Variants& variants, const std::string& name, const Backend& backend,
                  std::vector<double>& x, std::vector<double>& y, double& result) {
  const core::IndexRange range{0, static_cast<LocalIndex>(x.size())};
  const double* const from = x.data();
  double* const to = y.data();
  variants.adding.push_back({name, [=, &backend] {
                               backend.for_each(range, [=](LocalIndex i) { to[i] += 1e-9 * from[i]; });
                               backend.wait();
                               benchmarks::keep(to);
                             }});
  variants.products.push_back({name, [=, &backend, &result] {
                                 result = backend.reduce(range, 0.0, std::plus(), [=](LocalIndex i) {
                                   return from[i] * from[i];
                                 });
                                 benchmarks::keep(&result);
                               }});
}

void measure_loops(benchmarks::Program& program, int size) {
  const Serial serial;
  const Alpaka alpaka;
  const AlpakaThread thread;
  std::vector<double> x(static_cast<std::size_t>(size), 2.0);
  std::vector<double> y(x.size());
  std::array<double, 3> results{};
  Variants variants;
  add_variants(variants, "serial", serial, x, y, results[0]);
  add_variants(variants, "alpaka", alpaka, x, y, results[1]);
  add_variants(variants, "alpaka in a thread", thread, x, y, results[2]);
  program.measure({.benchmark = "loop", .situation = "y += a x", .size = size}, variants.adding);
  program.measure({.benchmark = "loop", .situation = "sum of squares", .size = size}, variants.products);
  program.expect(std::ranges::all_of(results, [&](double sum) { return sum == 4.0 * size; }),
                 "a sum of squares");
}

template <int Order>
void measure_passes(benchmarks::Program& program) {
  const core::Context<Serial> serial;
  const core::Context<Alpaka> alpaka;
  std::vector sizes{8, 16, 32};
  if (program.arguments.amount == Amount::check) sizes = {4};
  if (program.arguments.amount == Amount::little) sizes = {8, 16};
  for (const int nodes : sizes) {
    benchmarks::CellPass<Order, Serial, core::comm::Single> on_serial(serial, nodes, {});
    benchmarks::CellPass<Order, Alpaka, core::comm::Single> on_alpaka(alpaka, nodes, {});
    constexpr auto first = benchmarks::First::none;
    program.measure({.benchmark = "pass",
                     .situation = "each rank alone",
                     .order = Order,
                     .size = nodes * nodes * nodes},
                    {{.name = "serial", .run = [&] { on_serial.step(first); }},
                     {.name = "alpaka", .run = [&] { on_alpaka.step(first); }}});
    if (program.arguments.amount == Amount::check) { // otherwise one of them ran more often
      program.expect(std::ranges::equal(on_serial.values(), on_alpaka.values()), "a pass on alpaka");
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  return benchmarks::run_program(argc, argv, benchmark_commit, [](benchmarks::Program& program) {
    std::vector sizes{1, 64, 4096, 1 << 18};
    if (program.arguments.amount == Amount::check) sizes = {1, 64};
    for (const int size : sizes) measure_loops(program, size);
    measure_passes<1>(program);
    measure_passes<2>(program);
    measure_passes<4>(program);
  });
}

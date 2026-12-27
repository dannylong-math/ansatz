// Vectors whose values are still being computed by a loop on alpaka when the host needs them.
#include <boost/ut.hpp>
#include <ansatz/core/alpaka.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../held_alpaka.hpp"

#include <algorithm>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::LocalIndex;

using Early = core::backend::Alpaka<alpaka::queueKind::NonBlocking>;
using Backends = std::tuple<Early, HeldAlpaka>;

constexpr LocalIndex size = 1000;

// A periodic row of entries on one process, with a ghost in front of the first and behind the last.
template <class B>
struct Row {
  core::Context<B> context{B()};
  core::MemoryRegistry<B> registry{context};
  linalg::Layout<B> layout{registry.create_layout({.owned = size, .ghost = 2}),
                           {{.rank = 0, .send = {size - 1, 0}, .receive = {size, size + 2}}}};
  linalg::Vector<double, B> v = layout.template create_vector<double>(core::Lifetime::persistent);

  Row() { registry.allocate(); }

  // Starts to set all values, those of ghosts included, to 1, 2, ..., and does not wait.
  void start_to_count() {
    context.backend().for_each({.begin = 0, .end = size + 2},
                               [x = v.values().data()](LocalIndex i) { x[i] = i + 1; });
  }
};

const suite<"ghosts on alpaka"> alpaka_ghosts_suite = [] {
  tag("fn:ansatz::linalg::Vector::start_refresh_ghosts") /
      "owners send what earlier loops compute"_test = []<class B>() {
    Row<B> row;
    row.start_to_count();
    row.v.refresh_ghosts();
    expect(that % row.v.values()[size] == 1000.0);
    expect(that % row.v.values()[size + 1] == 1.0);
  } | Backends{};

  tag("fn:ansatz::linalg::Vector::start_combine_ghosts") /
      "owners get what earlier loops add to ghosts"_test = []<class B>() {
    Row<B> row;
    row.start_to_count();
    row.v.combine_ghosts(core::Combine::add);
    expect(that % row.v.values()[0] == 1.0 + 1002.0);
    expect(that % row.v.values()[size - 1] == 1000.0 + 1001.0);
    expect(that % row.v.values()[size] == 0.0);
  } | Backends{};

  tag("fn:ansatz::linalg::Vector::reset_ghosts") /
      "earlier loops still read the old ghost values"_test = []<class B>() {
    Row<B> row;
    row.start_to_count();
    double sum = 0;
    row.context.backend().for_each({.begin = size, .end = size + 2},
                                   [x = std::as_const(row.v).values().data(), to = &sum](
                                       LocalIndex i) { *to += x[i]; });
    row.v.reset_ghosts(core::Combine::add);
    row.context.backend().wait();
    expect(that % sum == 2003.0);
    expect(that % row.v.values()[size] == 0.0);
  } | Backends{};

  tag("fn:ansatz::core::MemoryRegistry::resize") /
      "a transfer gets what earlier loops compute"_test = []<class B>() {
    // The second size fits into the memory that the first one left.
    Row<B> row;
    for (const LocalIndex new_size : {3 * size, 2 * size}) {
      row.context.backend().for_each({.begin = 0, .end = size},
                                     [x = row.v.values().data()](LocalIndex i) { x[i] = i; });
      row.registry.resize(row.layout, {.owned = new_size, .ghost = 2},
                          []<class T>(std::span<const T> from, std::span<T> to) {
                            std::ranges::copy(from.first(size), to.begin());
                          });
      expect(that % row.v.values()[size - 1] == size - 1.0) << new_size;
      expect(that % row.v.values()[size] == 0.0) << new_size;
    }
  } | Backends{};

  tag("fn:ansatz::core::MemoryRegistry::resize") /
      "a transfer can start loops without waiting for them"_test = []<class B>() {
    Row<B> row;
    row.v.values()[size - 1] = 7;
    for (const LocalIndex new_size : {3 * size, 2 * size}) {
      row.registry.resize(row.layout, {.owned = new_size, .ghost = 2},
                          [&]<class T>(std::span<const T> from, std::span<T> to) {
                            row.context.backend().copy(from.data(), size, to.data());
                          });
      expect(that % row.v.values()[size - 1] == 7.0) << new_size;
    }
  } | Backends{};

  tag("fn:ansatz::core::MemoryRegistry::resize") /
      "earlier loops still read the values of a scratch vector"_test = []<class B>() {
    Row<B> row;
    auto scratch = row.layout.template create_vector<double>(core::Lifetime::scratch);
    std::ranges::fill(scratch.values(), 1.0);
    double sum = 0;
    row.context.backend().for_each({.begin = 0, .end = size},
                                   [x = scratch.values().data(), to = &sum](LocalIndex i) {
                                     *to += x[i];
                                   });
    row.registry.resize(row.layout, {.owned = 3 * size, .ghost = 2},
                        []<class T>(std::span<const T> /*from*/, std::span<T> /*to*/) {});
    row.context.backend().wait();
    expect(that % sum == 1000.0);
  } | Backends{};
};
}  // namespace

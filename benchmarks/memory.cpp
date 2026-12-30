// What it costs to allocate fields, to change their size, and to write to memory for the first time.
#include "../tests/ways_to_share.hpp"
#include "commit.hpp"
#include "program.hpp"

#include <ansatz/core/backend.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>

#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace benchmarks = ansatz::benchmarks;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
using benchmarks::Amount;
using core::backend::Serial;
using core::comm::Mpi;
using Context = core::Context<Serial, Mpi>;
using Space = mesh::FunctionSpace<3, mesh::ContinuousNodes<1>, 5>;

const std::vector<std::pair<std::string, core::LayoutOptions>> ways{
    {"messages", sends_messages},
    {"shared_copy barrier", copies_with_barrier},
    {"shared_copy counters", copies_with_counters},
    {"in_place barrier", in_place_with_barrier},
    {"in_place counters", in_place_with_counters}};

// Keeps the values that exist before and after a change of the size.
constexpr auto keep_values = []<class T>(std::span<const T> from, std::span<T> to) {
  std::ranges::copy(from.first(std::min(from.size(), to.size())), to.begin());
};

// Three fields, of which two are converted when the size changes.
class Fields {
public:
  Fields(const Context& context, core::Shape shape, std::vector<core::GhostNeighbor> neighbors,
         const core::LayoutOptions& options)
      : shape_(shape), neighbors_(std::move(neighbors)), registry_(context),
        layout_(registry_.create_layout(shape, options), neighbors_),
        u_(layout_.create_vector<double>(core::Lifetime::persistent)),
        old_(layout_.create_vector<double>(core::Lifetime::persistent)),
        change_(layout_.create_vector<double>(core::Lifetime::scratch)) {
    registry_.allocate();
  }

  void resize(core::LocalIndex owned) {
    registry_.resize(layout_, {.owned = owned, .ghost = shape_.ghost, .components = shape_.components},
                     keep_values);
  }

  // Loses a tenth of the entries and gets them again, all within the room to grow.
  void resize_and_back() {
    resize(shape_.owned - shape_.owned / 10);
    resize(shape_.owned);
  }

  void replace_neighbors() { layout_.replace_neighbors(neighbors_); }
  void exchange() { u_.refresh_ghosts(); }
  void fill(double value) { std::ranges::fill(u_.owned_values(), value); }

  // Whether the first half of the own values, which never get lost, are this number.
  [[nodiscard]] bool keeps(double value) const {
    const auto owned = std::as_const(u_).owned_values();
    return std::ranges::count(owned.first(owned.size() / 2), value) == std::ssize(owned) / 2;
  }

  // Whether all values of other ranks are this number.
  [[nodiscard]] bool receives(double value) const {
    const auto ghosts = std::as_const(u_).values().subspan(u_.owned_values().size());
    return std::ranges::count(ghosts, value) == std::ssize(ghosts);
  }

private:
  core::Shape shape_;
  std::vector<core::GhostNeighbor> neighbors_;
  core::MemoryRegistry<Serial, Mpi> registry_;
  linalg::Layout<Serial, Mpi> layout_;
  linalg::Vector<double, Serial, Mpi> u_;
  linalg::Vector<double, Serial, Mpi> old_;
  linalg::Vector<double, Serial, Mpi> change_;
};

void measure_fields(benchmarks::Program& program, const Context& context, int nodes) {
  mesh::CartesianBox<3> box{.cells = {}, .ranks = benchmarks::arrange(program.ranks.size())};
  for (std::size_t d = 0; d < 3; ++d) box.cells[d] = nodes * box.ranks[d];
  const mesh::CartesianMesh<3> cells(program.ranks, box);
  const Space space(cells);
  const core::Shape shape = space.shape();
  const core::Shape half{.owned = shape.owned / 2, .components = shape.components};

  std::vector<std::unique_ptr<Fields>> fields;
  for (const auto& [name, options] : ways) {
    fields.push_back(std::make_unique<Fields>(context, shape, space.ghost_neighbors(), options));
    fields.back()->fill(1);
  }
  // Measures the same work for each way to share.
  const auto measure = [&](const std::string& benchmark, const std::string& situation,
                           const auto& work, int runs) {
    std::vector<benchmarks::Variant> variants;
    for (std::size_t i = 0; i < ways.size(); ++i) {
      variants.push_back({ways[i].first, [&work, &way = ways[i].second, &field = *fields[i]] {
                            work(field, way);
                          }});
    }
    program.measure({.benchmark = benchmark,
                     .situation = situation,
                     .order = 1,
                     .size = nodes * nodes * nodes},
                    variants, runs);
  };

  measure("allocate", "three fields; and free them", [&](Fields&, const core::LayoutOptions& way) {
    const Fields fresh(context, shape, space.ghost_neighbors(), way);
  }, 1);
  measure("allocate", "half the size; then grow; and free them",
          [&](Fields&, const core::LayoutOptions& way) {
            Fields fresh(context, half, {}, way);
            fresh.resize(shape.owned);
          }, 1);
  measure("exchange", "one field", [](Fields& field, const auto&) { field.exchange(); }, 1);
  measure("resize", "within the room to grow",
          [](Fields& field, const auto&) { field.resize_and_back(); }, 2);
  measure("resize", "within the room to grow; then new neighbors and an exchange",
          [](Fields& field, const auto&) {
            field.resize_and_back();
            field.replace_neighbors();
            field.exchange();
          }, 2);
  for (std::size_t i = 0; i < ways.size(); ++i) {
    program.expect(fields[i]->keeps(1), ways[i].first + " lost values in a change of the size");
    fields[i]->fill(2);
    fields[i]->exchange();
    program.expect(fields[i]->receives(2), ways[i].first + " lost values in an exchange");
  }
}

// Memory straight from the operating system, which finds a place for each page at the first write.
class Pages {
public:
  Pages(std::size_t bytes, bool shared) : bytes_(bytes) {
    const int kind = (shared ? MAP_SHARED : MAP_PRIVATE) | MAP_ANONYMOUS;
    memory_ = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, kind, -1, 0);
    if (memory_ == MAP_FAILED) core::fatal("the operating system gives no memory");
  }
  Pages(const Pages&) = delete;
  Pages& operator=(const Pages&) = delete;
  ~Pages() { munmap(memory_, bytes_); }

  void write() {
    std::ranges::fill(std::span(static_cast<double*>(memory_), bytes_ / sizeof(double)), 1.0);
    benchmarks::keep(memory_);
  }

private:
  std::size_t bytes_;
  void* memory_;
};

void measure_first_touch(benchmarks::Program& program, int nodes) {
  const long count = 5L * nodes * nodes * nodes;
  const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(double);
  std::array pages{std::make_unique<Pages>(bytes, false), std::make_unique<Pages>(bytes, true)};
  std::vector<benchmarks::Variant> variants;
  for (const bool shared : {false, true}) {
    const std::string kind = shared ? "shared memory" : "own memory";
    variants.push_back({kind + " / first time", [bytes, shared] { Pages(bytes, shared).write(); }});
    variants.push_back({kind + " / again", [&own = *pages[shared ? 1 : 0]] { own.write(); }});
  }
  program.measure({.benchmark = "write", .situation = "one field", .size = nodes * nodes * nodes},
                  variants);
}

} // namespace

int main(int argc, char** argv) {
  return benchmarks::run_program(argc, argv, benchmark_commit, [](benchmarks::Program& program) {
    const Context context(Serial(), program.ranks);
    // What one decision that all ranks take together costs, to compare the others with.
    std::array<int, 1> number{};
    program.measure({.benchmark = "decide", .situation = "one number", .size = 1},
                    {{.name = "maximum over all ranks", .run = [&] { program.ranks.max(number); }}});
    std::vector sizes{8, 32, 64};
    if (program.arguments.amount == Amount::check) sizes = {4};
    if (program.arguments.amount == Amount::little) sizes = {8, 32};
    if (program.arguments.amount == Amount::large) sizes.push_back(100);
    for (const int nodes : sizes) {
      measure_fields(program, context, nodes);
      measure_first_touch(program, nodes);
    }
  });
}

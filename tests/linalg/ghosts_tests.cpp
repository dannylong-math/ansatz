#include <boost/ut.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../allocation_counter.hpp"
#include "../child_process.hpp"
#include "../recording_communication.hpp"

#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using linalg::GhostNeighbor;

// Entries 0 and 1 are owned, 2 to 4 are ghosts.
constexpr core::Shape shape{.owned = 2, .ghost = 3, .components = 2};

// What a layout with these neighbors on rank 0 of 4 says is wrong, or nothing.
std::string complaint(const std::vector<GhostNeighbor>& neighbors) {
  const core::Context context{core::backend::Serial(), RecordingCommunication(4)};
  core::MemoryRegistry registry(context);
  try {
    const linalg::Layout layout(registry.create_layout(shape), neighbors);
  } catch (const core::FatalError& error) {
    return error.what();
  }
  return "";
}

const suite<"ghosts"> ghosts_suite = [] {
  tag("fn:ansatz::linalg::Layout") / "accepts ghosts that each have one source"_test = [] {
    expect(that % complaint({{.rank = 0, .send = {1, 0, 1}, .receive = {.begin = 2, .end = 5}}}) ==
           ""sv);
  };

  tag("fn:ansatz::linalg::Layout") / "refuses neighbors that cannot be right"_test = [] {
    struct Case {
      GhostNeighbor neighbor;
      std::string_view message;
    };
    const std::vector<Case> cases{
        {.neighbor = {.rank = 4, .send = {0}, .receive = {.begin = 2, .end = 5}},
         .message = "there is no rank 4"},
        {.neighbor = {.rank = -1, .send = {0}, .receive = {.begin = 2, .end = 5}},
         .message = "there is no rank -1"},
        {.neighbor = {.rank = 0, .send = {0, 2}, .receive = {.begin = 2, .end = 5}},
         .message = "entry 2 is sent to rank 0, but this rank owns only 2"},
        {.neighbor = {.rank = 0, .send = {-1}, .receive = {.begin = 2, .end = 5}},
         .message = "entry -1 is sent"},
        {.neighbor = {.rank = 0, .send = {0}, .receive = {.begin = 1, .end = 5}},
         .message = "ghost entries"},
        {.neighbor = {.rank = 0, .send = {0}, .receive = {.begin = 2, .end = 4}},
         .message = "ghost entries"},
        {.neighbor = {.rank = 0, .send = {0}, .receive = {.begin = 2, .end = 6}},
         .message = "ghost entries"},
    };
    for (const auto& [neighbor, message] : cases) {
      expect(complaint({neighbor}).contains(message)) << message << " in " << complaint({neighbor});
    }
    expect(complaint({}).contains("ghost entries"));
    expect(complaint({{.rank = 1, .send = {}, .receive = {.begin = 2, .end = 4}},
                      {.rank = 2, .send = {}, .receive = {.begin = 3, .end = 5}}})
               .contains("ghost entries"))
        << "3 comes from both";
    expect(complaint({{.rank = 1, .send = {}, .receive = {.begin = 2, .end = 5}},
                      {.rank = 2, .send = {}, .receive = {.begin = 3, .end = 5}}})
               .contains("ghost entries"))
        << "all come from rank 1 already";
    expect(complaint({{.rank = 1, .send = {}, .receive = {.begin = 2, .end = 5}},
                      {.rank = 2, .send = {}, .receive = {.begin = 5, .end = 4}}})
               .contains("ghost entries"))
        << "less than nothing";
    expect(complaint({{.rank = 0, .send = {0}, .receive = {.begin = 2, .end = 4}},
                      {.rank = 0, .send = {1}, .receive = {.begin = 4, .end = 5}}})
               .contains("rank 0 is listed twice"));
  };

  // A single periodic entry is the ghost on both of its sides.
  tag("fn:ansatz::linalg::Vector::combine_ghosts") /
      "one process exchanges with itself across a periodic border"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(
        registry.create_layout({.owned = 1, .ghost = 2}),
        {{.rank = 0, .send = {0, 0}, .receive = {.begin = 1, .end = 3}}});
    auto v = layout.create_vector<double>(core::Lifetime::scratch);
    registry.allocate();
    v.values()[0] = 5.0;
    v.refresh_ghosts();
    expect(that % v.values()[1] == 5.0);
    expect(that % v.values()[2] == 5.0);
    v.values()[2] = 20.0;
    v.combine_ghosts(core::Combine::add);
    expect(that % v.values()[0] == 30.0);
    expect(that % v.values()[1] == 0.0);
    expect(that % v.values()[2] == 0.0);
  };

  tag("fn:ansatz::linalg::Vector::refresh_ghosts") /
      "ghosts of a layout without neighbors are caught"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout with_ghosts(registry.create_layout({.owned = 1, .ghost = 1}));
    auto v = with_ghosts.create_vector<double>(core::Lifetime::scratch);
    const linalg::Layout without_ghosts(registry.create_layout({.owned = 1}));
    auto w = without_ghosts.create_vector<double>(core::Lifetime::scratch);
    registry.allocate();
    expect(throws<core::FatalError>([&] { v.refresh_ghosts(); }));
    expect(throws<core::FatalError>([&] { v.combine_ghosts(core::Combine::add); }));
    expect(nothrow([&] { w.refresh_ghosts(); }));
    expect(that % count_allocations([&] { w.refresh_ghosts(); }) == 0) << "there is nothing to do";
    expect(nothrow([&] { w.combine_ghosts(core::Combine::add); }));
  };

  tag("fn:ansatz::linalg::Vector::refresh_ghosts") /
      tag("fn:ansatz::linalg::Layout::replace_neighbors") /
      "neighbors from before a change of the size are caught until they are replaced"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const core::Layout sizes = registry.create_layout({.owned = 2, .ghost = 1});
    const linalg::Layout layout(
        sizes, {{.rank = 0, .send = {0}, .receive = {.begin = 2, .end = 3}}});
    auto v = layout.create_vector<double>(core::Lifetime::scratch);
    const auto nothing_to_convert = []<class T>(std::span<const T>, std::span<T>) {};
    registry.allocate();
    expect(nothrow([&] { v.refresh_ghosts(); }));
    registry.resize(sizes, {.owned = 3, .ghost = 1}, nothing_to_convert);
    expect(throws<core::FatalError>([&] { v.refresh_ghosts(); })) << "another owned entry";
    registry.resize(sizes, {.owned = 2, .ghost = 2}, nothing_to_convert);
    expect(throws<core::FatalError>([&] { v.refresh_ghosts(); })) << "another ghost entry";
    // Other ranks may have changed, so all have to agree that the neighbors are out of date.
    registry.resize(sizes, {.owned = 2, .ghost = 1}, nothing_to_convert);
    expect(throws<core::FatalError>([&] { v.refresh_ghosts(); })) << "the same size";
    expect(throws<core::FatalError>([&] { v.combine_ghosts(core::Combine::add); }));
    // The vector was created before, and refers to the same layout.
    layout.replace_neighbors({{.rank = 0, .send = {1}, .receive = {.begin = 2, .end = 3}}});
    v.values()[1] = 7;
    v.refresh_ghosts();
    expect(that % v.values()[2] == 7.0);
    expect(throws<core::FatalError>([&] { layout.replace_neighbors({}); })) << "a ghost from nowhere";
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / tag("fn:ansatz::linalg::Layout::replace_neighbors") /
      "clients can replace the neighbors for those after them"_test = [] {
    struct Mesh {
      const linalg::Layout<>* layout;
      void create_storage(core::MemoryRegistry<>& /*registry*/) {}
      void after_resize() const {
        layout->replace_neighbors({{.rank = 0, .send = {2}, .receive = {.begin = 3, .end = 4}}});
      }
    };
    struct User {
      linalg::Vector<double>* v;
      void create_storage(core::MemoryRegistry<>& /*registry*/) {}
      void after_resize() const {
        v->owned_values().back() = 7;
        v->refresh_ghosts();
      }
    };
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 2, .ghost = 1}),
                                {{.rank = 0, .send = {0}, .receive = {.begin = 2, .end = 3}}});
    auto v = layout.create_vector<double>(core::Lifetime::scratch);
    Mesh mesh{&layout};
    User user{&v};
    registry.connect(mesh);
    registry.connect(user);
    registry.allocate();
    registry.resize(layout, {.owned = 3, .ghost = 1}, []<class T>(std::span<const T>, std::span<T>) {});
    expect(that % v.values().back() == 7.0) << "the ghost";
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "a resize during an exchange is caught"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 1, .ghost = 1}),
                                {{.rank = 0, .send = {0}, .receive = {.begin = 1, .end = 2}}});
    const linalg::Layout other(registry.create_layout({.owned = 1}));
    auto v = layout.create_vector<double>(core::Lifetime::persistent);
    registry.allocate();
    const auto keep = []<class T>(std::span<const T> from, std::span<T> to) { to[0] = from[0]; };
    v.values()[0] = 1;
    v.values()[1] = 10;
    auto exchange = v.start_combine_ghosts(core::Combine::add);
    expect(throws<core::FatalError>([&] { registry.resize(layout, {.owned = 2, .ghost = 1}, keep); }));
    expect(nothrow([&] { registry.resize(other, {.owned = 2}, keep); })) << "without a part in it";
    exchange.wait();
    expect(that % v.values()[0] == 11.0) << "nothing was lost";
    expect(nothrow([&] { registry.resize(layout, {.owned = 2, .ghost = 1}, keep); }));
    expect(that % v.values()[0] == 11.0);
  };

  tag("fn:ansatz::linalg::Vector::start_refresh_ghosts") /
      "a second exchange of the same vector is caught"_test = [] {
    expect_asserts("a vector can only be in one exchange of ghost values at a time", [] {
      const core::Context context;
      core::MemoryRegistry registry(context);
      const linalg::Layout layout(registry.create_layout({.owned = 1}));
      auto v = layout.create_vector<double>(core::Lifetime::scratch);
      registry.allocate();
      const auto first = v.start_refresh_ghosts();
      const auto moved = std::move(v);
      moved.refresh_ghosts();
    });
  };
};
}  // namespace

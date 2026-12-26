#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../recording_communication.hpp"

#include <string>
#include <string_view>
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
};
}  // namespace

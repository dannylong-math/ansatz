#include <boost/ut.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/error.hpp>

#include "communication_checks.hpp"

#include <array>
#include <span>
#include <string_view>
#include <vector>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
using Neighbor = core::comm::Neighbor<double>;

// The numbers of a deferred reduction have to outlive the call.
static_assert(core::comm::Numbers<std::vector<double>&>);
static_assert(core::comm::Numbers<std::span<double>>);
static_assert(not core::comm::Numbers<std::vector<double>>);
static_assert(not core::comm::Numbers<std::span<const double>>);

const suite<"communication in one process"> communication_suite = [] {
  check_communication(core::comm::Single());

  tag("fn:ansatz::core::comm::Single::start_exchange") /
      "a neighbor that does not exist is a fatal error"_test = [] {
    const std::array neighbors{Neighbor{.rank = 1, .send = {}, .receive = {}}};
    try {
      core::comm::Single::start_exchange(neighbors).wait();
      expect(false) << "nothing was thrown";
    } catch (const core::FatalError& error) {
      expect(that % error.message() == "there is no rank 1 in a run of size 1"sv);
    }
  };

  tag("fn:ansatz::core::comm::Single::start_exchange") /
      "a message of another length than expected is a fatal error"_test = [] {
    const std::array sent{1.0, 2.0};
    std::array<double, 3> received{};
    const std::array neighbors{Neighbor{.rank = 0, .send = sent, .receive = received}};
    try {
      core::comm::Single::start_exchange(neighbors).wait();
      expect(false) << "nothing was thrown";
    } catch (const core::FatalError& error) {
      expect(that % error.message() == "rank 0 sent 16 bytes instead of 24"sv);
    }
  };
};
}  // namespace

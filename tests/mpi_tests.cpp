#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/mpi.hpp>

#include "communication_checks.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <span>
#include <thread>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using Neighbor = core::comm::Neighbor<double>;

static_assert(core::Communication<core::comm::Mpi>);

const suite<"communication with MPI"> mpi_suite = [] {
  const core::comm::Mpi communication;
  check_communication(communication);

  tag("fn:ansatz::core::comm::Mpi") / "all objects belong to the same run"_test = [&] {
    const core::comm::Mpi other;
    expect(that % other.rank() == communication.rank());
    expect(that % other.size() == communication.size());
  };

  tag("fn:ansatz::core::comm::Mpi::sum") / "refuses more numbers than MPI can count"_test = [&] {
    double number = 0;
    const std::span numbers(&number, std::size_t{1} << 31U);  // never read
    expect(throws<core::FatalError>([&] { communication.sum(numbers); }));
    expect(that % number == 0.0);
  };

  // A message to itself that is fine comes first. Its receive must not be left waiting.
  tag("fn:ansatz::core::comm::Mpi::start_exchange") /
      "starts nothing if it refuses one of the messages"_test = [&] {
    double number = 0;
    const std::span<double> one(&number, 1);
    const std::span<double> too_long(&number, std::size_t{1} << 31U);  // never read
    const int rank = communication.rank();
    const std::array refused{
        Neighbor{.rank = rank, .send = too_long, .receive = one},
        Neighbor{.rank = rank, .send = one, .receive = too_long},
        Neighbor{.rank = -2, .send = one, .receive = one},  // Open MPI ignores it
        Neighbor{.rank = communication.size(), .send = one, .receive = one},
    };
    for (const auto& neighbor : refused) {
      const std::array neighbors{Neighbor{.rank = rank, .send = one, .receive = one}, neighbor};
      expect(throws<core::FatalError>([&] { (void)communication.start_exchange(neighbors); }))
          << "rank=" << neighbor.rank;
    }
  };

  tag("fn:ansatz::core::comm::Mpi::Pending") / "waits when it is dropped"_test = [&] {
    const int last = communication.size() - 1;
    std::vector<double> sent(100'000, 1.5);
    std::vector<double> received(sent.size());
    std::vector<Neighbor> neighbors;
    if (communication.rank() == last) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));  // the others have to wait
      for (int other = 0; other < last; ++other) {
        neighbors.push_back({.rank = other, .send = sent, .receive = {}});
      }
    } else {
      neighbors.push_back({.rank = last, .send = {}, .receive = received});
    }
    { const auto pending = communication.start_exchange(neighbors); }
    if (communication.rank() != last) { expect(received == sent); }

    std::array sum{1};
    { const auto pending = communication.start_sum(sum); }
    expect(that % sum[0] == communication.size());
  };

  tag("fn:ansatz::core::comm::Mpi::start_exchange") /
      "does not receive messages of the application"_test = [&] {
    const int rank = communication.rank();
    const double theirs = -1;
    MPI_Request request = MPI_REQUEST_NULL;
    MPI_Isend(&theirs, 1, MPI_DOUBLE, rank, 0, MPI_COMM_WORLD, &request);

    const std::array ours{0.5 + rank};
    std::array received{0.0};
    const std::array neighbors{Neighbor{.rank = rank, .send = ours, .receive = received}};
    communication.start_exchange(neighbors).wait();
    expect(that % received[0] == ours[0]);

    double application = 0;
    MPI_Recv(&application, 1, MPI_DOUBLE, rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Wait(&request, MPI_STATUS_IGNORE);
    expect(that % application == theirs);
  };
};
}  // namespace

#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/mpi.hpp>

#include "communication_checks.hpp"

#include <cstddef>
#include <span>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;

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
};
}  // namespace

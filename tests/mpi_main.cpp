// The main of the test executables that run on several MPI ranks.
#include "runner.hpp"

#include <ansatz/core/backend.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/mpi.hpp>

int main(int argc, const char** argv) {
  namespace core = ansatz::core;
  // Keeps MPI running until all tests are done, and ends all ranks after an uncaught error.
  const core::Context context{core::backend::Serial(), core::comm::Mpi()};
  return boost::ut::cfg<boost::ut::override>.run_all(argc, argv);
}

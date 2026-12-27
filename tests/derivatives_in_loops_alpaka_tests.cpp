#include <boost/ut.hpp>
#include <ansatz/core/alpaka.hpp>

#include "derivative_loops.hpp"
#include "derivative_loops_in_programs.hpp"

namespace {
using namespace boost::ut;
using ansatz::core::backend::Alpaka;

// The second kind of queue runs the loop on another thread than the one that started it.
const suite<"derivatives in alpaka loops"> derivatives_in_alpaka_loops_suite = [] {
  derivative_loops::add_derivative_loop_tests<Alpaka<>, Alpaka<alpaka::queueKind::NonBlocking>>();
  add_program_tests<Alpaka<>, Alpaka<alpaka::queueKind::NonBlocking>>();
};
}  // namespace

// Compiled for the machine that builds it, see derivatives_native_tests.cpp.
#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>

#include "derivative_loops.hpp"

namespace {
using namespace boost::ut;

const suite<"derivatives in loops, native"> derivatives_in_loops_native_suite = [] {
  derivative_loops::add_derivative_loop_tests<ansatz::core::backend::Serial>();
};
}  // namespace

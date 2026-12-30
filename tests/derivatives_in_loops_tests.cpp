#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>

#include "backend_checks.hpp"
#include "derivative_loops.hpp"

namespace {
using namespace boost::ut;

const suite<"derivatives in loops"> derivatives_in_loops_suite = [] {
  derivative_loops::add_derivative_loop_tests<ansatz::core::backend::Serial, Backward>();
};
}  // namespace

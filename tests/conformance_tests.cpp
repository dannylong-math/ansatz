// Which type is meant to satisfy which concept, over all namespaces.
//
// A change to either side that breaks a pair fails to compile here, and not first in a program
// that uses them together. Add a line for each new pair. What a concept cannot express is
// checked by functions like check_vector, in the tests of the type.

#include <boost/ut.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/vector.hpp>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;

static_assert(core::Vector<linalg::Vector<double>>);
static_assert(core::Vector<linalg::Vector<float>>);
static_assert(core::DistributedVector<linalg::Vector<double>>);
static_assert(core::DistributedVector<linalg::Vector<float>>);

const suite<"conformance"> conformance_suite = [] {
  "every type satisfies its concepts"_test = [] { expect(true) << "or this does not compile"; };
};
}  // namespace

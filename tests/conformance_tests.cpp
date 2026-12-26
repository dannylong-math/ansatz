// Which type is meant to satisfy which concept, over all namespaces.
//
// A change to either side that breaks a pair fails to compile here, and not first in a program
// that uses them together. Add a line for each new pair. What a concept cannot express is
// checked by functions like check_vector, in the tests of the type.

#include <boost/ut.hpp>
#include <ansatz/core/communication.hpp>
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

// Reductions over several ranks do not exist yet. Until then, a vector in such a run must not
// have those of a single rank.
struct SeveralRanks : core::comm::Single {};
using Distributed = linalg::Vector<double, core::backend::Serial, SeveralRanks>;
template <class V>
concept HasDot = requires(const V& x) { x.dot(x); };
template <class V>
concept HasNorm = requires(const V& x) { x.norm(); };
template <class V>
concept HasWrmsNorm = requires(const V& x) { x.wrms_norm(x); };
template <class V>
concept HasWeightedMaxNorm = requires(const V& x) { x.weighted_max_norm(x); };
static_assert(core::Communication<SeveralRanks>);
static_assert(not HasDot<Distributed>);
static_assert(not HasNorm<Distributed>);
static_assert(not HasWrmsNorm<Distributed>);
static_assert(not HasWeightedMaxNorm<Distributed>);

const suite<"conformance"> conformance_suite = [] {
  "every type satisfies its concepts"_test = [] { expect(true) << "or this does not compile"; };
};
}  // namespace

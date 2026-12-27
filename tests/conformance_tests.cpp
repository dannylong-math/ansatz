// Which type is meant to satisfy which concept, over all namespaces.
//
// A change to either side that breaks a pair fails to compile here, and not first in a program
// that uses them together. Add a line for each new pair. What a concept cannot express is
// checked by functions like check_vector, in the tests of the type.

#include <boost/ut.hpp>
#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/concepts.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/eos/concepts.hpp>
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/nasa_7.hpp>
#include <ansatz/eos/nasa_9.hpp>
#include <ansatz/eos/peng_robinson.hpp>
#include <ansatz/eos/van_der_waals.hpp>
#include <ansatz/linalg/block_basis.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/phys/concepts.hpp>
#include <ansatz/phys/fluid.hpp>
#include <ansatz/phys/pure_fluid.hpp>

namespace {
using namespace boost::ut;
namespace chem = ansatz::chem;
namespace core = ansatz::core;
namespace eos = ansatz::eos;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace phys = ansatz::phys;

static_assert(core::Vector<linalg::Vector<double>>);
static_assert(core::Vector<linalg::Vector<float>>);
static_assert(core::DistributedVector<linalg::Vector<double>>);
static_assert(core::DistributedVector<linalg::Vector<float>>);
static_assert(core::DistributedVector<linalg::BlockVector<linalg::Vector<double>>>);
static_assert(core::DistributedVector<linalg::BlockVector<linalg::Vector<float>>>);
static_assert(linalg::KrylovVector<linalg::Vector<double>, float>);
static_assert(linalg::KrylovVector<linalg::BlockVector<linalg::Vector<double>>, double>);
static_assert(linalg::KrylovVector<linalg::BlockVector<linalg::Vector<double>>, float>);
static_assert(linalg::KrylovVector<linalg::BlockVector<linalg::Vector<float>>, float>);

static_assert(core::SmallVector<linalg::SmallVector<double, 3>>);
static_assert(core::SmallVector<linalg::SmallVector<float, 1>>);
static_assert(core::SmallVector<linalg::SmallVector<core::Simd<double, 4>, 3>>);
static_assert(core::SmallVector<linalg::SmallVector<core::Simd<float, 8>, 3>>);
static_assert(core::NumberArray<linalg::SmallVector<double, 3>>);
static_assert(core::NumberArray<linalg::SmallVector<core::Simd<float, 8>, 3>>);
static_assert(core::NumberMatrix<linalg::SmallMatrix<double, 3, 2>>);
static_assert(core::NumberMatrix<linalg::SmallMatrix<core::Simd<float, 8>, 3, 2>>);

static_assert(eos::IdealModel<eos::ConstantHeatCapacity<1>>);
static_assert(eos::IdealModel<eos::ConstantHeatCapacity<3>>);
static_assert(eos::IdealModel<eos::Nasa7<1>>);
static_assert(eos::IdealModel<eos::Nasa7<3>>);
static_assert(eos::IdealModel<eos::Nasa9<1, 2>>);
static_assert(eos::IdealModel<eos::Nasa9<3, 3>>);
static_assert(eos::HelmholtzModel<eos::VanDerWaals<2>>);
static_assert(eos::HelmholtzModel<eos::PengRobinson<2>>);

static_assert(chem::RateModel<chem::Arrhenius>);
static_assert(chem::ThermoModel<eos::EquationOfState<eos::ConstantHeatCapacity<1>>>);
static_assert(chem::ThermoModel<eos::EquationOfState<eos::Nasa7<3>, eos::PengRobinson<3>>>);

static_assert(phys::FunctionSpace<mesh::FunctionSpace<1, mesh::ContinuousNodes<1>>>);
static_assert(phys::FunctionSpace<mesh::FunctionSpace<3, mesh::ContinuousNodes<4>, 5>>);

static_assert(phys::Fluid<phys::PureFluid<eos::ConstantHeatCapacity<1>, eos::NoResidual<1>>>);
static_assert(phys::Fluid<phys::PureFluid<eos::Nasa7<1>, eos::PengRobinson<1>>,
                          core::Simd<float, 8>>);

const suite<"conformance"> conformance_suite = [] {
  "every type satisfies its concepts"_test = [] { expect(true) << "or this does not compile"; };
};
}  // namespace

#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/equation.hpp>
#include <ansatz/chem/mechanism.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <boost/ut.hpp>
#include <cstddef>
#include <limits>
#include <tuple>

#include "hydrogen.hpp"

namespace {
using namespace boost::ut;
namespace chem = ansatz::chem;
namespace core = ansatz::core;
using ansatz::linalg::SmallVector;
using chem::M;

const auto [A2, A, B] = chem::species<3>();

// Efficiencies only make sense for a reaction with M.
template <chem::Equation equation>
constexpr bool takes_efficiencies =
    requires(chem::Arrhenius rate) { chem::reaction<equation>(rate, {{B, 2}}); };
static_assert(takes_efficiencies<A2 + M <=> 2 * A + M>);
static_assert(not takes_efficiencies<A2 <=> 2 * A>);

// (+M) is for rate constants with a limit at low and one at high pressure.
template <chem::Equation equation>
constexpr bool can_react = requires(chem::Arrhenius rate) { chem::reaction<equation>(rate); };
static_assert(can_react<A2 + M <=> 2 * A + M> and can_react<A2 <=> 2 * A>);
static_assert(not can_react<A2 (+M) <=> 2 * A (+M)>);
static_assert(not takes_efficiencies<A2 (+M) <=> 2 * A (+M)>);

// Kernels copy reactions, so those without M do not hold efficiencies.
template <chem::Equation equation>
constexpr std::size_t size = sizeof(chem::reaction<equation>(chem::Arrhenius({.A = 1})));
static_assert(size<A2 <=> 2 * A> <= sizeof(chem::Arrhenius) + sizeof(double));
static_assert(size<A2 + M <=> 2 * A + M> >= sizeof(chem::Arrhenius) + 3 * sizeof(double));

static_assert(decltype(hydrogen::mechanism())::species_count == 7);
static_assert(decltype(hydrogen::mechanism())::reaction_count == 8);

const suite<"mechanism"> mechanism_suite = [] {
  tag("fn:ansatz::chem::Reaction::third_body_concentration") /
      "species count as M by their efficiency, 1 if none is given"_test = []<class Real>() {
    const chem::Arrhenius rate({.A = 1});
    const SmallVector<Real, 3> rho{3, 5, 7};
    const auto is = [](const Real& got, int want) { return core::all_of(got == Real(want)); };
    const auto plain = chem::reaction<A2 + M <=> 2 * A + M>(rate);
    expect(is(plain.third_body_concentration(rho), 15));
    const auto weighted = chem::reaction<A2 + M <=> 2 * A + M>(rate, {{B, 2}, {A2, 0}});
    expect(is(weighted.third_body_concentration(rho), 19));
  } | std::tuple<double, float, core::Simd<double, 4>>{};

  tag("fn:ansatz::chem::reaction") / "rejects efficiencies that make no sense"_test = [] {
    const auto rejects = [](double efficiency) {
      return throws<core::FatalError>([&] {
        chem::reaction<A2 + M <=> 2 * A + M>(chem::Arrhenius({.A = 1}), {{B, efficiency}});
      });
    };
    expect(rejects(-1));
    expect(rejects(std::numeric_limits<double>::infinity()));
    expect(rejects(std::numeric_limits<double>::quiet_NaN()));
    expect(not rejects(0.5));
  };
};
}  // namespace

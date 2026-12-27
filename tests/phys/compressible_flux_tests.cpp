#include <boost/ut.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/phys/compressible_flux.hpp>
#include <ansatz/phys/fluid.hpp>

#include <array>
#include <cstddef>
#include <limits>
#include <tuple>

#include "flow_point.hpp"
#include "perfect_gas.hpp"

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace phys = ansatz::phys;
using namespace flow_point;
using test_fluids::PerfectGas;

static_assert(phys::Fluid<PerfectGas, double>);
static_assert(phys::Fluid<PerfectGas, core::Simd<float, 8>>);
static_assert(not phys::Fluid<double, double>);

template <int D, core::Number T>
struct Case {
  static constexpr int dimension = D;
  using Real = T;
};
using cases = std::tuple<Case<1, double>, Case<2, double>, Case<3, double>, Case<3, float>,
                         Case<3, core::Simd<double, 4>>, Case<2, core::Simd<float, 8>>>;

constexpr PerfectGas gas;

const suite<"flux of a compressible fluid"> compressible_flux_suite = [] {
  tag("fn:ansatz::phys::CompressibleFlux") / "is that of the primitive variables"_test =
      []<class C>() {
        using Real = C::Real;
        constexpr int D = C::dimension;
        const phys::CompressibleFlux<PerfectGas, Real, D> flux{
            .fluid = gas, .viscosity = Real(0.3), .conductivity = Real(0.7)};
        const auto energy = [](double density, double T) { return density * gas.heat_capacity * T; };
        const auto point = [&](int lane) {
          Primitive<D> at;
          at.density += 0.1 * lane;
          at.temperature -= 0.05 * lane;
          return at;
        };
        typename decltype(flux)::Input in;
        for (std::size_t i = 0; i < in.size(); ++i) {
          in[i] = per_lane<Real>([&](int lane) {
            const auto at = point(lane);
            const double by_density = gas.heat_capacity * at.temperature;
            const double by_temperature = gas.heat_capacity * at.density;
            return conserved(at, energy(at.density, at.temperature), by_density,
                                         by_temperature)[i];
          });
        }
        bool is_valid = false;
        const auto got = flux(in, is_valid);
        expect(is_valid);
        const auto same = flux(in);
        const double tolerance = is_single<Real> ? 1e-5 : 1e-13;
        for (int lane = 0; lane < lanes<Real>; ++lane) {
          const auto at = point(lane);
          const auto want =
              flow_point::flux(at, energy(at.density, at.temperature),
                               gas.pressure(at.density, at.temperature), 0.3, 0.7);
          for (std::size_t i = 0; i < want.size(); ++i) {
            expect(approx(lane_of(got[i], lane), want[i], tolerance)) << "number" << i;
            expect(that % lane_of(same[i], lane) == lane_of(got[i], lane));
          }
        }
      } | cases{};

  tag("fn:ansatz::phys::CompressibleFlux") / "notices states that a fluid cannot have"_test =
      []<class C>() {
        using Real = C::Real;
        constexpr int D = C::dimension;
        const phys::CompressibleFlux<PerfectGas, Real, D> flux{
            .fluid = gas, .viscosity = Real(0), .conductivity = Real(0)};
        // The kinetic energy is 0.5 D, and a single lane has the given state.
        const auto is_valid = [&](double density, double energy, int bad_lane) {
          typename decltype(flux)::Input in;
          for (std::size_t c = 0; c <= D; ++c) { in[c] = 1; }
          in[0] = per_lane<Real>([&](int lane) { return lane == bad_lane ? density : 1; });
          in[D + 1] = per_lane<Real>([&](int lane) { return lane == bad_lane ? energy : 9; });
          bool answer = not (density > 0);
          static_cast<void>(flux(in, answer));
          return answer;
        };
        constexpr double nan = std::numeric_limits<double>::quiet_NaN();
        for (int lane = 0; lane < lanes<Real>; ++lane) {
          expect(is_valid(1, 0.5 * D + 0.01, lane));
          expect(not is_valid(1, 0.5 * D - 0.01, lane)) << "more kinetic than total energy";
          expect(not is_valid(1, -1, lane));
          expect(not is_valid(-1, 9, lane));
          expect(not is_valid(0, 9, lane));
          expect(not is_valid(nan, 9, lane));
          expect(not is_valid(1, nan, lane));
        }
      } | cases{};
};
}  // namespace

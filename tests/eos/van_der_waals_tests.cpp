// What needs no derivatives, in every build.
#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/van_der_waals.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cstddef>
#include <limits>

#include "property_checks.hpp"
#include "real_molecules.hpp"

namespace {
using namespace boost::ut;
using namespace property_checks;
namespace core = ansatz::core;
using ansatz::linalg::SmallMatrix;
using real_molecules::ReducedEnergy;

constexpr double infinite = std::numeric_limits<double>::infinity();
constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();

constexpr eos::VanDerWaalsSpecies species(const real_molecules::Molecule& molecule) {
  return {.critical_temperature = molecule.critical_temperature,
          .critical_pressure = molecule.critical_pressure};
}
constexpr auto nitrogen = species(real_molecules::nitrogen);
constexpr auto carbon_dioxide = species(real_molecules::carbon_dioxide);

const suite<"van der Waals"> van_der_waals_suite = [] {
  // Reference values from teqp 0.23.2, vdWEOS(Tc, pc).get_Ar00(T, c, x), the library of
  // Bell, Deiters and Leal, Ind. Eng. Chem. Res. 61 (2022), doi:10.1021/acs.iecr.2c00237.
  tag("fn:ansatz::eos::VanDerWaals::helmholtz_density") /
      "matches the library teqp for one species"_test = []<class Real>() {
    constexpr std::array<ReducedEnergy<1>, 4> states{{
        {.T = 500, .rho = {1}, .energy = 5.7246696369883375e-06},
        {.T = 300, .rho = {100}, .energy = -0.0016133301849820926},
        {.T = 300, .rho = {5000}, .energy = -0.05958254777336905},
        {.T = 120, .rho = {15000}, .energy = -1.1902211525514714},
    }};
    real_molecules::expect_energies<Real>(eos::VanDerWaals{std::array{nitrogen}}, states);
  } | all_types{};

  tag("fn:ansatz::eos::VanDerWaals::helmholtz_density") /
      "matches the library teqp for a mixture"_test = []<class Real>() {
    constexpr std::array<ReducedEnergy<2>, 3> states{{
        {.T = 300, .rho = {40, 60}, .energy = -0.006333882451588349},
        {.T = 250, .rho = {800, 1200}, .energy = -0.1650935727921679},
        {.T = 450, .rho = {3600, 5400}, .energy = -0.1648018426592458},
    }};
    real_molecules::expect_energies<Real>(eos::VanDerWaals{std::array{nitrogen, carbon_dioxide}},
                                          states);
  } | all_types{};

  tag("fn:ansatz::eos::VanDerWaals::helmholtz_density") /
      "a correction makes the attraction of a pair weaker"_test = [] {
    const std::array pair{nitrogen, carbon_dioxide};
    const auto energy = [&](const SmallMatrix<double, 2, 2>& corrections) {
      return eos::VanDerWaals{pair, corrections}.helmholtz_density(
          SmallVector<double, 2>{800, 1200}, 250.0);
    };
    const double without = energy({});
    // a = 27 (R T_c)^2 / (64 p_c) is 0.1367646 for nitrogen and 0.3656521 J m^3/mol^2 for carbon
    // dioxide, and the energy of the pair is 2 rho_1 rho_2 sqrt(a_1 a_2).
    const double expected = 0.09 * 2 * 800 * 1200 * 0.2236253;
    const double tolerance = 1e-5 * expected;
    expect(approx(energy(SmallMatrix<double, 2, 2>({{0, 0.09}, {0.09, 0}})) - without, expected,
                  tolerance));
    expect(approx(energy(SmallMatrix<double, 2, 2>({{0, 0.12}, {0.06, 0}})) - without, expected,
                  tolerance))
        << "the mean of both counts";
    const double of_equal = 0.1 * 800 * 800 * 0.1367646;
    expect(approx(energy(SmallMatrix<double, 2, 2>({{0.1, 0}, {0, 0}})) - without, of_equal,
                  1e-5 * of_equal))
        << "one for equal molecules";
  };

  // One mole of nitrogen takes up b = R T_c / (8 p_c), or 1 / (25892 mol/m^3).
  tag("fn:ansatz::eos::VanDerWaals::is_valid") /
      tag("fn:ansatz::eos::EquationOfState::is_valid") /
      "there is a largest density"_test = []<class Real>() {
    const eos::EquationOfState fluid{
        eos::ConstantHeatCapacity{std::array{
            eos::ConstantHeatCapacitySpecies{.molar_mass = 0.028, .heat_capacity = 29.1}}},
        eos::VanDerWaals{std::array{nitrogen}}};
    expect(core::all_of(fluid.is_valid(SmallVector<Real, 1>{25890}, 300)));
    expect(not core::any_of(fluid.is_valid(SmallVector<Real, 1>{25895}, 300)));
    expect(not core::any_of(fluid.is_valid(SmallVector<Real, 1>{60000}, 300)));
  } | all_types{};

  tag("fn:ansatz::eos::VanDerWaals") / "rejects impossible species and corrections"_test = [] {
    const auto rejects = [](double temperature, double pressure, double correction = 0) {
      const eos::VanDerWaalsSpecies changed{.critical_temperature = temperature,
                                            .critical_pressure = pressure};
      return throws<core::FatalError>([&] {
        eos::VanDerWaals<2>{std::array{nitrogen, changed},
                            SmallMatrix<double, 2, 2>({{0, correction}, {0, 0}})};
      });
    };
    expect(not rejects(300, 7e6));
    expect(throws<core::FatalError>([] { eos::VanDerWaals<1>{{}}; })) << "nothing is set";
    for (const double wrong : {0.0, -1.0, infinite, not_a_number}) {
      expect(rejects(wrong, 7e6)) << "temperature" << wrong;
      expect(rejects(300, wrong)) << "pressure" << wrong;
    }
    expect(rejects(300, 7e6, infinite));
    expect(rejects(300, 7e6, not_a_number));
  };
};
}  // namespace

// What needs no derivatives, in every build.
#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/peng_robinson.hpp>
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

constexpr eos::PengRobinsonSpecies species(const real_molecules::Molecule& molecule) {
  return {.critical_temperature = molecule.critical_temperature,
          .critical_pressure = molecule.critical_pressure,
          .acentric_factor = molecule.acentric_factor};
}
constexpr auto methane = species(real_molecules::methane);
constexpr auto carbon_dioxide = species(real_molecules::carbon_dioxide);

const suite<"Peng-Robinson"> peng_robinson_suite = [] {
  // Reference values from teqp 0.23.2, canonical_PR(Tc, pc, acentric, k).get_Ar00(T, c, x), the
  // library of Bell, Deiters and Leal, Ind. Eng. Chem. Res. 61 (2022),
  // doi:10.1021/acs.iecr.2c00237.
  tag("fn:ansatz::eos::PengRobinson::helmholtz_density") /
      "matches the library teqp for one species"_test = []<class Real>() {
    constexpr std::array<ReducedEnergy<1>, 4> states{{
        {.T = 500, .rho = {1}, .energy = -3.443845698080652e-05},
        {.T = 300, .rho = {100}, .energy = -0.013328528270659428},
        {.T = 250, .rho = {5000}, .energy = -0.8216035395649697},
        {.T = 320, .rho = {15000}, .energy = -1.1205590999551662},
    }};
    real_molecules::expect_energies<Real>(eos::PengRobinson{std::array{carbon_dioxide}}, states);
  } | all_types{};

  tag("fn:ansatz::eos::PengRobinson::helmholtz_density") /
      "matches the library teqp for an acentric factor above 0.491"_test = []<class Real>() {
    constexpr std::array<ReducedEnergy<1>, 2> states{{
        {.T = 700, .rho = {200}, .energy = -0.20654248235651396},
        {.T = 400, .rho = {800}, .energy = -2.5966253978844542},
    }};
    real_molecules::expect_energies<Real>(
        eos::PengRobinson{std::array{species(real_molecules::heavy)}}, states);
  } | all_types{};

  // In the last two states, only carbon dioxide is above the temperature where its attraction is 0.
  // The square root of both attractions is positive there, too.
  tag("fn:ansatz::eos::PengRobinson::helmholtz_density") /
      "matches the library teqp for a mixture"_test = []<class Real>() {
    constexpr std::array<ReducedEnergy<2>, 5> states{{
        {.T = 300, .rho = {30, 70}, .energy = -0.010240637172220948},
        {.T = 250, .rho = {600, 1400}, .energy = -0.2758258065629191},
        {.T = 450, .rho = {2700, 6300}, .energy = -0.1903752739795186},
        {.T = 2100, .rho = {600, 1400}, .energy = 0.05421550957729314},
        {.T = 2100, .rho = {2700, 300}, .energy = 0.08337682021928515},
    }};
    const std::array pair{methane, carbon_dioxide};
    using Corrections = SmallMatrix<double, 2, 2>;
    real_molecules::expect_energies<Real>(
        eos::PengRobinson{pair, Corrections({{0, 0.09}, {0.09, 0}})}, states);
    real_molecules::expect_energies<Real>(
        eos::PengRobinson{pair, Corrections({{0, 0.12}, {0.06, 0}})}, states);
  } | all_types{};

  tag("fn:ansatz::eos::PengRobinson::helmholtz_density") / "nothing has no energy"_test =
      []<class Real>() {
        const eos::PengRobinson model{std::array{methane, carbon_dioxide}};
        expect(core::all_of(model.helmholtz_density(SmallVector<Real, 2>{}, Real(300)) == 0));
      } | all_types{};

  // One mole of carbon dioxide takes up b = 0.0777961 R T_c / p_c, or 1 / (37501.5 mol/m^3).
  tag("fn:ansatz::eos::PengRobinson::is_valid") /
      tag("fn:ansatz::eos::EquationOfState::is_valid") /
      "there is a largest density"_test = []<class Real>() {
    const eos::EquationOfState fluid{
        eos::ConstantHeatCapacity{std::array{
            eos::ConstantHeatCapacitySpecies{.molar_mass = 0.044, .heat_capacity = 37.1}}},
        eos::PengRobinson{std::array{carbon_dioxide}}};
    expect(core::all_of(fluid.is_valid(SmallVector<Real, 1>{37500}, 300)));
    expect(not core::any_of(fluid.is_valid(SmallVector<Real, 1>{37503}, 300)));
    expect(not core::any_of(fluid.is_valid(SmallVector<Real, 1>{90000}, 300)));
  } | all_types{};

  tag("fn:ansatz::eos::PengRobinson") / "rejects impossible species and corrections"_test = [] {
    const auto rejects = [](double temperature, double pressure, double factor,
                            double correction = 0) {
      const eos::PengRobinsonSpecies changed{.critical_temperature = temperature,
                                             .critical_pressure = pressure,
                                             .acentric_factor = factor};
      return throws<core::FatalError>([&] {
        eos::PengRobinson<2>{std::array{methane, changed},
                             SmallMatrix<double, 2, 2>({{0, correction}, {0, 0}})};
      });
    };
    expect(not rejects(300, 7e6, 0.2));
    expect(not rejects(5.2, 2.3e5, -0.4)) << "like helium";
    expect(throws<core::FatalError>([] { eos::PengRobinson<1>{{}}; })) << "nothing is set";
    for (const double wrong : {0.0, -1.0, infinite, not_a_number}) {
      expect(rejects(wrong, 7e6, 0.2)) << "temperature" << wrong;
      expect(rejects(300, wrong, 0.2)) << "pressure" << wrong;
    }
    for (const double wrong : {infinite, not_a_number}) {
      expect(rejects(300, 7e6, wrong)) << "acentric factor" << wrong;
      expect(rejects(300, 7e6, 0.2, wrong)) << "correction" << wrong;
    }
  };
};
}  // namespace

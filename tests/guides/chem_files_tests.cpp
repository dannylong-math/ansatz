// The code shown in website/src/content/docs/guides/chem.mdx for headers from mechanism files,
// between the markers //! [tag].

#include <boost/ut.hpp>
#include <cmath>

#include "../chem/mechanism_files/h2o2.hpp"

//! [file]
#include <ansatz/chem/check_masses.hpp>
#include <ansatz/chem/kinetics.hpp>
#include <ansatz/linalg/small_vector.hpp>

// How fast a mixture at 1500 K produces water [mol/(m^3 s)].
double production_of_water() {
  const auto gas = h2o2::ideal_gas();
  const auto mechanism = h2o2::mechanism();
  ansatz::chem::check_masses(mechanism, gas);
  const ansatz::chem::Kinetics kinetics{mechanism};

  ansatz::linalg::SmallVector<double, h2o2::species_names.size()> rho;  // [mol/m^3]
  rho[h2o2::H2.index] = 2;
  rho[h2o2::O2.index] = 1;
  rho[h2o2::OH.index] = 0.1;
  return kinetics.production_rates(gas, rho, 1500)[h2o2::H2O.index];
}
//! [file]

namespace {
using namespace boost::ut;

const suite<"chem guide, files"> chem_files_guide_suite = [] {
  tag("fn:ansatz::chem::Kinetics::production_rates") / "a header from a file"_test = [] {
    // Nearly all water comes from OH + H2 <=> H + H2O and 2 OH <=> O + H2O. Their rates from left to
    // right by hand, as the products of all reactions are absent.
    const double by_hydrogen = 216 * std::pow(1500, 1.51) * std::exp(-14351.12 / (8.314463 * 1500));
    const double by_hydroxyl =
        0.0357 * std::pow(1500, 2.4) * std::exp(8828.24 / (8.314463 * 1500));
    const double want = by_hydrogen * 0.1 * 2 + by_hydroxyl * 0.1 * 0.1;
    expect(approx(production_of_water(), want, 1e-6 * want));
  };
};
}  // namespace

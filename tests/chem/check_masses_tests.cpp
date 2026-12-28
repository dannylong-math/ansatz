#include <algorithm>
#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/check_masses.hpp>
#include <ansatz/chem/equation.hpp>
#include <ansatz/chem/falloff.hpp>
#include <ansatz/chem/mechanism.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/nasa_9.hpp>
#include <boost/ut.hpp>
#include <cstddef>
#include <string>
#include <utility>

#include "hydrogen.hpp"

namespace {
using namespace boost::ut;
namespace chem = ansatz::chem;
namespace core = ansatz::core;
namespace eos = ansatz::eos;
using chem::M;
using hydrogen::H;
using hydrogen::H2;
using hydrogen::H2O;
using hydrogen::O2;
using hydrogen::OH;

// The message of the error, empty if there is none.
template <class Mechanism, class Gas>
std::string complaint(const Mechanism& mechanism, const Gas& gas) {
  try {
    chem::check_masses(mechanism, gas);
  } catch (const core::FatalError& error) { return error.what(); }
  return "";
}
bool contains(const std::string& text, const std::string& part) {
  return text.find(part) != std::string::npos;
}

const suite<"check masses"> check_masses_suite = [] {
  tag("fn:ansatz::chem::check_masses") / "accepts a correct mechanism"_test = [] {
    expect(nothrow([] { chem::check_masses(hydrogen::mechanism(), hydrogen::ideal_gas()); }));
    expect(nothrow([] { chem::check_masses(hydrogen::mechanism(), hydrogen::real_gas()); }));
  };

  tag("fn:ansatz::chem::check_masses") / "notices any two species that changed places"_test = [] {
    for (std::size_t a = 0; a < 7; ++a) {
      for (std::size_t b = a + 1; b < 7; ++b) {
        auto species = hydrogen::species;
        std::swap(species[a], species[b]);
        const eos::EquationOfState gas{eos::Nasa9{species}};
        expect(contains(complaint(hydrogen::mechanism(), gas), "same order")) << a << b;
      }
    }
  };

  tag("fn:ansatz::chem::check_masses") / "names the reaction whose sides differ"_test = [] {
    const chem::Arrhenius rate({.A = 1});
    const chem::Mechanism mechanism{chem::reaction<H2 <=> 2 * H>(rate),
                                    chem::reaction<2 * OH + M <=> 2 * H2O + M>(rate),
                                    chem::reaction<H2 + O2 <=> 2 * OH>(rate)};
    const std::string message = complaint(mechanism, hydrogen::ideal_gas());
    expect(contains(message, "reaction 2,")) << message;
    expect(contains(message, "2 * [3] + M <=> 2 * [2] + M")) << message;
    expect(contains(message, "0.034015")) << message;
    expect(contains(message, "0.036031")) << message;

    const chem::ArrheniusData k{.A = 1};
    const chem::Mechanism falloff{
        chem::reaction<2 * OH (+M) <=> 2 * H2O (+M)>(chem::Lindemann({.low = k, .high = k}))};
    const std::string other = complaint(falloff, hydrogen::ideal_gas());
    expect(contains(other, "2 * [3] (+M) <=> 2 * [2] (+M)")) << other;

    const chem::Mechanism one_way{chem::reaction<H2 + O2 >= OH>(rate)};
    const std::string last = complaint(one_way, hydrogen::ideal_gas());
    expect(contains(last, "[0] + [1] >= [3]")) << last;
  };
};
}  // namespace

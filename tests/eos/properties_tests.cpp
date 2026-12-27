#include <boost/ut.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/properties.hpp>

#include <array>
#include <concepts>
#include <tuple>
#include <type_traits>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace eos = ansatz::eos;
namespace prop = ansatz::eos::prop;

template <const auto& wanted, class Real = double>
using Values = eos::PropertyValues<std::remove_cvref_t<decltype(wanted)>, Real, 2>;

// Which properties can be read. Reading any other does not compile.
template <class V>
constexpr std::array readable{
    requires(const V& v) { v.pressure(); },
    requires(const V& v) { v.helmholtz_energy(); },
    requires(const V& v) { v.entropy(); },
    requires(const V& v) { v.internal_energy(); },
    requires(const V& v) { v.enthalpy(); },
    requires(const V& v) { v.chemical_potential(); },
    requires(const V& v) { v.heat_capacity_v(); },
    requires(const V& v) { v.heat_capacity_p(); },
    requires(const V& v) { v.sound_speed(); },
    requires(const V& v) { v.chemical_potential_without_log(); },
    requires(const V& v) { v.residual_chemical_potential(); },
};

constexpr auto flux = prop::pressure + prop::internal_energy + prop::chemical_potential;
constexpr auto everything = prop::pressure + prop::helmholtz_energy + prop::entropy +
                            prop::internal_energy + prop::enthalpy + prop::chemical_potential +
                            prop::heat_capacity_v + prop::heat_capacity_p + prop::sound_speed +
                            prop::chemical_potential_without_log +
                            prop::residual_chemical_potential;

static_assert(readable<Values<prop::pressure>> == std::array<bool, 11>{true});
static_assert(readable<Values<flux>> ==
              std::array{true, false, false, true, false, true, false, false, false, false, false});
static_assert(readable<Values<everything>> ==
              std::array{true, true, true, true, true, true, true, true, true, true, true});

// Neither order nor repetition matters, so that each combination is compiled once.
static_assert(std::same_as<decltype(prop::pressure + prop::entropy),
                           decltype(prop::entropy + prop::pressure + prop::entropy)>);
static_assert(not std::same_as<decltype(prop::pressure + prop::entropy),
                               decltype(prop::entropy + prop::entropy)>);

static_assert(flux.contains(prop::pressure));
static_assert(flux.contains(prop::chemical_potential + prop::pressure));
static_assert(not flux.contains(prop::entropy));
static_assert(not flux.contains(prop::entropy + prop::pressure));

// What was not asked for takes no memory.
static_assert(std::is_empty_v<std::remove_cvref_t<decltype(flux)>>);
static_assert(sizeof(Values<prop::pressure>) == sizeof(double));
static_assert(sizeof(Values<flux, float>) == 4 * sizeof(float));
static_assert(sizeof(Values<everything>) == 14 * sizeof(double));

const suite<"properties"> properties_suite = [] {
  tag("fn:ansatz::eos::PropertyValues") / "each property is read by its name"_test =
      []<class Real>() {
        const eos::AllProperties<Real, 2> all{.pressure = 1,
                                              .helmholtz_energy = 2,
                                              .entropy = 3,
                                              .internal_energy = 4,
                                              .enthalpy = 5,
                                              .chemical_potential = {6, 7},
                                              .heat_capacity_v = 8,
                                              .heat_capacity_p = 9,
                                              .sound_speed = 10,
                                              .chemical_potential_without_log = {11, 12},
                                              .residual_chemical_potential = {13, 14}};
        const Values<everything, Real> values(all);
        const auto is = [](Real got, int want) { return core::all_of(got == Real(want)); };
        expect(is(values.pressure(), 1));
        expect(is(values.helmholtz_energy(), 2));
        expect(is(values.entropy(), 3));
        expect(is(values.internal_energy(), 4));
        expect(is(values.enthalpy(), 5));
        expect(is(values.chemical_potential()[0], 6));
        expect(is(values.chemical_potential()[1], 7));
        expect(is(values.heat_capacity_v(), 8));
        expect(is(values.heat_capacity_p(), 9));
        expect(is(values.sound_speed(), 10));
        expect(is(values.chemical_potential_without_log()[1], 12));
        expect(is(values.residual_chemical_potential()[0], 13));
        expect(is(Values<prop::enthalpy, Real>(all).enthalpy(), 5));
      } | std::tuple<double, float, core::Simd<double, 4>>{};
};
}  // namespace

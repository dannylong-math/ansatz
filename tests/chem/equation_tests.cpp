#include <ansatz/chem/equation.hpp>
#include <ansatz/core/error.hpp>
#include <array>
#include <boost/ut.hpp>

namespace {
using namespace boost::ut;
namespace chem = ansatz::chem;
using chem::M;

const auto [H2, O2, H2O, H] = chem::species<4>();

using Counts = std::array<int, 4>;

// The whole equation is known at compile time.
constexpr auto burning = 2 * H2 + O2 <=> 2 * H2O;
static_assert(burning.reactants.counts == Counts{2, 1, 0, 0});
static_assert(burning.products.counts == Counts{0, 0, 2, 0});

constexpr auto recombination = H + H + M <=> H2 + M;
static_assert(recombination.reactants.counts == Counts{0, 0, 0, 2});
static_assert(recombination.products.counts == Counts{1, 0, 0, 0});

// M in parentheses belongs to the whole side, although C++ reads it as part of the last species.
constexpr auto falloff = O2 + 2 * H (+M) <=> 2 * H + O2 (+M);
static_assert(falloff.reactants.counts == Counts{0, 1, 0, 2});
static_assert(falloff.products.counts == Counts{0, 1, 0, 2});
static_assert(falloff.has_third_body and falloff.is_falloff);
static_assert(recombination.has_third_body and not recombination.is_falloff);
static_assert(not burning.has_third_body and not burning.is_falloff);

// The same species on both sides, and only one species on a side.
constexpr auto catalyzed = H2O + H2 <=> 2 * H + H2O;
static_assert(catalyzed.reactants.counts == Counts{1, 0, 1, 0});
static_assert(catalyzed.products.counts == Counts{0, 0, 1, 2});
static_assert((H2 <=> 2 * H).reactants.counts == Counts{1, 0, 0, 0});

// Only from left to right, which files write as =>.
constexpr auto one_way = 2 * H + O2 >= H2 + O2;
static_assert(one_way.reactants.counts == Counts{0, 1, 0, 2});
static_assert(one_way.products.counts == Counts{1, 1, 0, 0});
static_assert(one_way.is_one_way and not burning.is_one_way);
static_assert((H + H + M >= H2 + M).is_one_way and (H + H + M >= H2 + M).has_third_body);
static_assert((H + H (+M) >= H2 (+M)).is_one_way and (H + H (+M) >= H2 (+M)).is_falloff);
static_assert((H2 >= 2 * H).products.counts == Counts{0, 0, 0, 2});

template <class A, class B>
constexpr bool can_run_one_way = requires(A a, B b) { a >= b; };
static_assert(can_run_one_way<decltype(H + H + M), decltype(H2 + M)>);
static_assert(not can_run_one_way<decltype(H + H + M), decltype(H2)>, "M on one side only");
static_assert(not can_run_one_way<decltype(H + H (+M)), decltype(H2 + M)>, "two ways to write M");
static_assert(not can_run_one_way<decltype(H2), int>);

template <class A, class B>
constexpr bool can_react = requires(A a, B b) { a <=> b; };
static_assert(can_react<decltype(H + H + M), decltype(H2 + M)>);
static_assert(not can_react<decltype(H + H + M), decltype(H2)>, "M on one side only");
static_assert(not can_react<decltype(H + H), decltype(H2 + M)>);
static_assert(can_react<decltype(H + H (+M)), decltype(H2 (+M))>);
static_assert(not can_react<decltype(H + H (+M)), decltype(H2 + M)>, "two ways to write M");
static_assert(not can_react<decltype(H + H (+M)), decltype(H2)>);

template <class A, class B>
constexpr bool can_add = requires(A a, B b) { a + b; };
static_assert(can_add<decltype(H), decltype(H2)>);
static_assert(not can_add<decltype(H), chem::Species<0, 5>>, "from two mechanisms");
static_assert(not can_add<decltype(H + M), decltype(M)>);
static_assert(can_add<decltype(H), decltype(H (+M))>);
static_assert(not can_add<decltype(H (+M)), decltype(H)>, "(+M) is not the last");
static_assert(not can_add<decltype(H (+M)), decltype(H (+M))>);
static_assert(not can_add<chem::Species<0, 5>, decltype(H (+M))>, "from two mechanisms");

template <class Count>
constexpr bool can_count = requires(Count count) { count * H2; };
static_assert(can_count<int> and can_count<unsigned long>);
static_assert(not can_count<double> and not can_count<float>, "1.5 * H2");

const suite<"equation"> equation_suite = [] {
  tag("fn:ansatz::chem::species") / "species are numbered in the order of their names"_test = [] {
    expect(that % H2.index == 0u);
    expect(that % H.index == 3u);
  };

  tag("fn:ansatz::chem::operator*") / "rejects less than one molecule"_test = [] {
    expect(throws<ansatz::core::FatalError>([] { static_cast<void>(0 * H); }));
    expect(throws<ansatz::core::FatalError>([] { static_cast<void>(-1 * H); }));
    expect(throws<ansatz::core::FatalError>([] { static_cast<void>(0 * H (+M)); }));
    expect(nothrow([] { static_cast<void>(1 * H); }));
    expect(throws<ansatz::core::FatalError>([] { static_cast<void>(4294967297L * H); }));
  };
};
}  // namespace

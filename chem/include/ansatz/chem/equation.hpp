/// @file
/// Equations of reactions, written as in a chemistry book.
///
/// ```cpp
/// const auto [H2, O2, H2O, H] = chem::species<4>();
/// using chem::M;
///
/// 2 * H2 + O2 <=> 2 * H2O   // a reaction in both directions
/// 2 * H + M <=> H2 + M      // one that needs a collision with any molecule
/// H + OH (+M) <=> H2O (+M)  // the same, but less so at high pressure
/// H + O2 >= OH + O          // one that only runs from left to right
/// ```
#pragma once

#include <ansatz/core/error.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <tuple>
#include <utility>

/// Chemical reactions: how fast they produce and consume each species at one point.
///
/// Amounts are molar concentrations, and all numbers are in SI units.
namespace ansatz::chem {

/// How the molecules of an equation collide with any other one.
enum class ThirdBody {
  none,      ///< Not at all.
  collision, ///< `+ M`: the rate is proportional to the concentration of `M`.
  falloff    ///< `(+M)`: only the rate constant depends on it, and is limited.
};

/// One side of an equation: how many molecules of each species take part.
/// @tparam N Number of species.
/// @tparam third_body Whether the side ends with `+ M` or `(+M)`.
template <std::size_t N, ThirdBody third_body = ThirdBody::none> struct Side {
  /// Number of molecules of each species [-].
  std::array<int, N> counts{};
};

/// `+M` in parentheses, see `M`.
struct FalloffMolecule {};

/// The name of a species in equations. `species` creates them.
/// @tparam Index Its place among the concentrations.
/// @tparam N Number of species.
template <std::size_t Index, std::size_t N>
  requires(Index < N)
struct Species {
  /// Its place among the concentrations and the rates.
  static constexpr std::size_t index = Index;

  /// One molecule of it, as a side of an equation.
  /// @return The side.
  constexpr operator Side<N>() const {
    Side<N> side;
    side.counts[Index] = 1;
    return side;
  }

  /// One molecule of it at the end of a side with `(+M)`, such as `H2O (+M)`.
  /// @return The side.
  constexpr Side<N, ThirdBody::falloff> operator()(FalloffMolecule /*unused*/) const {
    return {Side<N>(*this).counts};
  }
};

/// Stands for any molecule in an equation, see `M`.
struct AnyMolecule {};

/// Any molecule, which takes part in a collision and leaves it unchanged. It is the last on both
/// sides of an equation: `2 * H + M <=> H2 + M`.
///
/// Tables write `(+M)` if the reaction needs fewer collisions at high pressure. Do the same:
/// `H + OH (+M) <=> H2O (+M)`. Such an equation belongs to a rate constant with a limit at low and
/// one at high pressure, and `+ M` to all others.
inline constexpr AnyMolecule M;

/// The `+M` in `H2O (+M)`.
/// @return What the last species of a side takes in parentheses.
constexpr FalloffMolecule operator+(AnyMolecule /*unused*/) { return {}; }

/// The equation of a reaction.
/// @tparam N Number of species.
/// @tparam third_body Whether it needs a collision with any molecule, `M`.
template <std::size_t N, ThirdBody third_body> struct Equation {
  /// Number of species.
  static constexpr std::size_t species_count = N;
  /// Whether both sides end with `+ M` or `(+M)`.
  static constexpr bool has_third_body = third_body != ThirdBody::none;
  /// Whether both sides end with `(+M)`.
  static constexpr bool is_falloff = third_body == ThirdBody::falloff;

  Side<N> reactants; ///< Left side, without `M`.
  Side<N> products;  ///< Right side, without `M`.
  /// Whether it only runs from left to right, written with `>=` instead of `<=>`.
  bool is_one_way = false;
};

namespace detail {

template <std::size_t N, ThirdBody third_body>
constexpr Side<N, third_body> as_side(const Side<N, third_body>& side) {
  return side;
}
template <std::size_t Index, std::size_t N>
constexpr Side<N> as_side(const Species<Index, N>& species) {
  return species;
}

template <std::size_t N> std::integral_constant<std::size_t, N> count_species(const Side<N>&);

// A species or a side without M, all from the same mechanism.
template <class T>
concept Molecules = requires(const T& x) { count_species(as_side(x)); };
template <class A, class B>
concept SameMechanism = Molecules<A> && Molecules<B> && requires(const A& a, const B& b) {
  requires std::same_as<decltype(as_side(a)), decltype(as_side(b))>;
};

// The number in front of a species.
template <std::integral Count> constexpr int molecule_count(Count count) {
  const int molecules = static_cast<int>(count);
  if (molecules < 1 || static_cast<Count>(molecules) != count) {
    core::fatal("the number of molecules of a species has to be at least 1 and fit into an int");
  }
  return molecules;
}

} // namespace detail

/// Names for all species of a mechanism.
///
/// ```cpp
/// const auto [H2, O2, H2O, H] = chem::species<4>();
/// ```
///
/// The order is that of the concentrations, and so that of the equation of state.
///
/// @tparam N Number of species.
/// @return A tuple with one `Species` for each.
template <std::size_t N> constexpr auto species() {
  return []<std::size_t... I>(std::index_sequence<I...>) {
    return std::tuple<Species<I, N>...>();
  }(std::make_index_sequence<N>());
}

/// @name Several molecules
/// Several molecules of a species, such as `2 * H`.
/// @{

/// Molecules in the middle of a side, or at the end of one without `(+M)`.
/// @param count How many, an integer of at least 1. `1.5 * O2` does not compile [-].
/// @param species The species.
/// @return A side of an equation.
template <std::integral Count, std::size_t Index, std::size_t N>
constexpr Side<N> operator*(Count count, const Species<Index, N>& species) {
  Side<N> side = species;
  side.counts[Index] = detail::molecule_count(count);
  return side;
}

/// Molecules at the end of a side with `(+M)`, such as `2 * OH (+M)`.
/// @param count How many, an integer of at least 1 [-].
/// @param last One molecule of the species, with `(+M)`.
/// @return A side of an equation.
template <std::integral Count, std::size_t N>
constexpr Side<N, ThirdBody::falloff> operator*(Count count,
                                                const Side<N, ThirdBody::falloff>& last) {
  Side<N, ThirdBody::falloff> side = last;
  for (int& molecules : side.counts) molecules *= detail::molecule_count(count);
  return side;
}

/// @}

/// The molecules of both, such as `H + O2`.
/// @param a A species, or some molecules.
/// @param b More of them.
/// @return A side of an equation.
template <class A, class B>
  requires detail::SameMechanism<A, B>
constexpr auto operator+(const A& a, const B& b) {
  auto sum = detail::as_side(a);
  const auto more = detail::as_side(b);
  for (std::size_t i = 0; i < sum.counts.size(); ++i) sum.counts[i] += more.counts[i];
  return sum;
}

/// Molecules that collide with any other one, such as `2 * H + M`.
/// @param a A species, or some molecules.
/// @return A side of an equation.
template <detail::Molecules A> constexpr auto operator+(const A& a, AnyMolecule /*unused*/) {
  return []<std::size_t N>(const Side<N>& side) {
    return Side<N, ThirdBody::collision>{side.counts};
  }(detail::as_side(a));
}

/// Molecules in front of the last ones of a side with `(+M)`, such as `H + OH (+M)`.
/// @param a A species, or some molecules.
/// @param last The last ones.
/// @return A side of an equation.
template <detail::Molecules A, std::size_t N>
  requires detail::SameMechanism<A, Side<N>>
constexpr Side<N, ThirdBody::falloff> operator+(const A& a,
                                                const Side<N, ThirdBody::falloff>& last) {
  return {(a + Side<N>{last.counts}).counts};
}

/// @name Equations
/// Both sides of a reaction, such as `H + O2 <=> O + OH`. Either both end with `+ M`, or both with
/// `(+M)`, or none.
/// @{

/// A reaction between the molecules that it names.
/// @param reactants Left side.
/// @param products Right side.
/// @return The equation.
template <class A, class B>
  requires detail::SameMechanism<A, B>
constexpr auto operator<=>(const A& reactants, const B& products) {
  return []<std::size_t N>(const Side<N>& left, const Side<N>& right) {
    return Equation<N, ThirdBody::none>{left, right};
  }(detail::as_side(reactants), detail::as_side(products));
}

/// A reaction that needs a collision with any molecule.
/// @param reactants Left side.
/// @param products Right side.
/// @return The equation.
template <std::size_t N, ThirdBody third_body>
  requires(third_body != ThirdBody::none)
constexpr Equation<N, third_body> operator<=>(const Side<N, third_body>& reactants,
                                              const Side<N, third_body>& products) {
  return {{reactants.counts}, {products.counts}};
}

/// A reaction that only runs from left to right: `H + O2 >= OH + O`. Books and tables write `=>`,
/// which is no operator in C++.
///
/// Mechanisms with fewer reactions than in nature contain some of these. They have no rate back,
/// so what `Kinetics` promises about equilibrium and entropy is not true for them.
/// @param reactants Left side.
/// @param products Right side.
/// @return The equation.
template <class A, class B>
  requires detail::SameMechanism<A, B>
constexpr auto operator>=(const A& reactants, const B& products) {
  auto equation = reactants <=> products;
  equation.is_one_way = true;
  return equation;
}

/// A reaction that needs a collision with any molecule, and only runs from left to right.
/// @param reactants Left side.
/// @param products Right side.
/// @return The equation.
template <std::size_t N, ThirdBody third_body>
  requires(third_body != ThirdBody::none)
constexpr Equation<N, third_body> operator>=(const Side<N, third_body>& reactants,
                                             const Side<N, third_body>& products) {
  auto equation = reactants <=> products;
  equation.is_one_way = true;
  return equation;
}

/// @}

} // namespace ansatz::chem

/// @file
/// Equations of reactions, written as in a chemistry book.
///
/// ```cpp
/// const auto [H2, O2, H2O, H] = chem::species<4>();
/// using chem::M;
///
/// 2 * H2 + O2 <=> 2 * H2O   // a reaction in both directions
/// 2 * H + M <=> H2 + M      // one that needs a collision with any molecule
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

/// One side of an equation: how many molecules of each species take part.
/// @tparam N Number of species.
/// @tparam ThirdBody Whether the side ends with `+ M`.
template <std::size_t N, bool ThirdBody = false> struct Side {
  /// Number of molecules of each species [-].
  std::array<int, N> counts{};
};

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
};

/// Stands for any molecule in an equation, see `M`.
struct AnyMolecule {};

/// Any molecule, which takes part in a collision and leaves it unchanged. It is the last on both
/// sides of an equation: `2 * H + M <=> H2 + M`.
inline constexpr AnyMolecule M;

/// The equation of a reaction that runs in both directions.
/// @tparam N Number of species.
/// @tparam ThirdBody Whether it needs a collision with any molecule, `M`.
template <std::size_t N, bool ThirdBody> struct Equation {
  static constexpr std::size_t species_count = N;   ///< Number of species.
  static constexpr bool has_third_body = ThirdBody; ///< Whether both sides end with `+ M`.

  Side<N> reactants; ///< Left side, without `M`.
  Side<N> products;  ///< Right side, without `M`.
};

namespace detail {

template <std::size_t N, bool ThirdBody>
constexpr Side<N, ThirdBody> as_side(const Side<N, ThirdBody>& side) {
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

/// Several molecules of a species, such as `2 * H`.
/// @param count How many, an integer of at least 1. `1.5 * O2` does not compile [-].
/// @param species The species.
/// @return A side of an equation.
template <std::integral Count, std::size_t Index, std::size_t N>
constexpr Side<N> operator*(Count count, const Species<Index, N>& species) {
  const int molecules = static_cast<int>(count);
  if (molecules < 1 || static_cast<Count>(molecules) != count) {
    core::fatal("the number of molecules of a species has to be at least 1 and fit into an int");
  }
  Side<N> side = species;
  side.counts[Index] = molecules;
  return side;
}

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
    return Side<N, true>{side.counts};
  }(detail::as_side(a));
}

/// @name Equations
/// Both sides of a reaction, such as `H + O2 <=> O + OH`. Either both end with `+ M` or none.
/// @{

/// A reaction between the molecules that it names.
/// @param reactants Left side.
/// @param products Right side.
/// @return The equation.
template <class A, class B>
  requires detail::SameMechanism<A, B>
constexpr auto operator<=>(const A& reactants, const B& products) {
  return []<std::size_t N>(const Side<N>& left, const Side<N>& right) {
    return Equation<N, false>{left, right};
  }(detail::as_side(reactants), detail::as_side(products));
}

/// A reaction that needs a collision with any molecule.
/// @param reactants Left side.
/// @param products Right side.
/// @return The equation.
template <std::size_t N>
constexpr Equation<N, true> operator<=>(const Side<N, true>& reactants,
                                        const Side<N, true>& products) {
  return {{reactants.counts}, {products.counts}};
}

/// @}

} // namespace ansatz::chem

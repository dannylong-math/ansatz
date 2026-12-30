/// @file
/// A point function as it occurs in simulations of combustion: how fast a reaction runs.
#pragma once

#include <array>
#include <cstddef>

#include "values.hpp"

namespace ansatz::benchmarks {

/// States for `reaction_rate`: its arguments, in the same order.
inline constexpr std::array reaction_ranges{Range(1000, 3500), Range(0.001, 0.1), Range(1, 10),
                                            Range(0.01, 0.1), Range(0.01, 0.1)};

/// Net rate of N + O2 <=> NO + O, one of the reactions that form nitrogen oxide in flames.
///
/// The forward rate is \f$k_f = A\,T\,e^{-T_a/T}\f$, and the backward rate follows from the
/// equilibrium of the ideal gases. One logarithm, two exponentials, a polynomial and a few
/// products, for temperatures between 1000 and 3500 K.
///
/// @tparam Math Class with the functions `number`, `multiply_add`, `exp` and `log` for `Real`.
/// @tparam Real Type of the numbers.
/// @param T Temperature [K].
/// @param n Concentration of N [mol/m^3].
/// @param o2 Concentration of O2 [mol/m^3].
/// @param no Concentration of NO [mol/m^3].
/// @param o Concentration of O [mol/m^3].
/// @return Net rate [mol/(m^3 s)].
template <class Math, class Real>
Real reaction_rate(const Real& T, const Real& n, const Real& o2, const Real& no, const Real& o) {
  // Coefficients of the NASA polynomials in GRI-Mech 3.0, products minus reactants.
  using Coefficients = std::array<double, 7>;
  constexpr Coefficients of_n{2.4159429,       1.7489065e-4,  -1.1902369e-7, 3.0226245e-11,
                              -2.0360982e-15, 5.6133773e4, 4.6496096};
  constexpr Coefficients of_o2{3.28253784,       1.48308754e-3,  -7.57966669e-7, 2.09470555e-10,
                               -2.16717794e-14, -1.08845772e3, 5.45323129};
  constexpr Coefficients of_no{3.2606056,       1.1911043e-3, -4.2917048e-7, 6.9457669e-11,
                               -4.0336099e-15, 9.9209746e3, 6.3693027};
  constexpr Coefficients of_o{2.56942078,      -8.59741137e-5, 4.19484589e-8, -1.00177799e-11,
                              1.22833691e-15, 2.92175791e4,   4.78433864};
  constexpr Coefficients a = [&] {
    Coefficients change{};
    for (std::size_t i = 0; i < change.size(); ++i) {
      change[i] = of_no[i] + of_o[i] - of_n[i] - of_o2[i];
    }
    return change;
  }();
  constexpr double factor = 9.0e3;                  // A [m^3/(mol s K)]
  constexpr double activation_temperature = 3271.0; // [K]

  const Real inverse_T = Math::number(1) / T;
  const Real log_T = Math::log(T);
  // Logarithm of the equilibrium constant, from the Gibbs energies.
  Real log_K = Math::multiply_add(Math::number(a[4] / 20), T, Math::number(a[3] / 12));
  log_K = Math::multiply_add(log_K, T, Math::number(a[2] / 6));
  log_K = Math::multiply_add(log_K, T, Math::number(a[1] / 2));
  log_K = Math::multiply_add(log_K, T, Math::number(a[6] - a[0]));
  log_K = Math::multiply_add(log_T, Math::number(a[0]), log_K);
  log_K = Math::multiply_add(inverse_T, Math::number(-a[5]), log_K);

  const Real forward =
      Math::number(factor) * T * Math::exp(inverse_T * Math::number(-activation_temperature));
  const Real back = no * o * Math::exp(log_K * Math::number(-1));
  return forward * (n * o2 - back);
}

} // namespace ansatz::benchmarks

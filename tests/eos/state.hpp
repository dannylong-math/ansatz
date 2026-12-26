// The state of a fluid with known properties, and what kind of number a type is.
#pragma once

#include <ansatz/core/simd.hpp>
#include <ansatz/eos/properties.hpp>

#include <array>
#include <cstddef>

namespace property_checks {

template <class Real>
constexpr int lanes = 1;
template <class T, int N>
constexpr int lanes<ansatz::core::Simd<T, N>> = N;

template <class Real>
constexpr bool is_single = sizeof(Real) == lanes<Real> * sizeof(float);

template <std::size_t N>
struct State {
  std::array<double, N> rho;
  double T;
  ansatz::eos::AllProperties<double, N> values;
};

}  // namespace property_checks

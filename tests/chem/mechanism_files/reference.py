"""Calculates the reference values next to it, with Cantera 3.2.0:

    python3 tests/chem/mechanism_files/reference.py
"""

import pathlib
import random

import cantera

FOLDER = pathlib.Path(__file__).resolve().parent


def numbers(values):
    return "{" + ", ".join(repr(float(value)) for value in values) + "}"


def write(name, phase, highest_temperature):
    gas = cantera.Solution(str(FOLDER / f"{name}.yaml"), phase)
    rng = random.Random(65)
    states = []
    for i in range(40):
        # Every species is absent now and then.
        amounts = [0 if rng.random() < 0.2 else rng.random() ** 3 for _ in range(gas.n_species)]
        amounts[i % gas.n_species] = 1
        gas.TPX = (rng.uniform(300, highest_temperature), 10 ** rng.uniform(3, 8), amounts)
        states.append("    {" + ",\n     ".join([  # Cantera uses kmol
            repr(gas.T), numbers(1000 * gas.concentrations),
            numbers(1000 * gas.forward_rates_of_progress),
            numbers(1000 * gas.reverse_rates_of_progress),
            numbers(1000 * gas.net_production_rates)]) + "},\n")
    N, R = gas.n_species, gas.n_reactions
    (FOLDER / f"{name}_reference.hpp").write_text(f"""\
// Rates of {name}.yaml, phase {phase}, at random states. Written by reference.py with Cantera
// {cantera.__version__}.
#pragma once

#include <array>

namespace {name}_reference {{

struct State {{
  double T;                         // [K]
  std::array<double, {N}> rho;         // [mol/m^3]
  std::array<double, {R}> forward;     // of each reaction [mol/(m^3 s)]
  std::array<double, {R}> reverse;     // [mol/(m^3 s)]
  std::array<double, {N}> production;  // of each species [mol/(m^3 s)]
}};

// clang-format off
inline constexpr std::array<State, {len(states)}> states{{{{
{"".join(states)}}}}};
// clang-format on

}}  // namespace {name}_reference
""", encoding="utf-8")


write("h2o2", "ohmech", 3500)
write("all_kinds", "gas", 3500)

"""What a mechanism consists of, in whatever format its file is.

A reader for one format creates a Mechanism, and a writer turns it into code. All numbers are in SI
units with mol. They are fractions, or any other type that float() accepts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


class MechanismError(Exception):
    """Something in a mechanism is unknown, wrong or not supported. The message names it."""


@dataclass(frozen=True)
class Polynomials:
    """Thermodynamic data of a species, for one or more ranges of temperatures."""

    model: str  # "NASA7" or "NASA9"
    reference_pressure: float  # that the entropy belongs to [Pa]
    temperatures: tuple  # the ends of all ranges, one more than there are ranges [K]
    coefficients: tuple  # for each range, starting with the lowest, 7 or 9 numbers


@dataclass(frozen=True)
class Species:
    name: str  # as in the file
    composition: dict  # number of atoms of each element; the electron is E
    molar_mass: float  # [kg/mol]
    thermo: Polynomials


@dataclass
class Mechanism:
    source: str  # name of the file, without folders
    species: list
    notices: list = field(default_factory=list)  # what the user should know, such as ignored data

    def check(self) -> None:
        """Stops at contradictions, which could be in a file of any format."""
        names = set()
        for species in self.species:
            if species.name in names:
                raise MechanismError(f'species "{species.name}" is there twice')
            names.add(species.name)
            where = f'species "{species.name}"'
            _check_numbers([species.molar_mass, *species.composition.values()], where)
            if species.molar_mass <= 0:
                raise MechanismError(f"{where}: its molar mass is not positive")
            _check_thermo(species.thermo, where)


def _check_numbers(values, where: str) -> None:
    """Fractions can be larger than any double."""
    try:
        if all(math.isfinite(value) for value in values):
            return
    except OverflowError:
        pass
    raise MechanismError(f"{where}: a number is too large")


def _check_thermo(thermo: Polynomials, where: str) -> None:
    _check_numbers([thermo.reference_pressure, *thermo.temperatures,
                    *(x for numbers in thermo.coefficients for x in numbers)], where)
    if thermo.reference_pressure <= 0:
        raise MechanismError(f"{where}: the reference pressure has to be positive")
    ranges = len(thermo.coefficients)
    if ranges == 0 or len(thermo.temperatures) != ranges + 1:
        raise MechanismError(f"{where}: {len(thermo.temperatures)} temperatures do not fit to "
                             f"{ranges} ranges")
    if thermo.temperatures[0] <= 0 or any(
            low >= high for low, high in zip(thermo.temperatures, thermo.temperatures[1:])):
        raise MechanismError(f"{where}: each temperature has to be above the last")
    if thermo.model == "NASA7" and ranges > 2:
        raise MechanismError(f"{where}: NASA7 data have 1 or 2 ranges, and not {ranges}")
    count = {"NASA7": 7, "NASA9": 9}[thermo.model]
    if any(len(numbers) != count for numbers in thermo.coefficients):
        raise MechanismError(f"{where}: each range needs {count} coefficients")

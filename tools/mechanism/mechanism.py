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


@dataclass(frozen=True)
class Arrhenius:
    """A T^b exp(-Ea / (R T)), in m^3, mol, s and K."""

    A: float
    b: float
    Ea: float  # [J/mol]

    def parts(self) -> list:
        return [self]


@dataclass(frozen=True)
class Lindemann:
    low: Arrhenius  # its unit counts one molecule more than that of high
    high: Arrhenius

    def parts(self) -> list:
        return [self.low, self.high]


@dataclass(frozen=True)
class Troe(Lindemann):
    a: float
    T3: float  # [K]
    T1: float  # [K]
    T2: float | None  # [K], None without the last term


@dataclass(frozen=True)
class ChemicallyActivated:
    falloff: Lindemann  # or Troe

    def parts(self) -> list:
        return self.falloff.parts()


@dataclass(frozen=True)
class Plog:
    rows: tuple  # pairs of a pressure [Pa] and an Arrhenius, with rising pressures

    def parts(self) -> list:
        return [rate for _, rate in self.rows]


@dataclass(frozen=True)
class Reaction:
    equation: str  # as in the file
    reactants: dict  # number of molecules of each species, without M
    products: dict
    reversible: bool
    third_body: str  # "none", "collision" for + M, or "falloff" for (+M)
    efficiencies: dict  # of the species that do not count as 1 in M
    rate: object  # one of the classes above
    duplicate: bool  # whether the file says that there is another one with the same equation


@dataclass
class Mechanism:
    source: str  # name of the file, without folders, and what identifies a part of it
    species: list
    reactions: list
    notices: list = field(default_factory=list)  # what the user should know, such as ignored data

    def check(self) -> None:
        """Stops at contradictions, which could be in a file of any format."""
        names = set()
        for species in self.species:
            if species.name == "M":
                raise MechanismError("a species cannot have the name M, which is any molecule")
            if species.name in names:
                raise MechanismError(f'species "{species.name}" is there twice')
            names.add(species.name)
            where = f'species "{species.name}"'
            _check_numbers([species.molar_mass, *species.composition.values()], where)
            if species.molar_mass <= 0:
                raise MechanismError(f"{where}: its molar mass is not positive")
            _check_thermo(species.thermo, where)
        if not self.reactions:
            raise MechanismError("there are no reactions")
        compositions = {species.name: species.composition for species in self.species}
        same = {}  # reactions between the same species
        marked = {}  # those marked as duplicates, by what they change
        for i, reaction in enumerate(self.reactions):
            where = f'reaction {i + 1} "{reaction.equation}"'
            _check_reaction(reaction, compositions, where)
            divisor = math.gcd(*reaction.reactants.values(), *reaction.products.values())
            sides = [frozenset((name, count // divisor) for name, count in side.items())
                     for side in (reaction.reactants, reaction.products)]
            others = same.setdefault((frozenset(sides), reaction.third_body), [])
            for other, other_sides, other_where in others:
                if not (reaction.duplicate and other.duplicate) and _is_duplicate(
                        reaction, other, sides == other_sides, names):
                    raise MechanismError(f"{other_where} and {where} are the same. If this is no "
                                         "mistake, mark both as duplicate")
            others.append((reaction, sides, where))
            if reaction.duplicate:
                marked.setdefault(_net_change(reaction), []).append(where)
        for partners in marked.values():
            if len(partners) == 1:
                raise MechanismError(f"{partners[0]} is marked as duplicate, but no other one makes "
                                     "the same change and is marked too. Is a reaction missing?")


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


def _check_reaction(reaction: Reaction, compositions: dict, where: str) -> None:
    for name in [*reaction.reactants, *reaction.products, *reaction.efficiencies]:
        if name not in compositions:
            raise MechanismError(f'{where}: there is no species "{name}"')
    atoms = [{}, {}]
    for side, total in zip((reaction.reactants, reaction.products), atoms):
        for name, count in side.items():
            for element, number in compositions[name].items():
                total[element] = total.get(element, 0) + count * number
    _check_numbers([*atoms[0].values(), *atoms[1].values()], where)
    for element in sorted({*atoms[0], *atoms[1]}):
        left, right = (float(total.get(element, 0)) for total in atoms)
        if abs(left - right) > 1e-4:
            raise MechanismError(f"{where}: there are {left:g} atoms of {element} on the left and "
                                 f"{right:g} on the right")
    if not reaction.reversible:
        raise MechanismError(f"{where}: reactions in only one direction are not supported")
    rate = reaction.rate.falloff if isinstance(reaction.rate, ChemicallyActivated) else reaction.rate
    last = [rate.a, rate.T3, rate.T1, rate.T2 or 0] if isinstance(rate, Troe) else []
    pressures = [p for p, _ in rate.rows] if isinstance(rate, Plog) else []
    _check_numbers([*(x for part in rate.parts() for x in (part.A, part.b, part.Ea)), *last,
                    *pressures, *reaction.efficiencies.values()], where)
    if any(value < 0 for value in reaction.efficiencies.values()):
        raise MechanismError(f"{where}: an efficiency is negative")
    if any(float(part.A) <= 0 for part in rate.parts()):
        raise MechanismError(f"{where}: a factor A is negative or 0, which is not supported. It "
                             "would need a rate constant that is the sum of several ones")


def _net_change(reaction: Reaction) -> tuple:
    """The same for all multiples of an equation, and for the opposite direction."""
    net = dict(reaction.products)
    for name, count in reaction.reactants.items():
        net[name] = net.get(name, 0) - count
    changes = sorted((name, count) for name, count in net.items() if count != 0)
    divisor = math.gcd(*(count for _, count in changes)) or 1
    if changes and changes[0][1] < 0:
        divisor = -divisor
    return tuple((name, count // divisor) for name, count in changes)


def _is_duplicate(a: Reaction, b: Reaction, same_direction: bool, names: set) -> bool:
    if not (same_direction or a.reversible or b.reversible):
        return False
    if a.third_body == "none":
        return True
    colliders = [{n for n in names if r.efficiencies.get(n, 1) != 0} for r in (a, b)]
    # A single collider may have a reaction of its own, next to that for M.
    if (len(colliders[0]) == 1) != (len(colliders[1]) == 1):
        return False
    return bool(colliders[0] & colliders[1])

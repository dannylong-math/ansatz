"""Converts the units of mechanism files to m, mol, s, J, Pa and K.

All numbers are fractions, so that a converted number is the one that a person would write, without
rounding errors in its last digits.
"""

from __future__ import annotations

import re
from fractions import Fraction

from mechanism import MechanismError

GAS_CONSTANT = Fraction("8.31446261815324")  # [J/(mol K)], exact
_AVOGADRO = Fraction("6.02214076e23")  # [1/mol], exact

# Powers of length, mass, time, amount of substance and temperature.
_LENGTH, _MASS, _TIME = (1, 0, 0, 0, 0), (0, 1, 0, 0, 0), (0, 0, 1, 0, 0)
_QUANTITY, _TEMPERATURE = (0, 0, 0, 1, 0), (0, 0, 0, 0, 1)
_ENERGY, _PRESSURE, _NONE = (2, 1, -2, 0, 0), (-1, 1, -2, 0, 0), (0, 0, 0, 0, 0)
_MOLAR_ENERGY = (2, 1, -2, -1, 0)

_UNITS = {
    "m": (1, _LENGTH), "cm": ("1e-2", _LENGTH), "mm": ("1e-3", _LENGTH), "km": (1000, _LENGTH),
    "kg": (1, _MASS), "g": ("1e-3", _MASS),
    "s": (1, _TIME), "ms": ("1e-3", _TIME), "us": ("1e-6", _TIME), "min": (60, _TIME),
    "hr": (3600, _TIME),
    "mol": (1, _QUANTITY), "gmol": (1, _QUANTITY), "kmol": (1000, _QUANTITY),
    "molec": (1 / _AVOGADRO, _QUANTITY),
    "J": (1, _ENERGY), "kJ": (1000, _ENERGY), "cal": ("4.184", _ENERGY), "kcal": (4184, _ENERGY),
    "erg": ("1e-7", _ENERGY), "eV": ("1.602176634e-19", _ENERGY),
    "Pa": (1, _PRESSURE), "kPa": (1000, _PRESSURE), "MPa": ("1e6", _PRESSURE),
    "bar": ("1e5", _PRESSURE), "mbar": (100, _PRESSURE), "atm": (101325, _PRESSURE),
    "torr": (Fraction(101325, 760), _PRESSURE), "Torr": (Fraction(101325, 760), _PRESSURE),
    "K": (1, _TEMPERATURE), "1": (1, _NONE),
}
_NUMBER = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_FACTOR = r"([*/])([A-Za-z]+|1)(?:\^([+-]?\d{1,2}))?"


def number(text) -> Fraction:
    """The exact value of a number without a unit."""
    if not isinstance(text, str) or not re.fullmatch(_NUMBER, text):
        raise MechanismError(f'"{text}" is not a number')
    if re.fullmatch(r"[+-]?0\d+", text):
        raise MechanismError(f'"{text}" is an octal number for Cantera. Remove the zeros before it')
    # The library calculates with double. Fractions of numbers far outside of it need all memory.
    value = float(text)
    if len(text) > 100 or abs(value) == float("inf") or (
            value == 0 and re.search("[1-9]", re.split("[eE]", text)[0])):
        raise MechanismError(f'"{text[:100]}" is too large, too small or too long for a number')
    return Fraction(text) if value else Fraction(0)


def _parse(text: str):
    """Factor to SI units, and dimensions, of a unit such as cm^3/mol/s."""
    product = "*" + re.sub(r"\s*([*/^])\s*", r"\1", text.strip())
    if not re.fullmatch(f"(?:{_FACTOR})+", product):
        raise MechanismError(f'cannot read the unit "{text}"')
    factor, dimensions = Fraction(1), _NONE
    for operator, name, power in re.findall(_FACTOR, product):
        if name not in _UNITS:
            raise MechanismError(f'unknown unit "{name}"')
        size, powers = _UNITS[name]
        exponent = int(power or 1) * (1 if operator == "*" else -1)
        factor *= Fraction(size) ** exponent
        dimensions = tuple(d + exponent * p for d, p in zip(dimensions, powers))
    return factor, dimensions


class Units:
    """The units of numbers that have none of their own. The first ones are the defaults of Cantera."""

    _DIMENSIONS = {"length": _LENGTH, "mass": _MASS, "time": _TIME, "quantity": _QUANTITY,
                   "energy": _ENERGY, "pressure": _PRESSURE, "temperature": _TEMPERATURE}

    def __init__(self):
        self._names = {"length": "m", "mass": "kg", "time": "s", "quantity": "kmol", "energy": "J",
                       "pressure": "Pa", "temperature": "K"}

    def changed(self, names: dict) -> Units:
        """These units, but with other ones for some kinds of quantities."""
        if not isinstance(names, dict):
            raise MechanismError(f'units have to be a list of names, not "{names}"')
        for kind, name in names.items():
            if not isinstance(name, str):
                raise MechanismError(f'"{name}" is not a unit of {kind}')
            if kind == "activation-energy":
                Units._energy_per_mole(name)
            elif kind not in self._DIMENSIONS:
                raise MechanismError(f'unknown kind of unit "{kind}"')
            elif _parse(name)[1] != self._DIMENSIONS[kind]:
                raise MechanismError(f'"{name}" is not a unit of {kind}')
        result = Units()
        result._names = {**self._names, **names}
        return result

    def _factor(self, kind: str) -> Fraction:
        return _parse(self._names[kind])[0]

    @staticmethod
    def _energy_per_mole(unit: str) -> Fraction:
        factor, dimensions = _parse(unit)
        if dimensions == _TEMPERATURE:
            return factor * GAS_CONSTANT
        if dimensions == _ENERGY:  # of one molecule
            return factor * _AVOGADRO
        if dimensions == _MOLAR_ENERGY:
            return factor
        raise MechanismError(f'"{unit}" is not a unit of an activation energy')

    @staticmethod
    def _split(text):
        """A number, and its unit or an empty text."""
        match = re.fullmatch(f"({_NUMBER})(?:\\s+(.*))?", text) if isinstance(text, str) else None
        if not match:
            raise MechanismError(f'"{text}" is not a number, or one with a unit behind it')
        return number(match[1]), match[2] or ""

    def rate_factor(self, text: str, molecules: int) -> Fraction:
        """The factor A of a rate constant for so many molecules, in m^3, mol and s."""
        value, unit = self._split(text)
        others = molecules - 1
        if not unit:
            volume = self._factor("length") ** 3 / self._factor("quantity")
            return value * volume**others / self._factor("time")
        factor, dimensions = _parse(unit)
        if dimensions != (3 * others, 0, -1, -others, 0):
            raise MechanismError(f'the unit "{unit}" does not fit to a rate constant for '
                                 f"{molecules} molecules")
        return value * factor

    def activation_energy(self, text: str) -> Fraction:
        """An activation energy in J/mol."""
        value, unit = self._split(text)
        unit = unit or self._names.get("activation-energy", "")
        if unit:
            return value * self._energy_per_mole(unit)
        return value * self._factor("energy") / self._factor("quantity")

    def pressure(self, text: str) -> Fraction:
        """A pressure in Pa."""
        value, unit = self._split(text)
        factor, dimensions = _parse(unit or self._names["pressure"])
        if dimensions != _PRESSURE:
            raise MechanismError(f'"{unit}" is not a unit of pressure')
        return value * factor

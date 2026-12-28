"""Reads equations of reactions, such as "H + O2 (+M) <=> HO2 (+M)"."""

from __future__ import annotations

import re
from dataclasses import dataclass

from mechanism import MechanismError

_REVERSIBLE = {"<=>": True, "=": True, "=>": False}


@dataclass(frozen=True)
class Equation:
    text: str  # with single spaces
    reactants: dict  # number of molecules of each species, also of "M"
    products: dict
    reversible: bool
    falloff_collider: str | None  # what is in (+...), "M" or a species


def parse_equation(text) -> Equation:
    """Species can contain nearly any character, so spaces have to separate them from + and <=>."""
    text = " ".join(str(text).split())
    words = text.replace("(+ ", "(+").split()
    arrows = [i for i, word in enumerate(words) if word in _REVERSIBLE]
    if len(arrows) != 1:
        raise MechanismError("cannot read the equation, which needs one of <=>, = and => with "
                             "spaces around it")
    reactants, left_collider = _side(words[:arrows[0]])
    products, right_collider = _side(words[arrows[0] + 1:])
    if left_collider != right_collider or reactants.get("M") != products.get("M"):
        raise MechanismError("M or (+M) has to be the same on both sides")
    if reactants.get("M", 0) > 1:
        raise MechanismError("M can only be there once on each side")
    return Equation(text, reactants, products, _REVERSIBLE[words[arrows[0]]],
                    left_collider)


def _side(words: list) -> tuple:
    collider = None
    if words and words[-1].startswith("(+") and words[-1].endswith(")"):
        collider = words[-1][2:-1]
        words = words[:-1]
    counts = {}
    for term in " ".join(words).split(" + "):
        match = re.fullmatch(r"(?:([+-]?\d{0,9}\.?\d{1,9}|\d{1,9}\.) )?(\S+)", term)
        if not match or match[2] == "+":
            raise MechanismError(f'cannot read "{" ".join(words)}" in the equation')
        count = float(match[1] or 1)
        if count != int(count) or count < 1:
            raise MechanismError(f'"{term}": numbers of molecules have to be 1, 2, 3, ...')
        counts[match[2]] = counts.get(match[2], 0) + int(count)
    return counts, collider

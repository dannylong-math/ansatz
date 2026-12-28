"""Writes a mechanism as a C++ header for ansatz."""

from __future__ import annotations

import re
import textwrap
from decimal import Decimal

from mechanism import (Arrhenius, ChemicallyActivated, Lindemann, Mechanism, MechanismError, Plog,
                       Polynomials, Reaction, Troe)

_WIDTH = 100
_KEEP = "\0"  # a space where no line may end

# Names that a species cannot have: keywords, macros, and what the header itself uses.
_RESERVED = set("""
    alignas alignof and and_eq asm auto bitand bitor bool break case catch char char16_t char32_t
    char8_t class co_await co_return co_yield compl concept const const_cast consteval constexpr
    constinit continue decltype default delete do double dynamic_cast else enum explicit export
    extern false float for friend goto if inline int long mutable namespace new noexcept not not_eq
    nullptr operator or or_eq private protected public register reinterpret_cast requires return
    short signed sizeof static static_assert static_cast struct switch template this thread_local
    throw true try typedef typeid typename union unsigned using virtual void volatile wchar_t while
    xor xor_eq
    EOF INFINITY M NAN NULL ansatz chem eos ideal_gas mechanism reaction species_data species_names
    std
""".split())


def write(mechanism: Mechanism, namespace: str) -> str:
    """The text of the header."""
    mechanism.check()  # once more, as it could have been changed since it was read
    if any(not re.fullmatch(r"[A-Za-z]\w*", part, re.ASCII) or part in _RESERVED
           for part in namespace.split("::")):
        raise MechanismError(f'the header cannot use the namespace "{namespace}". Choose one with '
                             "--namespace")
    names = cpp_names([species.name for species in mechanism.species])
    count = len(names)
    lines = [
        *_comment(f"{_checked(mechanism.source)}: {count} species and {len(mechanism.reactions)} "
                  "reactions, in SI units."),
        "//",
        "// Written by tools/mechanism/convert.py of ansatz. Run it again instead of changing this file.",
        "#pragma once",
        "",
        *_includes(mechanism),
        "",
        f"namespace {namespace} {{",
        "",
        "namespace chem = ::ansatz::chem;",
        "namespace eos = ::ansatz::eos;",
        "",
        "// Names of the species in the source, in the order of the concentrations.",
        f"inline constexpr std::array<std::string_view, {count}> species_names{{",
        *_wrap(", ".join(f'"{name}"'.replace(" ", _KEEP) for name in names) + "};", "    ", "    "),
        "",
        "// The species for equations.",
        *(f"inline constexpr chem::Species<{i}, {count}> {cpp};"
          + (f"  // {name}" if name != cpp else "") for i, (name, cpp) in enumerate(names.items())),
        "",
        *_species_data(mechanism.species),
        "",
        "// The gas without interactions of its molecules.",
        "inline auto ideal_gas() { return eos::EquationOfState{eos::"
        + f"{_model(mechanism.species)}{{species_data}}}}; }}",
        "",
        "inline auto mechanism() {",
        "  using chem::M;",
        "  using chem::reaction;",
        "  return chem::Mechanism{",
    ]
    if not any(reaction.third_body != "none" for reaction in mechanism.reactions):
        lines.remove("  using chem::M;")
    for reaction in mechanism.reactions:
        lines += _comment(reaction.equation, "      ")
        lines += _reaction(reaction, names)
    lines += ["  };", "}", "", f"}}  // namespace {namespace}", ""]
    return "\n".join(lines)


def cpp_names(names) -> dict:
    """A different C++ name for each species. Those that are valid stay as they are."""
    def is_valid(name):
        return (re.fullmatch(r"[A-Za-z]\w*", name, re.ASCII) and "__" not in name
                and name not in _RESERVED)

    result = {_checked(name): name if is_valid(name) else None for name in names}
    used = {name for name in names if is_valid(name)}
    for name, cpp in result.items():
        if cpp is not None:
            continue
        base = re.sub(r"\+$", "_plus", re.sub(r"\*$", "_star", re.sub(r"(?<=\w)-$", "_minus", name)))
        base = re.sub(r"[^A-Za-z0-9]+", "_", base).strip("_") or "species"
        if base[0].isdigit():
            base = "_" + base  # not reserved inside a namespace
        cpp, i = base, 1
        while cpp in used or cpp in _RESERVED:
            i += 1
            cpp = f"{base}_{i}"
        result[name] = cpp
        used.add(cpp)
    return result


def number(value) -> str:
    """The shortest text that gives the same double."""
    sign, digits, exponent = Decimal(repr(float(value))).normalize().as_tuple()
    text = "".join(map(str, digits))
    power = len(text) + exponent - 1  # of the first digit
    if text == "0":
        return "0"
    if -4 <= power < 0:
        text = "0." + "0" * (-power - 1) + text
    elif 0 <= power < 4 or (4 <= power < 7 and exponent <= 0 and len(text) > 2):
        text = (text + "0" * max(exponent, 0) if exponent >= 0
                else f"{text[:power + 1]}.{text[power + 1:]}")
    else:
        text = text[0] + ("." + text[1:] if text[1:] else "") + f"e{power}"
    return "-" * sign + text


def _checked(text: str) -> str:
    """Text for comments and strings, which it must not be able to end or to continue."""
    if re.search(r'["\\\x00-\x1f\x7f\ud800-\udfff]', text):
        raise MechanismError(f"{text!r} contains a character that is not supported in names")
    return text


def _wrap(code: str, indent: str, next_indent: str) -> list:
    """Breaks code into lines at spaces."""
    lines = textwrap.wrap(code, _WIDTH, initial_indent=indent, subsequent_indent=next_indent,
                          break_long_words=False, break_on_hyphens=False)
    return [line.replace(_KEEP, " ") for line in lines]


def _comment(text: str, indent: str = "") -> list:
    return textwrap.wrap(text, _WIDTH, initial_indent=indent + "// ",
                         subsequent_indent=indent + "// ", break_long_words=False,
                         break_on_hyphens=False)


def _includes(mechanism: Mechanism) -> list:
    rates = [reaction.rate for reaction in mechanism.reactions]
    headers = ["chem/equation.hpp", "chem/mechanism.hpp", "eos/equation_of_state.hpp",
               "eos/nasa_9.hpp" if _model(mechanism.species) == "Nasa9" else "eos/nasa_7.hpp"]
    if any(isinstance(rate, Arrhenius) for rate in rates):
        headers.append("chem/arrhenius.hpp")
    if any(isinstance(rate, (Lindemann, ChemicallyActivated)) for rate in rates):
        headers.append("chem/falloff.hpp")
    if any(isinstance(rate, Plog) for rate in rates):
        headers.append("chem/plog.hpp")
    return [*(f"#include <ansatz/{header}>" for header in sorted(headers)), "", "#include <array>",
            "#include <string_view>"]


def _list(values) -> str:
    return "{" + ", ".join(map(number, values)) + "}"


# Thermodynamic data


def _model(species: list) -> str:
    return "Nasa7" if all(one.thermo.model == "NASA7" for one in species) else "Nasa9"


def _species_data(species: list) -> list:
    model = _model(species)
    ranges = 2 if model == "Nasa7" else max(len(one.thermo.coefficients) for one in species)
    kind = "Nasa7Species" if model == "Nasa7" else f"Nasa9Species<{ranges}>"
    lines = [f"inline constexpr std::array<eos::{kind}, {len(species)}> species_data{{{{"]
    for one in species:
        thermo = _with_ranges(one.thermo, ranges)
        rows = thermo.coefficients
        if model == "Nasa9" and thermo.model == "NASA7":  # the same without the first two terms
            rows = [(0, 0, *row) for row in rows]
        lines.append(f"    // {one.name}")
        lines += [f"    {{.molar_mass = {number(one.molar_mass)},",
                  f"     .reference_pressure = {number(thermo.reference_pressure)},",
                  f"     .temperatures = {_list(thermo.temperatures)},"]
        for i, row in enumerate(rows):
            start = "     .coefficients = {{" if i == 0 else " " * 23
            end = "}}}," if i == len(rows) - 1 else ","
            lines += _wrap(_list(row) + end, start, " " * 24)
    return [*lines, "}};"]


def _with_ranges(thermo: Polynomials, count: int) -> Polynomials:
    """The same data with more ranges, as eos needs equally many for all species."""
    temperatures, coefficients = list(thermo.temperatures), list(thermo.coefficients)
    while len(coefficients) < count:
        low, high = temperatures[-2:]
        # Most tables have a boundary at 1000 K.
        temperatures.insert(-1, 1000 if low < 1000 < high else (low + high) / 2)
        coefficients.append(coefficients[-1])
    return Polynomials(thermo.model, thermo.reference_pressure, tuple(temperatures),
                       tuple(coefficients))


# Reactions


def _reaction(reaction: Reaction, names: dict) -> list:
    end = {"none": "", "collision": " + M", "falloff": " (+M)"}[reaction.third_body]
    sides = [" + ".join(names[name] if count == 1 else f"{count} * {names[name]}"
                        for name, count in side.items()) + end
             for side in (reaction.reactants, reaction.products)]
    equation = f"      reaction<{sides[0]} {'<=>' if reaction.reversible else '>='} {sides[1]}>("
    start, items, stop = _rate(reaction.rate)
    efficiencies = "{" + ", ".join(f"{{{names[name]},{_KEEP}{number(value)}}}"
                                   for name, value in reaction.efficiencies.items()) + "}),"
    stop += ", " if reaction.efficiencies else "),"

    line = equation + start + ", ".join(items) + stop
    if reaction.efficiencies:
        line += efficiencies.replace(_KEEP, " ")
    if len(line) <= _WIDTH:
        return [line]
    lines = _wrap(equation, "", " " * 10)
    line = " " * 10 + start + ", ".join(items) + stop.rstrip()
    if len(line) <= _WIDTH:
        lines.append(line)
    else:
        first = " " * 10 + start
        lines += [first + items[0] + ",", *(" " * len(first) + item + "," for item in items[1:])]
        lines[-1] = lines[-1][:-1] + stop.rstrip()
    return lines + (_wrap(efficiencies, " " * 10, " " * 11) if reaction.efficiencies else [])


def _rate(rate) -> tuple:
    """The code of a rate constant: its start, parts that can be on lines of their own, its end."""
    if isinstance(rate, ChemicallyActivated):
        start, items, stop = _rate(rate.falloff)
        return "chem::ChemicallyActivated(" + start, items, stop + ")"
    if isinstance(rate, Arrhenius):
        return "chem::Arrhenius(", [_arrhenius(rate)], ")"
    if isinstance(rate, Plog):
        return "chem::Plog({", [_arrhenius(row, p) for p, row in rate.rows], "})"
    items = [f".low = {_arrhenius(rate.low)}", f".high = {_arrhenius(rate.high)}"]
    if not isinstance(rate, Troe):
        return "chem::Lindemann({", items, "})"
    last = {"a": rate.a, "T3": rate.T3, "T1": rate.T1, "T2": rate.T2}
    return "chem::Troe({", [*items, _fields(last)], "})"


def _arrhenius(rate: Arrhenius, p=None) -> str:
    return "{" + _fields({"p": p, "A": rate.A, "b": rate.b or None, "Ea": rate.Ea or None}) + "}"


def _fields(values: dict) -> str:
    """.a = 1, .b = 2, without those that are None."""
    return ", ".join(f".{name} = {number(x)}" for name, x in values.items() if x is not None)

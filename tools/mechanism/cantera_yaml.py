"""Reads mechanisms in the YAML format of Cantera.

The reader knows the keywords that it supports, and those that it can ignore, which are listed
below. It stops at all others and names them, as skipping one could change the chemistry.
"""

from __future__ import annotations

import contextlib
import pathlib
from fractions import Fraction

import yaml

from elements import WEIGHTS
from mechanism import Mechanism, MechanismError, Polynomials, Species
from units import Units, number

# What has no influence on the rates of an ideal gas. Everything else has to be known.
IGNORED_IN_FILE = {"description", "generator", "input-files", "cantera-version", "git-commit",
                   "date", "note"}
IGNORED_IN_PHASE = {"elements", "transport", "state", "note"}
IGNORED_IN_SPECIES = {"transport", "equation-of-state", "critical-parameters", "note"}
IGNORED_IN_THERMO = {"note"}


class _Loader(yaml.BaseLoader):
    """Leaves all values as text. YAML would read the species NO as false."""

    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            keys = [key.value for key, _ in node.value]
            twice = next(key for key in keys if keys.count(key) > 1)
            raise yaml.constructor.ConstructorError(
                None, None, f'the keyword "{twice}" is there twice', node.start_mark)
        return result


def read(path, phase: str | None = None) -> Mechanism:
    """The mechanism of a phase, which has to be named if the file has several."""
    path = pathlib.Path(path)
    with _named(path.name):
        try:
            file = yaml.load(path.read_text(encoding="utf-8"), _Loader)
        except (yaml.YAMLError, UnicodeDecodeError) as error:
            raise MechanismError(f"cannot read this as YAML: {error}") from error
        except RecursionError as error:
            raise MechanismError("too many lists are nested in each other") from error
        mechanism = _Reader(file, path.name).mechanism(phase)
        mechanism.check()
        return mechanism


@contextlib.contextmanager
def _named(where: str):
    """Puts a name in front of the messages of all errors."""
    try:
        yield
    except MechanismError as error:
        raise MechanismError(f"{where}: {error}") from error


def _as_name(node, what: str) -> str:
    if not isinstance(node, str):
        raise MechanismError(f'"{node}" is not the name of {what}')
    return node


def _as_list(node, what: str) -> list:
    if not isinstance(node, list):
        raise MechanismError(f"{what} has to be a list")
    return node


class _Reader:
    def __init__(self, file, source: str):
        if not isinstance(file, dict):
            raise MechanismError("this is not a file of Cantera")
        self.file = file
        self.source = source
        self.units = Units().changed(file.get("units", {}))
        self.notices = []
        self.ignored = {}  # how often each keyword was ignored

    def mechanism(self, phase_name: str | None) -> Mechanism:
        phase = self.phase(phase_name)
        self.check_sections()
        species = self.species(phase)
        for (keyword, where), count in self.ignored.items():
            self.notices.append(f'ignored "{keyword}" of {where.format(count)}')
        return Mechanism(self.source, species, self.notices)

    def keywords(self, node, required: set, optional: set, ignored: set, where: str) -> None:
        """Stops at unknown and missing keywords, and counts those that are ignored."""
        if not isinstance(node, dict):
            raise MechanismError(f'"{node}" should be a list of keywords with values')
        for keyword in node:
            if keyword in ignored:
                self.ignored[keyword, where] = self.ignored.get((keyword, where), 0) + 1
            elif keyword not in required | optional:
                raise MechanismError(f'unknown keyword "{keyword}"')
        for keyword in sorted(required):
            if keyword not in node:
                raise MechanismError(f'the keyword "{keyword}" is missing')

    def section(self, name: str) -> list:
        """The entries of a list in the file, each with its units."""
        if "/" in name:
            raise MechanismError(f'"{name}" is in another file, which is not supported')
        if name not in self.file:
            raise MechanismError(f'there is no section "{name}"')
        entries = _as_list(self.file[name], f'the section "{name}"')
        units = self.units
        if entries and isinstance(entries[0], dict) and set(entries[0]) == {"units"}:
            units = units.changed(entries[0]["units"])
            entries = entries[1:]
        for entry in entries:
            if not isinstance(entry, dict):
                raise MechanismError(f'"{entry}" in the section "{name}" has no keywords')
        return [(entry, units.changed(entry.get("units", {}))) for entry in entries]

    def phase(self, wanted: str | None) -> dict:
        phases = {_as_name(phase.get("name"), "a phase"): phase for phase, _ in self.section("phases")}
        names = ", ".join(phases)
        if wanted is None and len(phases) != 1:
            raise MechanismError(f"choose one of the phases {names} with --phase")
        if wanted is not None and wanted not in phases:
            raise MechanismError(f'there is no phase "{wanted}", only {names}')
        phase = phases[wanted] if wanted else next(iter(phases.values()))
        others = [name for name in phases if phases[name] is not phase]
        if others:
            self.notices.append(f"phases that were not chosen: {', '.join(others)}")
        with _named(f'phase "{phase.get("name")}"'):
            # First, as other kinds of phases also have other keywords.
            if phase.get("thermo") != "ideal-gas":
                raise MechanismError(f'its model is "{phase.get("thermo")}". Only an ideal gas '
                                     "(ideal-gas) is supported")
            if "kinetics" not in phase:
                raise MechanismError("it has no kinetics, so there are no reactions to convert")
            if phase["kinetics"] != "gas":
                raise MechanismError(f'kinetics "{phase["kinetics"]}" is not supported, only gas')
            self.keywords(phase, {"name", "thermo", "kinetics"}, {"species", "reactions", "units"},
                          IGNORED_IN_PHASE, "the phase")
        return phase

    def sections_of(self, phase: dict, keyword: str) -> list:
        """What a phase says about its species or reactions: pairs of a section and a choice."""
        choice = phase.get(keyword, "all")
        if isinstance(choice, str):
            return [(keyword, choice)]
        pairs = []
        for item in _as_list(choice, f'"{keyword}"'):
            if isinstance(item, dict):
                pairs += item.items()
            elif keyword == "species":  # names in the section with the usual name
                pairs.append((keyword, [item]))
            else:
                pairs.append((_as_name(item, "a section"), "all"))
        return pairs

    def check_sections(self) -> None:
        """Stops at parts of the file that neither the reader nor any phase knows."""
        known = {"units", "phases", "species", "reactions", "elements"}
        for phase, _ in self.section("phases"):
            for keyword in ("species", "reactions"):
                known |= {section for section, _ in self.sections_of(phase, keyword)}
        self.keywords(self.file, set(), known, IGNORED_IN_FILE, "the file")

    def species(self, phase: dict) -> list:
        chosen, left_out = [], []
        with _named(f'phase "{phase["name"]}"'):
            for name, choice in self.sections_of(phase, "species"):
                entries = self.section(name)
                if choice == "all":
                    chosen += entries
                    continue
                for wanted in _as_list(choice, f'the choice of species in "{name}"'):
                    found = [entry for entry in entries if entry[0].get("name") == wanted]
                    if len(found) != 1:
                        raise MechanismError(f'"{name}" has {len(found)} species "{wanted}"')
                    chosen += found
        used = {id(entry) for entry, _ in chosen}
        for name in dict.fromkeys(name for name, _ in self.sections_of(phase, "species")):
            left_out += [str(e.get("name")) for e, _ in self.section(name) if id(e) not in used]
        if left_out:
            self.notices.append(f"species not in phase {phase['name']}: {', '.join(left_out)}")
        return [self.one_species(entry, units) for entry, units in chosen]

    def one_species(self, node: dict, units: Units) -> Species:
        name = node.get("name")
        with _named(f'species "{name}"'):
            self.keywords(node, {"name", "composition", "thermo"}, {"units"}, IGNORED_IN_SPECIES,
                          "{} species")
            composition = node["composition"]
            if not isinstance(name, str) or not isinstance(composition, dict):
                raise MechanismError("it needs a name and a composition")
            composition = {element: number(count) for element, count in composition.items()}
            mass = sum((self.atomic_weight(element) * count
                        for element, count in composition.items()), Fraction(0))
            return Species(name, composition, mass / 1000, self.thermo(node["thermo"], units))

    def atomic_weight(self, element: str) -> Fraction:
        """In g/mol. The file can have elements of its own, such as isotopes."""
        for entry, _ in self.section("elements") if "elements" in self.file else []:
            if entry.get("symbol") == element:
                with _named(f'element "{element}"'):
                    self.keywords(entry, {"symbol", "atomic-weight"}, set(),
                                  {"atomic-number", "entropy298"}, "{} elements")
                    return number(entry["atomic-weight"])
        if element not in WEIGHTS:
            raise MechanismError(f'the atomic weight of the element "{element}" is unknown')
        return Fraction(WEIGHTS[element])

    def thermo(self, node, units: Units) -> Polynomials:
        model = node.get("model") if isinstance(node, dict) else node
        if model not in ("NASA7", "NASA9"):
            raise MechanismError(f'thermodynamic data of the model "{model}" are not supported, '
                                 "only NASA7 and NASA9")
        self.keywords(node, {"model", "temperature-ranges", "data"}, {"reference-pressure", "units"},
                      IGNORED_IN_THERMO, "the data of {} species")
        temperatures = _as_list(node["temperature-ranges"], "temperature-ranges")
        ranges = [_as_list(numbers, "a range of data") for numbers in _as_list(node["data"], "data")]
        pressure = units.changed(node.get("units", {})).pressure(
            node.get("reference-pressure", "101325 Pa"))
        return Polynomials(model, pressure, tuple(number(T) for T in temperatures),
                           tuple(tuple(number(x) for x in numbers) for numbers in ranges))

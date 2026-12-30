"""Builds small Cantera files for the tests of tools/mechanism."""

import pathlib
import sys
import tempfile
import textwrap
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "mechanism"))

import cantera_yaml  # noqa: E402
from mechanism import MechanismError  # noqa: E402

HEAD = """
units: {length: cm, quantity: mol, activation-energy: cal/mol}
phases:
- name: gas
  thermo: ideal-gas
  kinetics: gas
"""
THERMO = "{model: NASA7, temperature-ranges: [200, 6000], data: [[2.5, 0, 0, 0, 0, 1e4, 1]]}"


def species(**compositions):
    """The section `species`, with the same made-up thermodynamic data for all."""
    return "species:\n" + "".join(
        f"- {{name: {name}, composition: {atoms}, thermo: {THERMO}}}\n"
        for name, atoms in compositions.items())


class ReaderTest(unittest.TestCase):
    """Reads files that are written as text."""

    def read(self, text, phase=None):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "small.yaml"
            path.write_text(textwrap.dedent(text), encoding="utf-8")
            return cantera_yaml.read(path, phase)

    def assert_stops(self, text, *parts, phase=None):
        """The reader has to stop, with a message that contains all parts."""
        with self.assertRaises(MechanismError) as caught:
            self.read(text, phase)
        for part in parts:
            self.assertIn(part, str(caught.exception))

"""Lets the tests import the modules in tools/mechanism."""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "mechanism"))

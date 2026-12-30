#!/usr/bin/env python3
"""Turns a file with a chemical mechanism into a C++ header for ansatz.

    python3 tools/mechanism/convert.py h2o2.yaml --phase ohmech -o h2o2.hpp

It needs Python 3.9 or newer and PyYAML. Files are in the YAML format of Cantera; those of CHEMKIN
can be converted to it with ck2yaml, which is a part of Cantera.

The tool consists of a reader for each format (cantera_yaml.py), a description of a mechanism that
does not depend on the format (mechanism.py), and one writer (cpp_header.py).
"""

import argparse
import pathlib
import re
import sys

try:
    import cantera_yaml
except ModuleNotFoundError as missing:
    if missing.name != "yaml":
        raise
    sys.exit("error: PyYAML is missing. Install it with: python3 -m pip install pyyaml")
import cpp_header
from mechanism import MechanismError

READERS = {".yaml": cantera_yaml.read, ".yml": cantera_yaml.read}


def write_file(path: pathlib.Path, text: str) -> None:
    """Writes the whole file, or leaves what is there if that fails."""
    if path.exists() and not path.is_file():  # such as /dev/stdout
        path.write_text(text, encoding="utf-8")
        return
    path = path.resolve()  # a link stays one
    part = path.with_name(path.name + ".part")
    try:
        part.write_text(text, encoding="utf-8")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Turns a file with a chemical mechanism into a C++ header for ansatz. Stops at "
        "everything in the file that it does not know.")
    parser.add_argument("file", type=pathlib.Path, help="in the YAML format of Cantera")
    parser.add_argument("--phase", help="needed if the file has several")
    parser.add_argument("--namespace", help="of the header, by default the name of the file")
    parser.add_argument("-o", "--output", type=pathlib.Path, help="by default the terminal")
    options = parser.parse_args()
    try:
        if options.file.suffix not in READERS:
            raise MechanismError(f'files with the ending "{options.file.suffix}" are not supported')
        if options.output and options.output.exists() and options.output.samefile(options.file):
            raise MechanismError(f'the header would overwrite the mechanism "{options.output}"')
        mechanism = READERS[options.file.suffix](options.file, options.phase)
        namespace = options.namespace or re.sub(r"\W+", "_", options.file.stem, flags=re.ASCII)
        header = cpp_header.write(mechanism, namespace)
        if options.output:
            write_file(options.output, header)
        else:
            print(header, end="")
    except (MechanismError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for notice in mechanism.notices:
        print(notice, file=sys.stderr)
    print(f"{len(mechanism.species)} species and {len(mechanism.reactions)} reactions",
          file=sys.stderr)
    if len(mechanism.reactions) > 500:
        print("Compiling so many reactions can need more than 5 GB of memory", file=sys.stderr)
    one_way = sum(not reaction.reversible for reaction in mechanism.reactions)
    if one_way:
        print(f"{one_way} of them run in only one direction. They do not stop in chemical "
              "equilibrium, and can consume entropy", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

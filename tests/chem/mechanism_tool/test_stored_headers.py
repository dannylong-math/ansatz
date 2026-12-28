from support import ROOT, ReaderTest

import cantera_yaml
import cpp_header

FOLDER = ROOT / "tests" / "chem" / "mechanism_files"


class StoredHeadersTest(ReaderTest):
    maxDiff = None

    def test_they_are_what_the_tool_writes_today(self):
        for name, phase in ("h2o2", "ohmech"), ("all_kinds", None):
            with self.subTest(name=name):
                mechanism = cantera_yaml.read(FOLDER / f"{name}.yaml", phase)
                self.assertEqual(cpp_header.write(mechanism, name),
                                 (FOLDER / f"{name}.hpp").read_text(encoding="utf-8"),
                                 "Write the header again, see README.md next to it")

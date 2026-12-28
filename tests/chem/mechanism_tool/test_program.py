import pathlib
import subprocess
import sys
import tempfile

from support import HEAD, ROOT, ReaderTest, species

SPECIES = HEAD + species(H="{H: 1}", O2="{O: 2}", O="{O: 1}", OH="{O: 1, H: 1}", HO2="{H: 1, O: 2}")
CONVERT = ROOT / "tools" / "mechanism" / "convert.py"


class ProgramTest(ReaderTest):
    def run_tool(self, text, *options):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "h2-o2.yaml"
            path.write_text(text, encoding="utf-8")
            output = pathlib.Path(folder) / "out.hpp"
            done = subprocess.run([sys.executable, "-B", str(CONVERT), str(path), "-o", str(output),
                                   *options], capture_output=True, text=True, check=False)
            return done, output.read_text(encoding="utf-8") if output.exists() else None

    TEXT = SPECIES + "reactions: [{equation: 2 O <=> O2, note: x, rate-constant: [1, 0, 0]}]"

    def test_writes_a_header_and_says_what_it_ignored(self):
        done, header = self.run_tool(self.TEXT)
        self.assertEqual((done.returncode, done.stdout), (0, ""))
        self.assertIn('ignored "note" of 1 reactions', done.stderr)
        self.assertIn("5 species and 1 reactions", done.stderr)
        self.assertNotIn("one direction", done.stderr)
        self.assertIn("1 of them run in only one direction",
                      self.run_tool(self.TEXT.replace("<=>", "=>"))[0].stderr)
        self.assertIn("namespace h2_o2 {", header)
        self.assertEqual(self.run_tool(self.TEXT, "-o", "/dev/stdout")[0].stdout, header)
        self.assertIn("namespace mine {", self.run_tool(self.TEXT, "--namespace", "mine")[1])

    def test_warns_of_the_memory_for_large_mechanisms(self):
        reaction = "- {equation: 2 O <=> O2, duplicate: true, rate-constant: [1, 0, 0]}\n"
        for count, expected in (500, False), (501, True):
            done, header = self.run_tool(SPECIES + "reactions:\n" + reaction * count)
            self.assertIsNotNone(header)
            self.assertEqual("GB of memory" in done.stderr, expected)

    def test_writes_nothing_if_it_stops(self):
        for text, options, message in [
                (self.TEXT.replace("note", "colour"), [], 'reaction 1 "2 O <=> O2": unknown keyword "colour"'),
                (self.TEXT, ["--namespace", "a b"], '"a b"'), (self.TEXT, ["--namespace", "int"], '"int"')]:
            done, header = self.run_tool(text, *options)
            self.assertEqual((done.returncode, header), (1, None))
            self.assertIn(message, done.stderr)
            self.assertNotIn("Traceback", done.stderr)
            self.assertEqual("--namespace" in done.stderr, bool(options))
        done = subprocess.run([sys.executable, "-B", str(CONVERT), "missing.yaml"],
                              capture_output=True, text=True, check=False)
        self.assertEqual(done.returncode, 1)
        self.assertNotIn("Traceback", done.stderr)

    def test_never_overwrites_the_mechanism(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "same.yaml"
            path.write_text(self.TEXT, encoding="utf-8")
            link = pathlib.Path(folder) / "link.hpp"
            link.symlink_to(path)
            for output in path, path.parent / "." / "same.yaml", link:
                done = subprocess.run([sys.executable, "-B", str(CONVERT), str(path), "-o", str(output)],
                                      capture_output=True, text=True, check=False)
                self.assertEqual(done.returncode, 1)
                self.assertIn("would overwrite", done.stderr)
                self.assertEqual(path.read_text(encoding="utf-8"), self.TEXT)

    def test_a_failed_write_keeps_the_old_header(self):
        # The header has more bytes than the program may write into a file.
        program = ("import resource, runpy, signal, sys; signal.signal(signal.SIGXFSZ, signal.SIG_IGN); "
                   "resource.setrlimit(resource.RLIMIT_FSIZE, (1000, 1000)); sys.argv = sys.argv[1:]; "
                   f"sys.path.insert(0, {str(CONVERT.parent)!r}); "
                   "runpy.run_path(sys.argv[0], run_name='__main__')")
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "small.yaml"
            path.write_text(self.TEXT, encoding="utf-8")
            output = pathlib.Path(folder) / "out.hpp"
            output.write_text("old", encoding="utf-8")
            done = subprocess.run([sys.executable, "-B", "-c", program, str(CONVERT), str(path), "-o",
                                   str(output)], capture_output=True, text=True, check=False)
            self.assertEqual(done.returncode, 1, done.stderr)
            self.assertNotIn("Traceback", done.stderr)
            self.assertEqual(output.read_text(encoding="utf-8"), "old")
            self.assertEqual(len(list(pathlib.Path(folder).iterdir())), 2)

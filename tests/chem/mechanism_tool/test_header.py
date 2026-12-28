import dataclasses
import tempfile
from random import Random

from support import HEAD, ReaderTest, species

import cpp_header
from mechanism import MechanismError

RATE = "rate-constant: {A: 2.6e14, b: 0, Ea: 16800}"
LIMITS = "low-P-rate-constant: {A: 2.3e18, b: -0.9, Ea: -1700}, high-P-rate-constant: {A: 7.4e13, b: 0, Ea: 0}"
SPECIES = HEAD + species(H="{H: 1}", O2="{O: 2}", O="{O: 1}", OH="{O: 1, H: 1}", HO2="{H: 1, O: 2}")


class HeaderTest(ReaderTest):
    def header(self, text, namespace="test"):
        return cpp_header.write(self.read(text), namespace)

    def assert_reaction(self, equation, rest, *code):
        """The code of a reaction, without the line breaks that keep lines short."""
        header = self.header(f"{SPECIES}reactions:\n- {{equation: {equation}, {rest}}}\n")
        self.assertIn(f"      // {equation}\n", header)
        self.assertIn(" ".join(code), " ".join(header.split()).replace("( ", "("))

    def names(self, *names):
        return list(cpp_header.cpp_names(names).values())

    def test_reactions(self):
        self.assert_reaction("H + O2 <=> O + OH", RATE,
                             "reaction<H + O2 <=> O + OH>(chem::Arrhenius({.A = 2.6e8, .Ea = 70291.2}))")
        self.assert_reaction("H + O2 => O + OH", RATE, "reaction<H + O2 >= O + OH>(chem::Arrhenius(")
        self.assert_reaction("H + O + M <=> OH + M", RATE + ", efficiencies: {O2: 0.4, O: 0}",
                             "reaction<H + O + M <=> OH + M>(chem::Arrhenius({.A = 260, .Ea = 70291.2}),",
                             "{{O2, 0.4}, {O, 0}})")
        self.assert_reaction("2 O (+M) <=> O2 (+M)", "type: falloff, " + LIMITS,
                             "reaction<2 * O (+M) <=> O2 (+M)>(chem::Lindemann({.low = {.A = 2.3e6,",
                             ".b = -0.9, .Ea = -7112.8}, .high = {.A = 7.4e7}}))")
        self.assert_reaction(
            "H + O2 (+M) <=> HO2 (+M)",
            "type: falloff, " + LIMITS + ", Troe: {A: 0.7, T3: 1e-30, T1: 1756, T2: 5182}",
            ".high = {.A = 7.4e7}, .a = 0.7, .T3 = 1e-30, .T1 = 1756, .T2 = 5182})")
        self.assert_reaction("H + O2 (+M) <=> O + OH (+M)", "type: chemically-activated, " + LIMITS,
                             "chem::ChemicallyActivated(chem::Lindemann({.low = {.A = 2.3e12,")
        self.assert_reaction("H + O2 <=> O + OH", """type: pressure-dependent-Arrhenius,
                             rate-constants: [{P: 1 atm, A: 1e12, b: 1, Ea: 0}]""",
                             "chem::Plog({{.p = 101325, .A = 1e6, .b = 1}})")

    def test_numbers_are_short_and_exact(self):
        cases = {"0.000123": 1.23e-4, "-1.23e-5": -1.23e-5, "0": 0.0, "300": 300, "3500": 3500,
                 "101325": 101325, "1e4": 1e4, "70291.2": 70291.2, "-7112.8": -7112.8,
                 "1234567.5": 1234567.5, "1.2345678e7": 12345678, "0.1": 0.1, "2.5": 2.5}
        self.assertEqual({cpp_header.number(value): value for value in cases.values()}, cases)
        random = Random(1)
        for _ in range(2000):
            value = float(f"{random.uniform(-10, 10):.{random.randrange(17)}f}e{random.randrange(-40, 40)}")
            self.assertEqual(float(cpp_header.number(value)), value)

    def test_names_that_are_not_names_in_cpp(self):
        self.assertEqual(self.names("CH2(S)", "1-C4H8", "NO+", "e-", "CH2*", "H2O", "a,b--c"),
                         ["CH2_S", "_1_C4H8", "NO_plus", "e_minus", "CH2_star", "H2O", "a_b_c"])
        self.assertEqual(self.names("int", "mechanism", "NULL", "é", "--"),
                         ["int_2", "mechanism_2", "NULL_2", "species", "species_2"])

    def test_names_that_clash_after_renaming(self):
        # A name that needs no change keeps it, also if it comes last.
        self.assertEqual(self.names("C4H8-1", "C4H8(1)", "C4H8_1"),
                         ["C4H8_1_2", "C4H8_1_3", "C4H8_1"])

    def test_names_that_could_end_a_string_or_continue_a_comment(self):
        for name in ('H"', "H\\", "H\n", "H\ud800"):
            with self.assertRaises(MechanismError):
                self.names(name)

    def test_checks_a_description_that_was_changed(self):
        mechanism = self.read(SPECIES + "reactions: [{equation: 2 O <=> O2, rate-constant: [1, 0, 0]}]")
        rate = dataclasses.replace(mechanism.reactions[0].rate, A=-1)
        mechanism.reactions[0] = dataclasses.replace(mechanism.reactions[0], rate=rate)
        with self.assertRaisesRegex(MechanismError, "2 O <=> O2.*negative"):
            cpp_header.write(mechanism, "test")

    def test_species(self):
        rate = "reactions: [{equation: 2 O <=> O2, rate-constant: {A: 1, b: 0, Ea: 0}}]"
        header = self.header(SPECIES + rate)
        self.assertIn('species_names{\n    "H", "O2", "O", "OH", "HO2"};', header)
        self.assertIn("inline constexpr chem::Species<1, 5> O2;\n", header)
        # One range becomes two with the same numbers.
        self.assertIn(".temperatures = {200, 1000, 6000}", header)
        numbers = "{2.5, 0, 0, 0, 0, 1e4, 1}"
        self.assertIn(f"{{{{{numbers}, {numbers}}}}}", " ".join(header.split()))
        nasa_9 = ("model: NASA9, reference-pressure: 1 bar, temperature-ranges: [200, 1000, 3000, 5000],"
                  " data: [[1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 5, 6, 7, 8, 9]]")
        old = "model: NASA7, temperature-ranges: [200, 6000], data: [[2.5, 0, 0, 0, 0, 1e4, 1]]"
        header = self.header((SPECIES + rate).replace(old, nasa_9, 1))
        self.assertIn("std::array<eos::Nasa9Species<3>, 5>", header)
        self.assertIn(".temperatures = {200, 1000, 3000, 5000}", header)
        self.assertIn(".temperatures = {200, 1000, 3500, 6000}", header)
        self.assertIn("{0, 0, 2.5, 0, 0, 0, 0, 1e4, 1}", header)

    def test_lines_are_short_and_name_the_file(self):
        rest = ", efficiencies: {O2: 0.4, O: 3.25, OH: 1.125, H: 4.5, HO2: 1.75}"
        text = f"{SPECIES}reactions:\n- {{equation: H + O + M <=> OH + M, {RATE + rest}}}\n"
        header = self.header(text, "group::small")
        self.assertLessEqual(max(map(len, header.splitlines())), 100)
        self.assertIn("small.yaml, phase gas", header)
        self.assertIn("namespace group::small {", header)
        self.assertNotIn(tempfile.gettempdir(), header)
        self.assertEqual(header, self.header(text, "group::small"))

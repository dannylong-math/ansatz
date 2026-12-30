import unittest

import support  # noqa: F401
from equations import parse_equation
from mechanism import MechanismError


class EquationsTest(unittest.TestCase):
    def test_species_with_unusual_names(self):
        equation = parse_equation("CH2(S) + 2 NO+  +  1-C4H8 (+N2*) => 3. a,b + E- (+N2*)")
        self.assertEqual(equation.text, "CH2(S) + 2 NO+ + 1-C4H8 (+N2*) => 3. a,b + E- (+N2*)")
        self.assertEqual(equation.reactants, {"CH2(S)": 1, "NO+": 2, "1-C4H8": 1})
        self.assertEqual(equation.products, {"a,b": 3, "E-": 1})
        self.assertEqual(equation.falloff_collider, "N2*")
        self.assertFalse(equation.reversible)

    def test_molecules_of_one_species_are_added(self):
        equation = parse_equation("H + 2 H + M = H2 + H + M")
        self.assertEqual(equation.reactants, {"H": 3, "M": 1})
        self.assertTrue(equation.reversible)
        self.assertIsNone(equation.falloff_collider)

    def test_a_space_in_the_parentheses(self):
        self.assertEqual(parse_equation("H (+ M) <=> H (+M)").falloff_collider, "M")
        self.assertEqual(parse_equation("H (+ M) <=> H (+M)").text, "H (+ M) <=> H (+M)")

    def test_stops_at_what_it_cannot_read(self):
        for text in (None, "", "H + H", "H+H<=>H2", "H <=> H <=> H", "H + <=> H", "<=> H",
                     "H H <=> H2", "0.5 H <=> H", "0 H <=> H", "-1 H <=> H", "2 M + H <=> H + 2 M",
                     "H + M <=> H", "H (+M) <=> H", "H (+M) <=> H (+N2)", "(+M) + H <=> H (+M)"):
            with self.subTest(text=text), self.assertRaises(MechanismError):
                parse_equation(text)

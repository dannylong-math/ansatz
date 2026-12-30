import unittest

import support  # noqa: F401
from mechanism import MechanismError
from units import Units, number

CM = Units().changed({"length": "cm", "quantity": "mol", "activation-energy": "cal/mol"})


class UnitsTest(unittest.TestCase):
    def test_rate_constants_become_m3_mol_and_s(self):
        # Exactly the number that one would write, without rounding errors such as 2.3000000000000003
        self.assertEqual(float(CM.rate_factor("1e13", 1)), 1e13)
        self.assertEqual(float(CM.rate_factor("2.3e13", 2)), 2.3e7)
        self.assertEqual(float(CM.rate_factor("2.3e18", 3)), 2.3e6)
        self.assertEqual(float(CM.rate_factor("5", 0)), 5e6)

    def test_defaults_are_those_of_cantera(self):
        self.assertEqual(float(Units().rate_factor("1", 2)), 1e-3)  # m^3/(kmol s)
        self.assertEqual(float(Units().activation_energy("1e7")), 1e4)  # J/kmol
        self.assertEqual(float(Units().pressure("5")), 5)

    def test_activation_energies(self):
        self.assertEqual(float(CM.activation_energy("1000")), 4184)
        self.assertEqual(float(CM.activation_energy("-1.5 kcal/mol")), -6276)
        self.assertEqual(float(CM.activation_energy("1000 K")), 8314.46261815324)
        self.assertAlmostEqual(float(CM.activation_energy("1 eV")), 96485.33212, 5)
        in_kelvin = CM.changed({"activation-energy": "K"})
        self.assertEqual(float(in_kelvin.activation_energy("1000")), 8314.46261815324)

    def test_activation_energies_follow_energy_and_quantity_unless_they_have_a_unit(self):
        units = Units().changed({"energy": "kcal", "quantity": "mol"})
        self.assertEqual(float(units.activation_energy("10")), 41840)
        self.assertEqual(float(CM.changed({"quantity": "kmol"}).activation_energy("1")), 4.184)

    def test_a_value_can_have_its_own_unit(self):
        self.assertEqual(float(CM.pressure("2 atm")), 202650)
        self.assertEqual(float(CM.rate_factor("3 m^3/kmol/s", 2)), 3e-3)
        self.assertEqual(float(CM.rate_factor("3 m^3 / mol / min", 2)), 0.05)
        self.assertEqual(float(CM.rate_factor("3 m^3*mol^-1*s^-1", 2)), 3)
        self.assertEqual(float(CM.rate_factor("7 1/s", 1)), 7)
        self.assertAlmostEqual(float(CM.rate_factor("1e-10 cm^3/molec/s", 2)), 60221407.6)

    def test_the_size_of_every_unit(self):
        # From the definitions of the units, not calculated as in the tool.
        for unit, size in {"Pa": 1, "kPa": 1e3, "MPa": 1e6, "bar": 1e5, "mbar": 100, "atm": 101325,
                           "torr": 133.32236842105263, "Torr": 133.32236842105263}.items():
            with self.subTest(unit=unit):
                self.assertAlmostEqual(float(Units().pressure(f"1 {unit}")) / size, 1, 14)
        for unit, size in {"J": 1, "kJ": 1000, "cal": 4.184, "kcal": 4184, "erg": 1e-7,
                           "eV": 1.602176634e-19}.items():
            with self.subTest(unit=unit):
                got = float(Units().activation_energy(f"1 {unit}/mol"))
                self.assertAlmostEqual(got / size, 1, 14)
        for unit, size in {"s": 1, "ms": 1e-3, "us": 1e-6, "min": 60, "hr": 3600}.items():
            with self.subTest(unit=unit):
                self.assertAlmostEqual(float(Units().rate_factor(f"1 1/{unit}", 1)) * size, 1, 14)
        for unit, size in {"m": 1, "cm": 1e-6, "mm": 1e-9, "km": 1e9}.items():
            with self.subTest(unit=unit):
                got = float(Units().rate_factor(f"1 {unit}^3/mol/s", 2))
                self.assertAlmostEqual(got / size, 1, 14)
        for unit, size in {"mol": 1, "gmol": 1, "kmol": 1000, "molec": 1.6605390671738466e-24}.items():
            with self.subTest(unit=unit):
                got = float(Units().rate_factor(f"1 m^3/{unit}/s", 2))
                self.assertAlmostEqual(got * size, 1, 14)
        for unit, size in {"kg/m/s^2": 1, "g/m/s^2": 1e-3}.items():
            with self.subTest(unit=unit):
                self.assertAlmostEqual(float(Units().pressure(f"1 {unit}")) / size, 1, 14)

    def test_numbers_that_a_double_cannot_hold(self):
        # Exact fractions with such exponents would need all memory.
        self.assertEqual(number("0e-99999999"), 0)
        self.assertEqual(float(number("1e-300")), 1e-300)
        for text in ("1e-99999999", "1e-400", "1e99999999", "-1e400", "1." + "0" * 5000):
            with self.subTest(text=text[:20]), self.assertRaises(MechanismError):
                number(text)
        with self.assertRaises(MechanismError):
            CM.rate_factor("1 cm^99999999", 2)

    def test_numbers_that_cantera_reads_as_octal(self):
        for text in ("010", "-0100"):
            with self.subTest(text=text), self.assertRaisesRegex(MechanismError, "octal"):
                number(text)
        self.assertEqual([number(text) for text in ("0", "0.5", "00.5", "0e3")], [0, 0.5, 0.5, 0])

    def test_stops_at_what_it_does_not_know(self):
        def message(action):
            with self.assertRaises(MechanismError) as caught:
                action()
            return str(caught.exception)

        self.assertIn("furlong", message(lambda: Units().changed({"length": "furlong"})))
        self.assertIn("speed", message(lambda: Units().changed({"speed": "m/s"})))
        self.assertIn("mol", message(lambda: Units().changed({"length": "mol"})))
        self.assertIn("[]", message(lambda: Units().changed({"activation-energy": []})))
        self.assertIn("psi", message(lambda: CM.pressure("5 psi")))
        self.assertIn("cm^3/mol/s", message(lambda: CM.rate_factor("1 cm^3/mol/s", 3)))
        self.assertIn("kg", message(lambda: CM.activation_energy("1 kg")))
        for text in ("fast", "", "nan", "1_000", "0x10", "1e999"):
            self.assertIn(f'"{text}"', message(lambda text=text: CM.rate_factor(text, 2)))
        for unit in ("cm^", "cm^3 mol", "/mol"):
            self.assertIn(f'"{unit}"', message(lambda unit=unit: CM.rate_factor("1 " + unit, 2)))

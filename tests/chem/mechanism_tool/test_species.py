from support import HEAD, ReaderTest, species

REACTION = "reactions: [{equation: 2 H <=> H2, rate-constant: {A: 1, b: 0, Ea: 0}}]\n"
FILE = HEAD + species(H="{H: 1}", H2="{H: 2}") + REACTION


class SpeciesTest(ReaderTest):
    def test_order_masses_and_polynomials(self):
        lower = "3.2, -1e-3, 2e-6, -3e-9, 1e-12, -1000, 5.5"
        upper = "3, 1e-3, -1e-7, 2e-11, -1e-15, -900, 6"
        mechanism = self.read(HEAD + f"""
        species:
        - name: O2
          composition: {{O: 2}}
          thermo:
            model: NASA7
            temperature-ranges: [200, 1000.0, 3.5e3]
            data: [[{lower}], [{upper}]]
            reference-pressure: 1 bar
        """.replace("\n        ", "\n") + species(H="{H: 1}")[len("species:\n"):] + REACTION.replace(
            "2 H <=> H2", "O2 <=> O2"))
        oxygen, hydrogen = mechanism.species
        self.assertEqual([oxygen.name, hydrogen.name], ["O2", "H"])
        self.assertEqual(float(oxygen.molar_mass), 0.031998)
        self.assertEqual(oxygen.thermo.model, "NASA7")
        self.assertEqual(float(oxygen.thermo.reference_pressure), 1e5)
        self.assertEqual(oxygen.thermo.temperatures, (200, 1000, 3500))
        self.assertEqual(tuple(map(float, oxygen.thermo.coefficients[0])),
                         (3.2, -1e-3, 2e-6, -3e-9, 1e-12, -1000, 5.5))
        self.assertEqual(float(oxygen.thermo.coefficients[1][6]), 6)
        # One range, and the default of Cantera.
        self.assertEqual(hydrogen.thermo.temperatures, (200, 6000))
        self.assertEqual(float(hydrogen.thermo.reference_pressure), 101325)

    def test_names_that_yaml_reads_as_something_else(self):
        mechanism = self.read(HEAD + species(NO="{N: 1, O: 1}", N="{N: 1}", Y="{Y: 1}", **{
            "1e10": "{H: 1}"}) + REACTION.replace("2 H <=> H2", "NO <=> NO"))
        self.assertEqual([s.name for s in mechanism.species], ["NO", "N", "Y", "1e10"])

    def test_charged_species_and_elements_of_the_file(self):
        mechanism = self.read(HEAD + species(**{"H+": "{H: 1, E: -1}", "X": "{Xx: 2}"}) + REACTION
                              .replace("2 H <=> H2", "X <=> X") +
                              "elements: [{symbol: Xx, atomic-weight: 10.5}]\n")
        self.assertAlmostEqual(float(mechanism.species[0].molar_mass), 1.008e-3 - 5.4858e-7, 12)
        self.assertEqual(float(mechanism.species[1].molar_mass), 0.021)

    def test_masses_of_elements(self):
        mechanism = self.read(HEAD + species(HE="{He: 1}", CL="{Cl: 1}", I="{I: 1}") +
                              REACTION.replace("2 H <=> H2", "I <=> I"))
        self.assertEqual([float(s.molar_mass) for s in mechanism.species],
                         [4.002602e-3, 0.03545, 0.12690447])

    def test_units_of_the_reference_pressure(self):
        # Those of the data come before those of the species, and these before those of the file.
        text = FILE.replace("units: {", "units: {pressure: atm, ", 1)
        text = text.replace("model: NASA7", "model: NASA7, reference-pressure: 2", 1)
        self.assertEqual(float(self.read(text).species[0].thermo.reference_pressure), 202650)
        text = text.replace("name: H,", "name: H, units: {pressure: kPa},")
        self.assertEqual(float(self.read(text).species[0].thermo.reference_pressure), 2000)
        text = text.replace("NASA7,", "NASA7, units: {pressure: bar},", 1)
        self.assertEqual(float(self.read(text).species[0].thermo.reference_pressure), 2e5)

    def test_phase_chooses_and_orders_species_of_several_sections(self):
        text = FILE.replace("  kinetics: gas", "  kinetics: gas\n  species: [{more: [O]}, {species: all}]")
        text += species(O="{O: 1}", O3="{O: 3}").replace("species:", "more:", 1)
        mechanism = self.read(text)
        self.assertEqual([s.name for s in mechanism.species], ["O", "H", "H2"])
        self.assertIn("species not in phase gas: O3", mechanism.notices)

    def test_several_phases_need_a_choice(self):
        text = FILE.replace("species:\n", "- {name: other, thermo: plasma, kinetics: gas}\nspecies:\n", 1)
        self.assert_stops(text, "gas", "other", "--phase")
        self.assertEqual(len(self.read(text, "gas").species), 2)
        self.assertIn("phases that were not chosen: other", self.read(text, "gas").notices)
        self.assert_stops(text, "other", "plasma", phase="other")
        self.assert_stops(text, "third", "gas, other", phase="third")

    def test_says_what_it_ignores(self):
        text = FILE.replace("name: H,", "name: H, transport: {model: gas}, note: x,")
        text = text.replace("  kinetics: gas", "  kinetics: gas\n  state: {T: 300}")
        notices = self.read("description: a file\n" + text).notices
        self.assertIn('ignored "transport" of 1 species', notices)
        self.assertIn('ignored "note" of 1 species', notices)
        self.assertIn('ignored "state" of the phase', notices)
        self.assertIn('ignored "description" of the file', notices)

    def test_stops_at_unknown_content_and_names_it(self):
        for old, new, *parts in [
                ("name: H,", "name: H, sites: 2,", 'species "H"', "sites"),
                ("model: NASA7", "model: Shomate", 'species "H"', "Shomate"),
                ("model: NASA7", "model: NASA7, T0: 3", 'species "H"', "T0"),
                ("{H: 1}", "{Qq: 1}", 'species "H"', "Qq"),
                ("  kinetics: gas", "  kinetics: surface", 'phase "gas"', "surface"),
                ("  kinetics: gas", "  state: {T: 1}", 'phase "gas"', "no kinetics"),
                ("  kinetics: gas", "  kinetics: gas\n  explicit-third-body-duplicates: warn",
                 'phase "gas"', "explicit-third-body-duplicates"),
                ("  kinetics: gas", "  kinetics: gas\n  sites: 3", 'phase "gas"', "sites"),
                ("ideal-gas", "Redlich-Kwong", 'phase "gas"', "Redlich-Kwong", "ideal gas"),
                # The reason, and not a keyword that only such phases have.
                ("ideal-gas\n  kinetics: gas", "pure-fluid\n  pure-fluid-name: water",
                 "pure-fluid", "ideal gas"),
                ("  kinetics: gas", "  kinetics: gas\n  species: [X]", 'phase "gas"', "X"),
                ("  kinetics: gas", "  kinetics: gas\n  species: [{a.yaml/species: all}]",
                 'phase "gas"', "a.yaml"),
                ("reactions:", "electron-collisions: []\nreactions:", "electron-collisions"),
                ("quantity: mol", "quantity: dozen", "dozen"),
        ]:
            with self.subTest(new=new[:50]):
                self.assertIn(old, FILE)
                self.assert_stops(FILE.replace(old, new, 1), *parts)

    def test_stops_at_contradictions(self):
        for old, new, *parts in [
                ("[200, 6000]", "[200, 100]", 'species "H"', "temperature"),
                ("[200, 6000]", "[200, 1000, 6000]", 'species "H"', "ranges"),
                ("[2.5, 0, 0,", "[2.5, 0,", 'species "H"', "7"),
                ("[200, 6000], data: [", "[200, 300, 400, 500], data: [[1, 0, 0, 0, 0, 0, 0], "
                 "[1, 0, 0, 0, 0, 0, 0], ", 'species "H"', "NASA7", "2 ranges"),
                ("NASA7,", "NASA7, reference-pressure: 1e307 bar,", 'species "H"', "too large"),
                ("{H: 1}", "{}", 'species "H"', "mass"),
                ("NASA7,", "NASA7, reference-pressure: 0,", 'species "H"', "pressure"),
                ("name: gas", "name: [gas]", "name"),
                ("  kinetics: gas", "  kinetics: gas\n  species: [{species: all}, [H]]", "species"),
                ("name: H2", "name: H", "H", "twice"),
                ("name: H2", "name: H2, name: H3", "name", "twice"),
                ("phases:", "phases: [", "small.yaml"),
                ("phases:", "note: " + "[" * 3000 + "]" * 3000 + "\nphases:", "nested"),
        ]:
            with self.subTest(new=new[:50]):
                self.assertIn(old, FILE)
                self.assert_stops(FILE.replace(old, new, 1), *parts)

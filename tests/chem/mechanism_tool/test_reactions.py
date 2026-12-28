from support import HEAD, ReaderTest, species

from mechanism import ChemicallyActivated, Lindemann, Plog, Troe

SPECIES = HEAD + species(H="{H: 1}", H2="{H: 2}", O2="{O: 2}", O="{O: 1}", OH="{O: 1, H: 1}",
                         HO2="{H: 1, O: 2}", AR="{Ar: 1}", **{"CH2(S)": "{H: 2}"}) + "reactions:\n"
RATE = "rate-constant: {A: 1e12, b: 0.5, Ea: 100}"
LIMITS = "low-P-rate-constant: {A: 1e16, b: 0, Ea: 0}, high-P-rate-constant: {A: 1e12, b: 0, Ea: 0}"
FALLOFF = "type: falloff, " + LIMITS


def entry(equation, rest=RATE):
    return f"- {{equation: {equation}, {rest}}}\n"


class ReactionsTest(ReaderTest):
    def reaction(self, equation, rest=RATE, head=SPECIES):
        return self.read(head + entry(equation, rest)).reactions[0]

    def assert_reaction_stops(self, equation, rest, *parts):
        self.assert_stops(SPECIES + entry("H + H <=> H2") + entry(equation, rest),
                          f'reaction 2 "{equation}"', *parts)

    def assert_rate(self, rate, A, b, Ea):
        self.assertEqual((float(rate.A), float(rate.b), float(rate.Ea)), (A, b, Ea))

    def test_equation_and_numbers(self):
        reaction = self.reaction("2 H + O2   <=> 2.0 OH")
        self.assertEqual(reaction.equation, "2 H + O2 <=> 2.0 OH")
        self.assertEqual(reaction.reactants, {"H": 2, "O2": 1})
        self.assertEqual(reaction.products, {"OH": 2})
        self.assertEqual((reaction.third_body, reaction.efficiencies), ("none", {}))
        self.assert_rate(reaction.rate, 1, 0.5, 418.4)  # three molecules
        self.assertEqual(self.reaction("H + H = H2").reactants, {"H": 2})
        self.assert_rate(self.reaction("O + H2 <=> OH + H", "rate-constant: [3e6, 1, -2]").rate, 3,
                         1, -8.368)

    def test_reactions_in_one_direction(self):
        self.assertFalse(self.reaction("H + H => H2").reversible)
        self.assertTrue(self.reaction("H + H <=> H2").reversible)
        there_and_back = entry("H + H => H2") + entry("H2 => H + H")
        self.assertEqual(len(self.read(SPECIES + there_and_back).reactions), 2)
        self.assert_stops(SPECIES + entry("H + H <=> H2") + entry("H2 => H + H"), "duplicate")

    def test_units_of_the_section_the_reaction_and_the_rate(self):
        text = SPECIES + "- units: {length: m}\n" + entry("O + H2 <=> OH + H") + entry(
            "O + O <=> O2", RATE + ", units: {quantity: kmol}") + entry(
            "O + OH <=> H + O2", "rate-constant: {A: 1 cm^3/mol/s, b: 0, Ea: 2 K}")
        rates = [reaction.rate for reaction in self.read(text).reactions]
        self.assert_rate(rates[0], 1e12, 0.5, 418.4)
        self.assert_rate(rates[1], 1e9, 0.5, 418.4)
        self.assert_rate(rates[2], 1e-6, 0, 2 * 8.31446261815324)

    def test_stops_at_units_inside_a_rate_constant(self):
        # Cantera ignores them there, so nobody can know which rates are meant.
        rate = "{A: 1, b: 0, Ea: 0, units: {length: m}}"
        plain = "{A: 1, b: 0, Ea: 0}"
        for equation, rest in [
                ("H + H <=> H2", "rate-constant: " + rate),
                ("H + O2 (+M) <=> HO2 (+M)", "type: falloff, low-P-rate-constant: " + rate +
                 ", high-P-rate-constant: " + plain),
                ("H + O2 (+M) <=> HO2 (+M)", "type: falloff, low-P-rate-constant: " + plain +
                 ", high-P-rate-constant: " + rate),
                ("O + H2 <=> OH + H", "type: pressure-dependent-Arrhenius, rate-constants: "
                 "[{P: 1, A: 1, b: 0, Ea: 0}, {P: 2, A: 1, b: 0, Ea: 0, units: {pressure: atm}}]")]:
            with self.subTest(rest=rest):
                self.assert_reaction_stops(equation, rest, "units inside a rate constant", "Cantera")

    def test_collisions_with_any_molecule(self):
        for type_ in ("", "type: three-body, "):
            reaction = self.reaction("H + H + M <=> H2 + M", type_ + RATE +
                                     ", efficiencies: {H2: 2.4, O2: 1, AR: 0}")
            self.assertEqual(reaction.reactants, {"H": 2})
            self.assertEqual(reaction.third_body, "collision")
            self.assertEqual({k: float(v) for k, v in reaction.efficiencies.items()},
                             {"H2": 2.4, "AR": 0})
            self.assert_rate(reaction.rate, 1, 0.5, 418.4)  # M counts as a molecule

    def test_default_efficiency_is_written_for_every_species(self):
        reaction = self.reaction("H + H + M <=> H2 + M",
                                 RATE + ", efficiencies: {H2: 1, AR: 3}, default-efficiency: 0")
        self.assertEqual(reaction.efficiencies, {"H": 0, "O2": 0, "O": 0, "OH": 0, "HO2": 0, "AR": 3,
                                                 "CH2(S)": 0})

    def test_a_named_collider(self):
        # Without an efficiency, it is a reactant like the others, with and without a type.
        for type_ in ("", "type: three-body, ", "type: elementary, "):
            reaction = self.reaction("H + O2 + AR <=> HO2 + AR", type_ + RATE)
            self.assertEqual(reaction.reactants, {"H": 1, "O2": 1, "AR": 1})
            self.assertEqual(reaction.third_body, "none")
            self.assert_rate(reaction.rate, 1, 0.5, 418.4)
        reaction = self.reaction("H + O2 + AR <=> HO2 + AR", RATE + ", efficiencies: {AR: 0.7}")
        self.assertEqual((reaction.reactants, reaction.products), ({"H": 1, "O2": 1}, {"HO2": 1}))
        self.assertEqual(float(reaction.efficiencies["AR"]), 0.7)
        self.assertEqual(sorted(reaction.efficiencies.values())[:-1], [0] * 7)
        reaction = self.reaction("H + O2 (+CH2(S)) <=> HO2 (+CH2(S))", FALLOFF)
        self.assertEqual(reaction.third_body, "falloff")
        self.assertNotIn("CH2(S)", reaction.efficiencies)
        self.assertEqual(list(reaction.efficiencies.values()), [0] * 7)

    def test_falloff(self):
        reaction = self.reaction("H + O2 (+M) <=> HO2 (+M)", FALLOFF + ", efficiencies: {AR: 0.7}")
        self.assertEqual(reaction.third_body, "falloff")
        self.assertIsInstance(reaction.rate, Lindemann)
        self.assert_rate(reaction.rate.low, 1e4, 0, 0)
        self.assert_rate(reaction.rate.high, 1e6, 0, 0)
        self.assertEqual(float(reaction.efficiencies["AR"]), 0.7)

        rate = self.reaction("H + O2 (+M) <=> HO2 (+M)",
                             FALLOFF + ", Troe: {A: 0.7, T3: 1e-30, T1: 1e30, T2: 5000}").rate
        self.assertIsInstance(rate, Troe)
        self.assertEqual([float(x) for x in (rate.a, rate.T3, rate.T1, rate.T2)],
                         [0.7, 1e-30, 1e30, 5000])
        self.assertIsNone(self.reaction("H + O2 (+M) <=> HO2 (+M)",
                                        FALLOFF + ", Troe: {A: 0.7, T3: 1, T1: 2}").rate.T2)

    def test_troe_without_its_last_term_if_t2_is_0(self):
        mechanism = self.read(SPECIES + entry("H + O2 (+M) <=> HO2 (+M)",
                                              FALLOFF + ", Troe: {A: 0.7, T3: 1, T1: 2, T2: 0.0}"))
        self.assertIsNone(mechanism.reactions[0].rate.T2)
        self.assertIn('reaction 1 "H + O2 (+M) <=> HO2 (+M)": left out T2 = 0, as Cantera does',
                      mechanism.notices)

    def test_chemically_activated(self):
        rate = self.reaction("H + HO2 (+M) <=> OH + OH (+M)",
                             "type: chemically-activated, " + LIMITS).rate
        self.assertIsInstance(rate, ChemicallyActivated)
        self.assert_rate(rate.falloff.low, 1e10, 0, 0)
        self.assert_rate(rate.falloff.high, 1e12, 0, 0)

    def test_tables_over_the_pressure(self):
        rate = self.reaction("O + H2 <=> OH + H", """type: pressure-dependent-Arrhenius,
            rate-constants: [{P: 1 atm, A: 2e12, b: 0, Ea: 0}, {P: 100, A: 1e12, b: 1, Ea: 1},
                             {P: 1 atm, A: 3e12, b: 0, Ea: 0}]""").rate
        self.assertIsInstance(rate, Plog)
        self.assertEqual([float(p) for p, _ in rate.rows], [100, 101325, 101325])
        self.assert_rate(rate.rows[0][1], 1e6, 1, 4.184)
        self.assertEqual([float(row.A) for _, row in rate.rows], [1e6, 2e6, 3e6])

    def test_reactions_of_a_phase(self):
        head = SPECIES.replace("kinetics: gas", "kinetics: gas\n  reactions: declared-species")
        mechanism = self.read(head + entry("H + N => X") + entry("H + H <=> H2"))
        self.assertEqual([r.equation for r in mechanism.reactions], ["H + H <=> H2"])
        self.assertIn("reactions left out, as phase gas does not have their species: H + N => X",
                      mechanism.notices)
        head = SPECIES.replace("kinetics: gas", "kinetics: gas\n  reactions: [more, reactions]")
        text = head + entry("H + H <=> H2") + "more:\n" + entry("O + O <=> O2")
        self.assertEqual([r.equation for r in self.read(text).reactions],
                         ["O + O <=> O2", "H + H <=> H2"])

        self.assert_stops(SPECIES.replace("kinetics: gas", "kinetics: gas\n  reactions: [[more]]") +
                          entry("H + H <=> H2"), "more")

    def test_efficiencies_of_species_that_are_not_there(self):
        reaction = entry("H + H + M <=> H2 + M", RATE + ", efficiencies: {HE: 2}")
        self.assert_stops(SPECIES + reaction, "reaction 1", '"HE"')
        skip = SPECIES.replace("kinetics: gas", "kinetics: gas\n  skip-undeclared-third-bodies: true")
        mechanism = self.read(skip + reaction)
        self.assertEqual(mechanism.reactions[0].efficiencies, {})
        self.assertIn('reaction 1 "H + H + M <=> H2 + M": left out the efficiency of HE',
                      mechanism.notices)

    def test_duplicates_have_to_be_marked(self):
        first, marked = entry("H + O2 <=> O + OH"), RATE + ", duplicate: true"
        self.assert_stops(SPECIES + first + first, "reaction 1", "reaction 2", "duplicate")
        self.assert_stops(SPECIES + first + entry("OH + O <=> O2 + H", marked), "duplicate")
        both = entry("H + O2 <=> O + OH", marked) + entry("H + O2 <=> O + OH", marked)
        self.assertEqual(len(self.read(SPECIES + both).reactions), 2)
        others = entry("H + O2 + M <=> HO2 + M") + entry("H + O2 (+M) <=> HO2 (+M)", FALLOFF) + entry(
            "H + O2 (+AR) <=> HO2 (+AR)", FALLOFF) + entry("H + O2 <=> HO2")
        self.assertEqual(len(self.read(SPECIES + others).reactions), 4)

    def test_the_same_with_other_numbers_of_molecules(self):
        first = entry("H + O2 <=> HO2")
        self.assert_stops(SPECIES + first + entry("2 H + 2 O2 <=> 2 HO2"), "reaction 2", "duplicate")
        self.assert_stops(SPECIES + first + entry("3 HO2 <=> 3 O2 + 3 H"), "reaction 2", "duplicate")
        # The same change, but with other molecules on both sides, is another reaction.
        other = entry("H + O2 + H2 <=> HO2 + H2")
        self.assertEqual(len(self.read(SPECIES + first + other).reactions), 2)

    def test_reactions_that_share_no_collider(self):
        rate = RATE + ", default-efficiency: 0, efficiencies: "
        first = entry("H + O2 + M <=> HO2 + M", rate + "{AR: 1, H2: 1}")
        other = entry("H + O2 + M <=> HO2 + M", rate + "{O: 1, H: 1}")
        self.assertEqual(len(self.read(SPECIES + first + other).reactions), 2)
        self.assert_stops(SPECIES + first + first, "duplicate")

    def test_a_duplicate_needs_a_partner(self):
        # The partners are those that Cantera accepts, also with other rates and directions.
        marked = RATE + ", duplicate: true"
        lone = entry("H + O2 <=> HO2", marked)
        for others in "", entry("O + O <=> O2"), entry("O + O <=> O2", marked) * 2, entry(
                "H + O2 + M <=> HO2 + M"):
            with self.subTest(others=others):
                self.assert_stops(SPECIES + lone + others, "reaction 1", "duplicate", "no other")
        for partner in (entry("H + O2 + M <=> HO2 + M", marked), entry("HO2 <=> H + O2", marked),
                        entry("2 H + 2 O2 <=> 2 HO2", marked),
                        entry("H + O2 (+M) <=> HO2 (+M)", FALLOFF + ", duplicate: true"),
                        entry("H + O2 + H2 <=> HO2 + H2", marked)):
            with self.subTest(partner=partner):
                self.assertEqual(len(self.read(SPECIES + lone + partner).reactions), 2)

    def test_stops_at_unknown_types_and_keywords(self):
        falloff = "H + O2 (+M) <=> HO2 (+M)"
        for equation, rest, *parts in [
                ("H + H <=> H2", "type: Chebyshev", "Chebyshev"),
                ("H + H <=> H2", "type: [falloff]", "falloff"),
                ("H + H <=> H2", RATE + ", colour: red", '"colour"'),
                ("H + H <=> H2", RATE + ", orders: {H: 1.5}", "orders"),
                ("H + H <=> H2", RATE + ", efficiencies: {AR: 1}", "efficiencies"),
                ("H + H <=> H2", RATE + ", duplicate: maybe", "maybe"),
                ("H + H <=> H2", "rate-constant: {A: 1, b: 0, Ea: 0, T0: 5}", "T0"),
                ("H + H <=> H2", "rate-constant: {A: 1, b: 0}", '"Ea"'),
                ("H + H <=> H2", "rate-constant: {A: 1 cm/s, b: 0, Ea: 0}", "cm/s"),
                ("H + H <=> H2", "rate-constant: {A: -1, b: 0, Ea: 0}, negative-A: true", "negative"),
                ("H + H <=> H2", RATE + ", Motz-Wise: true", '"Motz-Wise"'),
                ("H + H <=> H2", "rate-constant: {A: 0, b: 0, Ea: 0}", "A is negative or 0"),
                ("H + H + M <=> H2 + M", RATE + ", efficiencies: {AR: -1}", "efficiency", "negative"),
                (falloff, FALLOFF + ", SRI: {A: 1, B: 1, C: 1}", '"SRI" is not supported'),
                (falloff, FALLOFF + ", Troe: {A: 1, T1: 1}", '"T3"', "missing"),
                (falloff, FALLOFF + ", Troe: {A: 1, T3: 1}", '"T1"', "missing"),
                (falloff, FALLOFF + ", Troe: {A: 1, T3: 1, T1: 1, T4: 1}", "T4"),
                (falloff, LIMITS, "low-P-rate-constant"),
        ]:
            with self.subTest(rest=rest):
                self.assert_reaction_stops(equation, rest, *parts)

    def test_stops_at_equations_that_the_library_cannot_hold(self):
        plog = "type: pressure-dependent-Arrhenius, rate-constants: [{P: 1, A: 1, b: 0, Ea: 0}]"
        for equation, rest, *parts in [
                ("H + 0.5 O2 <=> OH", RATE, "0.5"),
                ("H + -1 O2 <=> OH", RATE, "-1"),
                ("H+H<=>H2", RATE, "spaces"),
                ("H + H + M <=> H2", RATE, "M"),
                ("H + H (+M) <=> H2 + M", FALLOFF, "M"),
                ("H + H (+M) <=> H2 (+M)", RATE, "(+M)"),
                ("H + H + M <=> H2 + M", FALLOFF, "(+M)"),
                ("H + H + M <=> H2 + M", plog, "M"),
                ("H + H + M <=> H2 + M", "type: elementary, " + RATE, "M"),
                ("H + H <=> H2", "type: three-body, " + RATE, "collider"),
                ("H + O2 + AR <=> HO2 + AR", RATE + ", efficiencies: {AR: 1, H2: 1}", "AR"),
                ("H + X <=> H2", RATE, '"X"'),
                ("H + H <=> X", RATE, 'no species "X"'),
                ("H + O2 <=> OH", RATE, "O", "2", "1"),
                ("H + <=> H2", RATE, "H +"),
        ]:
            with self.subTest(equation=equation, rest=rest):
                self.assert_reaction_stops(equation, rest, *parts)

    def test_stops_at_numbers_that_no_double_can_hold(self):
        for rate in ("{A: 1e308, b: 0, Ea: 0}", "{A: 1, b: 0, Ea: 1e308}"):
            with self.subTest(rate=rate):
                self.assert_stops(SPECIES.replace("cm", "km").replace("cal", "kcal") + entry(
                    "H + H <=> H2", "rate-constant: " + rate), "reaction 1", "too large")
        self.assert_reaction_stops("H + H <=> H2", "rate-constant: {A: 1e-323, b: 0, Ea: 0}", "or 0")
        self.assert_stops(SPECIES.replace("{H: 1}", "{H: 1.7e308}") + entry("H + H <=> H2"),
                          "reaction 1", "too large")

    def test_stops_at_a_species_called_m(self):
        self.assert_stops(SPECIES.replace("name: O2", "name: M") + entry("H + H <=> H2"), "name M")

    def test_stops_without_reactions(self):
        self.assert_stops(SPECIES.replace("reactions:\n", "reactions: []\n"), "no reactions")
        self.assert_stops(SPECIES.replace("kinetics: gas", "kinetics: gas\n  reactions: none"),
                          "no reactions")

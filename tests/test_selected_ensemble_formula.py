"""Structure search must see the ensemble formula, not MS-FINDER's top-five gate."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from msemblator.runners.msfinder_struc_cmd import process_folder, parse_fgt_records


class SelectedEnsembleFormula(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.msp = self.folder / "1.msp"
        self.fgt = self.msp.with_suffix(".fgt")
        self.msp.write_text("NAME: 1\nFORMULA: C6H12O6\nNum Peaks: 1\n85.0284 100\n", encoding="utf-8")

    def test_retained_block_selected_at_any_rank_without_changing_evidence(self):
        for rank in (1, 5, 9, 60):
            with self.subTest(rank=rank):
                block = (f"NAME: C6H12O6\nISSELECTED: {rank <= 5}\nTOTALSCORE: 0.75\n"
                         "Num ProductIon (Formula ExactMass AccurateMass Intensity Error CandidateInChIKeys CandidateOntologies): 1\n"
                         "C3H5O2\t73.02895\t73.02895\t100\t0\tNA\tNA")
                others = [f"NAME: C{i}H2\nISSELECTED: {i < 5}" for i in range(1, rank)]
                self.fgt.write_bytes(("Version: 2\n" + "\n\n".join(others + [block]) + "\n").replace("\n", "\r\n").encode())
                process_folder(self.folder)
                header, records = parse_fgt_records(self.fgt)
                self.assertEqual(header, "Version: 2")
                self.assertEqual(records, [("C6H12O6", block.replace("ISSELECTED: False", "ISSELECTED: True"))])
                first = self.fgt.read_bytes()
                process_folder(self.folder)
                self.assertEqual(self.fgt.read_bytes(), first)

    def test_absent_formula_has_no_borrowed_scores_mass_or_fragments(self):
        for previous in ("Version: 2\nNAME: C7H14O7\nISSELECTED: True\nEXACTMASS: 210\nTOTALSCORE: 5\n",
                         "Version: 2\n\n# No matching NAME blocks found\n", ""):
            with self.subTest(previous=previous):
                self.fgt.write_text(previous, encoding="utf-8")
                process_folder(self.folder)
                self.assertEqual(self.fgt.read_text(encoding="utf-8").splitlines()[-2:],
                                 ["NAME: C6H12O6", "ISSELECTED: True"])
                _, records = parse_fgt_records(self.fgt)
                self.assertEqual(records, [("C6H12O6", "NAME: C6H12O6\nISSELECTED: True")])

    def test_missing_fgt_still_supplies_ensemble_formula(self):
        process_folder(self.folder)
        self.assertEqual(self.fgt.read_text(encoding="utf-8"), "NAME: C6H12O6\nISSELECTED: True\n")

    def test_retained_block_without_selection_gets_selected(self):
        self.fgt.write_text("NAME: C6H12O6\nTOTALSCORE: 1\n", encoding="utf-8")
        process_folder(self.folder)
        self.assertEqual(self.fgt.read_text(encoding="utf-8"), "NAME: C6H12O6\nTOTALSCORE: 1\nISSELECTED: True\n")

    def test_blank_or_missing_formula_does_not_consume_next_msp_field(self):
        for field in ("FORMULA:\n", "FORMULA:   \n", ""):
            with self.subTest(field=field):
                self.msp.write_text("NAME: 1\n" + field + "IONMODE: Positive\n", encoding="utf-8")
                self.fgt.write_text("Version: 2\n", encoding="utf-8")
                process_folder(self.folder)
                self.assertEqual(self.fgt.read_text(encoding="utf-8"), "Version: 2\n")

    def test_formula_field_case_and_whitespace(self):
        self.msp.write_text("NAME: 1\nformula:  C6H12O6  \n", encoding="utf-8")
        process_folder(self.folder)
        self.assertEqual(parse_fgt_records(self.fgt)[1][0][0], "C6H12O6")

    def test_unsupported_formula_is_not_silently_reinterpreted_by_msfinder(self):
        for formula in ("C9H21B7N2", "C6H11NaO6", "Unknown", "C6H12O6 garbage"):
            with self.subTest(formula=formula):
                self.msp.write_text(f"NAME: 1\nFORMULA: {formula}\n", encoding="utf-8")
                self.fgt.write_text("Version: 2\n", encoding="utf-8")
                with mock.patch("builtins.print") as printed:
                    process_folder(self.folder)
                self.assertIn("Unsupported MS-FINDER ensemble formula", printed.call_args.args[0])
                self.assertNotIn("NAME:", self.fgt.read_text(encoding="utf-8"))
                self.assertNotIn("ISSELECTED: True", self.fgt.read_text(encoding="utf-8"))

    def test_unsupported_formula_does_not_abort_other_spectra(self):
        (self.folder / "2.msp").write_text("NAME: 2\nFORMULA: C9H21B7N2\n", encoding="utf-8")
        process_folder(self.folder)
        self.assertIn("ISSELECTED: True", self.fgt.read_text(encoding="utf-8"))
        self.assertNotIn("NAME:", (self.folder / "2.fgt").read_text(encoding="utf-8"))

    def test_supported_halogen_and_silicon_formulas(self):
        for formula in ("C17H11FN2O4", "C6H10ClBrINOPS", "C3H10OSi"):
            with self.subTest(formula=formula):
                self.msp.write_text(f"NAME: 1\nFORMULA: {formula}\n", encoding="utf-8")
                process_folder(self.folder)
                self.assertEqual(parse_fgt_records(self.fgt)[1][0][0], formula)


if __name__ == "__main__":
    unittest.main()

"""Adduct one-hot features of the ranking input (formula and structure).

Run from the repository root:
    python -m unittest discover -s tests -t .
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msemblator.scoring.calculating_score import formula_machine_input  # noqa: E402
from msemblator.scoring.struc_score_calc import add_adduct_columns  # noqa: E402


def long_table(adduct):
    return pd.DataFrame({"filename": ["1", "1"], "adduct": [adduct, adduct], "formula": ["C2H4O2", "CH2O"],
                         "tool_name": ["msfinder", "sirius"], "Score_NZ": [0.9, 0.5], "Score_NZ_diff": [0.1, 0.2],
                         "normalized_rank": [1.0, 1.0], "Used_tools": ["MS-FINDER_Rank:1", "SIRIUS_Rank:1"]})


class AdductFeatureTest(unittest.TestCase):
    def test_formate_spellings_set_the_formate_column(self):
        for spelling in ("[M+FA-H]-", "[M+CHO2]-", "[M + CHO2]-", "[M+HCOO]-"):
            with self.subTest(spelling=spelling):
                wide = formula_machine_input(long_table(spelling))
                self.assertTrue((wide["adduct_MplusFAminusHminus"] == 1).all())
                self.assertEqual(wide.filter(like="adduct_M").sum(axis=1).tolist(), [1, 1])

    def test_adduct_column_keeps_the_msp_spelling(self):
        # The summaries join the ranking result and the per-tool tables on (filename, adduct).
        wide = formula_machine_input(long_table("[M+CHO2]-"))
        self.assertEqual(set(wide["adduct"]), {"[M+CHO2]-"})
        per_tool = pd.DataFrame({"filename": ["1"], "adduct": ["[M+CHO2]-"], "msfinder_formula_1": ["C2H4O2"]})
        self.assertEqual(len(per_tool.merge(wide, on=["filename", "adduct"])), 2)

    def test_co2_is_not_formate(self):
        wide = formula_machine_input(long_table("[M+CO2]-"))
        self.assertEqual(int(wide.filter(like="adduct_M").to_numpy().sum()), 0)
        self.assertEqual(set(wide["adduct"]), {"[M+CO2]-"})

    def test_structure_step_uses_the_same_rule(self):
        frame = pd.DataFrame({"adduct": ["[M+CHO2]-", "[M+H]+", None]})
        out = add_adduct_columns(frame)
        self.assertEqual(out["adduct_MplusFAminusHminus"].tolist(), [1, 0, 0])
        self.assertEqual(out["adduct_MplusHplus"].tolist(), [0, 1, 0])


if __name__ == "__main__":
    unittest.main()

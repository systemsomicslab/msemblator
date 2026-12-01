"""Tests for the fragment annotations written for the GUI (msemblator.fragments) and
the helpers that show them (msemblator.gui.backend).

Run from the repository root:
    python -m unittest discover -s tests -t .
"""
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msemblator import fragments  # noqa: E402
from msemblator.gui import backend  # noqa: E402

# Shortened MS-FINDER structure result: one candidate, two fragments (AdductString is empty).
SFD = (
    'NAME: "4-methylnaphthalene-1-carboxylic acid"\n'
    "INCHIKEY: SIVYRLBDAPKADZ-UHFFFAOYSA-N\n"
    "SMILES: CC1=CC=C(C2=CC=CC=C12)C(=O)O\n"
    "TotalScore: 5.1\n"
    "Num Fragment VS2 (M/Z Intensity MatchedExactMass SaturatedExactMass Formula RearrangedHydrogen PPM "
    "MassDiff_mDa IsEvenElectronRule IsHrRule IsSolventAdductFragment AssignedAdductMass AdductString "
    "BondDissociationEnergy TreeDepth SMILES TotalScore): 2\n"
    "141.06956\t838157\t141.0704\t142.07\tC11H9\t0\t6\t0.8\tTrue\tTrue\tFalse\t0\t\t300\t1\tCC1=CC=CC2=CC=CC=C12\t4.2\n"
    "185.05954\t71580\t185.0603\t186.06\tC12H9O2\t0\t4\t0.7\tTrue\tTrue\tFalse\t0\t\t0\t0\tCC1=CC=C(C2=CC=CC=C12)C(=O)O\t5\n"
    "\n"
)
# MetFrag 2.5.0 FragmentSmilesPSV: the data rows have one value more than the header.
PSV_HEADER = ("Score|MonoisotopicMass|SmilesOfExplPeaks|SMILES|InChIKey|NumberPeaksUsed|NoExplPeaks|InChI|"
              "MaximumTreeDepth|Identifier|ExplPeaks|InChIKey3|InChIKey2|InChIKey1|FragmenterScore|"
              "MolecularFormula|AromaticSmilesOfExplPeaks|FragmenterScore_Values|FormulasOfExplPeaks")
PSV_ROW = ("1.0|186.068|141.06956:CC1=CC=CC2=CC=CC=[CH]12|CC1=CC=C(C2=CC=CC=C12)C(O)=O|"
           "SIVYRLBDAPKADZ-UHFFFAOYSA-N|10|1|InChI=1S/x|2|4-methylnaphthalene-1-carboxylic acid|0|"
           "141.06956_999.0|N|UHFFFAOYSA|SIVYRLBDAPKADZ|174.4|C12H10O2|"
           "141.06956:CC1=CC=CC2=CC=CC=[CH]12|348.0|141.06956:[C11H9]-")


class FragmentFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_msfinder_sfd(self):
        (self.dir / "2").mkdir()
        (self.dir / "2" / "C12H10O2.sfd").write_text(SFD, encoding="utf-8")
        table = fragments.msfinder_fragments(self.dir)
        self.assertEqual(list(table["mz"]), [141.06956, 185.05954])
        row = table.iloc[0]
        self.assertEqual((row["filename"], row["tool"], row["Short_InChIKey"], row["formula"]),
                         ("2", "MS-FINDER", "SIVYRLBDAPKADZ", "C11H9"))
        self.assertEqual(row["fragment_smiles"], "CC1=CC=CC2=CC=CC=C12")
        self.assertEqual(row["intensity"], 838157)

    def test_metfrag_psv_with_extra_value(self):
        (self.dir / "2.psv").write_text(PSV_HEADER + "\n" + PSV_ROW + "\n", encoding="utf-8")
        (self.dir / "2_peaklist.txt").write_text("141.06956 838157\n185.05954 71580\n", encoding="utf-8")
        table = fragments.metfrag_fragments(self.dir)
        self.assertEqual(len(table), 1)
        row = table.iloc[0]
        self.assertEqual((row["filename"], row["Short_InChIKey"], row["formula"], row["intensity"]),
                         ("2", "SIVYRLBDAPKADZ", "[C11H9]-", 838157))
        self.assertEqual(row["fragment_smiles"], "CC1=CC=CC2=CC=CC=[CH]12")

    def test_keep_only_top_candidates_and_write(self):
        score = pd.DataFrame({"filename": ["2", "2"], "rank": [1, 30], "Used_Tool": ["MS-FINDER_Rank:1"] * 2,
                              "Canonical_SMILES": ["Cc1ccc(C(=O)O)c2ccccc12", "OC(=O)Cc1cccc2ccccc12"]})
        wanted = fragments.wanted_candidates(score)
        self.assertEqual(wanted, {"2": {"SIVYRLBDAPKADZ"}})
        (self.dir / "2").mkdir()
        (self.dir / "2" / "C12H10O2.sfd").write_text(SFD, encoding="utf-8")
        kept = fragments.keep_wanted(fragments.msfinder_fragments(self.dir), wanted)
        self.assertEqual(len(kept), 2)
        names = pd.DataFrame({"Updated_NAME": ["2"], "Original_NAME": ["12"]})
        first = fragments.write_table(kept, names, self.dir, "structure_fragments")
        second = fragments.write_table(kept, names, self.dir, "structure_fragments")
        self.assertEqual((first, second), ("structure_fragments.csv.gz", "structure_fragments_1.csv.gz"))
        self.assertEqual(set(pd.read_csv(self.dir / first, dtype={"filename": str})["filename"]), {"12"})


class HighlightTests(unittest.TestCase):
    DISPLAY = "Cc1ccc(C(=O)O)c2ccccc12"   # canonical SMILES as shown in the GUI

    def test_fragment_smiles_is_found_with_any_bond_order(self):
        # a MetFrag radical fragment in another Kekulé form: the naphthalene and the methyl
        atoms = backend.fragment_atoms(self.DISPLAY, {"fragment_smiles": "CC1=CC=CC2=CC=CC=[CH]12"})
        self.assertEqual(len(atoms), 11)

    def test_sirius_atoms_are_mapped_onto_the_displayed_smiles(self):
        # SIRIUS numbers the atoms of its own SMILES; 11-13 are the carboxyl group there
        fragment = {"atoms": "11;12;13", "candidate_smiles": "CC1=CC=C(C2=CC=CC=C12)C(=O)O"}
        atoms = backend.fragment_atoms(self.DISPLAY, fragment)
        from rdkit import Chem

        mol = Chem.MolFromSmiles(self.DISPLAY)
        self.assertEqual(sorted(mol.GetAtomWithIdx(a).GetSymbol() for a in atoms), ["C", "O", "O"])

    def test_fingerprint_smarts(self):
        self.assertEqual(backend.fingerprint_smarts("c[OH] (34 phenol)"), "c[OH]")
        self.assertIsNone(backend.fingerprint_smarts(">= 1 saturated or aromatic heteroatom-containing ring size 6"))
        self.assertEqual(backend.smarts_atoms(self.DISPLAY, "C(=O)[OH]"), [5, 6, 7])
        self.assertEqual(backend.smarts_atoms(self.DISPLAY, "[N]"), [])
        self.assertIsNone(backend.smarts_atoms(self.DISPLAY, None))

    def test_fragments_for_a_candidate(self):
        table = pd.DataFrame([{"filename": "12", "tool": "MetFrag", "Short_InChIKey": "SIVYRLBDAPKADZ", "mz": 141.07,
                               "intensity": None, "formula": "", "fragment_smiles": "C", "atoms": None,
                               "candidate_smiles": ""}])
        found = backend.fragments_for(table, "12", self.DISPLAY)
        self.assertEqual(list(found), ["MetFrag"])
        self.assertIsNone(found["MetFrag"][0]["intensity"])
        self.assertEqual(backend.fragments_for(table, "1", self.DISPLAY), {})


if __name__ == "__main__":
    unittest.main()

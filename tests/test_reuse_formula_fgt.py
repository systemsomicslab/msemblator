"""The structure step reuses the formula step's MS-FINDER .fgt results (mode 2).

MS-FINDER is replaced by a stand-in that writes a deterministic <id>.fgt next to every
<id>.msp, as the console does, without reading FORMULA (which MS-FINDER formula
prediction does not use). The tests check that copying the formula step's results gives
the structure call byte-identical .fgt files to running formula prediction again, and that
the re-run remains the fallback.

Run with:  python -m pytest tests   (or: python -m unittest discover -s tests)
"""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from msemblator.formats.msp_format_change import msp_formula_changer
from msemblator.formats.splitting_msp import read_msp
from msemblator.runners.msfinder_struc_cmd import copy_formula_step_results, process_folder

# id_change.msp as the CLI writes it: NAME is the peak ID.
ID_CHANGE_MSP = """NAME: 1
PRECURSORMZ: 181.0707
PRECURSORTYPE: [M+H]+
FORMULA:
IONMODE: Positive
Num Peaks: 2
85.0284\t1000
163.0601\t500

NAME: 2
PRECURSORMZ: 195.0877
PRECURSORTYPE: [M+H]+
FORMULA:
IONMODE: Positive
Num Peaks: 1
138.0662\t1000

NAME: 3
PRECURSORMZ: 152.0706
PRECURSORTYPE: [M+H]+
FORMULA:
IONMODE: Positive
Num Peaks: 1
110.0600\t1000

NAME: 4
PRECURSORMZ: 120.0808
PRECURSORTYPE: [M+H]+
FORMULA:
IONMODE: Positive
Num Peaks: 1
103.0542\t1000
"""

# Ensemble formulas: spectrum 2 gets a formula MS-FINDER did not list, spectrum 4 none
# (msp_formula_changer drops it, so the structure step never sees it).
ENSEMBLE = pd.DataFrame({"filename": ["1", "2", "3", "4"],
                         "formula": ["C6H12O6", "C9H10N2O", "C8H9NO2", float("nan")]})

# Spectrum 1's ensemble formula is rank 9, outside MS-FINDER's selected top five.
CANDIDATES = {"1": ["C5H8N4O3", "C7H16O5", "C6H8N2O5", "C5H12N2O5", "C8H4O5",
                    "C7H4N2O4", "C4H4N8O", "C5H4N4O4", "C6H12O6"],
              "2": ["C8H10N4O2", "C7H6N6O"], "3": ["C8H9NO2", "C4H5N5O"],
              "4": ["C8H9N"]}


def fake_formula_prediction(folder):
    """Stand-in for MS-FINDER formula prediction: <id>.fgt per <id>.msp, CRLF, FORMULA unread."""
    for msp in sorted(Path(folder).glob("*.msp")):
        blocks = ["Version: 2"]
        for rank, formula in enumerate(CANDIDATES[msp.stem]):
            blocks.append(f"NAME: {formula}\r\nISSELECTED: {rank < 5}\r\nTOTALSCORE: {4.5 - rank:.3f}\r\n"
                          f"Num ProductIon (Formula ExactMass)\r\n")
        (msp.parent / f"{msp.stem}.fgt").write_bytes("\r\n".join(blocks).encode("utf-8"))
        (msp.parent / msp.stem).mkdir(exist_ok=True)


def write_split(msp_path, folder):
    os.makedirs(folder, exist_ok=True)
    for filename, content in read_msp(msp_path).items():
        with open(os.path.join(folder, f"{filename}.msp"), "w", encoding="utf-8") as f:
            f.write(content)


def fgt_bytes(folder):
    return {p.name: p.read_bytes() for p in sorted(Path(folder).glob("*.fgt"))}


class ReuseFormulaStepResults(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.id_change = self.tmp / "id_change.msp"
        self.id_change.write_text(ID_CHANGE_MSP, encoding="utf-8")
        # Formula step: split id_change.msp and run MS-FINDER formula prediction on it.
        self.formula_dir = self.tmp / "formula" / "msfinder_msp"
        write_split(self.id_change, self.formula_dir)
        fake_formula_prediction(self.formula_dir)
        # formula_fixed.msp: id_change.msp with the ensemble formula written into FORMULA.
        self.formula_fixed = self.tmp / "formula_fixed.msp"
        msp_formula_changer(str(self.id_change), ENSEMBLE, str(self.formula_fixed))

    def structure_input(self, name):
        folder = self.tmp / name
        write_split(self.formula_fixed, folder)
        return folder

    def test_copy_gives_the_structure_call_the_rerun_fgt_files(self):
        rerun = self.structure_input("rerun")
        fake_formula_prediction(rerun)
        process_folder(rerun)

        copied = self.structure_input("copied")
        reused, detail = copy_formula_step_results(self.formula_dir, copied)
        self.assertTrue(reused, detail)
        self.assertEqual(detail, "3 spectra")
        process_folder(copied)

        self.assertEqual(sorted(fgt_bytes(copied)), ["1.fgt", "2.fgt", "3.fgt"])
        self.assertEqual(fgt_bytes(copied), fgt_bytes(rerun))
        kept = (copied / "1.fgt").read_text(encoding="utf-8")
        self.assertIn("NAME: C6H12O6", kept)
        self.assertIn("ISSELECTED: True", kept)
        self.assertNotIn("C5H8N4O3", kept)
        absent = (copied / "2.fgt").read_text(encoding="utf-8")
        self.assertEqual(absent, "Version: 2\nNAME: C9H10N2O\nISSELECTED: True\n")

    def test_missing_result_copies_nothing(self):
        (self.formula_dir / "3.fgt").unlink()
        copied = self.structure_input("copied")
        reused, detail = copy_formula_step_results(self.formula_dir, copied)
        self.assertFalse(reused)
        self.assertIn("3.fgt", detail)
        self.assertEqual(fgt_bytes(copied), {})

    def test_different_spectrum_copies_nothing(self):
        msp = self.formula_dir / "1.msp"
        msp.write_text(msp.read_text(encoding="utf-8").replace("163.0601\t500", "163.0601\t501"), encoding="utf-8")
        copied = self.structure_input("copied")
        reused, detail = copy_formula_step_results(self.formula_dir, copied)
        self.assertFalse(reused)
        self.assertIn("1.msp", detail)
        self.assertEqual(fgt_bytes(copied), {})

    def test_no_formula_step_folder(self):
        copied = self.structure_input("copied")
        self.assertFalse(copy_formula_step_results(None, copied)[0])
        self.assertFalse(copy_formula_step_results(self.tmp / "absent", copied)[0])
        self.assertEqual(fgt_bytes(copied), {})


class StructureStepPaths(unittest.TestCase):
    """structure_elucidation: which MS-FINDER calls run, and what the structure call is given."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        id_change = self.tmp / "id_change.msp"
        id_change.write_text(ID_CHANGE_MSP, encoding="utf-8")
        self.formula_dir = self.tmp / "work" / "formula" / "save_folder" / "msfinder_msp"
        write_split(id_change, self.formula_dir)
        fake_formula_prediction(self.formula_dir)
        self.formula_fixed = self.tmp / "formula_fixed.msp"
        msp_formula_changer(str(id_change), ENSEMBLE, str(self.formula_fixed))
        (self.tmp / "msfinder" / "MSFINDER ver 3.61").mkdir(parents=True)

    def run_structure_step(self, formula_folder):
        from msemblator.workflows import struc_main
        calls = []

        def fake_run_msfinder(msfinder_directory, input_path, output_path, method_path, library_path, config,
                              section="structure_prediction"):
            kind = "formula" if "formula" in os.path.basename(method_path) else "structure"
            calls.append(kind)
            if kind == "formula":
                fake_formula_prediction(input_path)
            else:
                self.fed_to_structure = fgt_bytes(input_path)

        name_df = pd.DataFrame({"Updated_NAME": ["1"], "Original_NAME": ["a"]})
        summary = (pd.DataFrame({"filename": ["1"], "score": [1.0]}),
                   pd.DataFrame({"filename": ["1"], "Canonical_SMILES": ["C"]}))
        out = self.tmp / "out"
        out.mkdir(exist_ok=True)
        with mock.patch.multiple(struc_main, WORK_DIR=self.tmp / "work", MSFINDER_DIR=self.tmp / "msfinder",
                                 LIBRARY_DIR=self.tmp / "library", METFRAG_DIR=self.tmp / "metfrag",
                                 SIRIUS_DIR=self.tmp / "sirius", ensure_runtime_directories=mock.DEFAULT,
                                 run_sirius_struc=mock.DEFAULT, creat_metfrag_file=mock.DEFAULT,
                                 run_metfrag_command=mock.DEFAULT, run_msfinder=fake_run_msfinder,
                                 struc_summary=mock.MagicMock(return_value=summary)), \
                mock.patch("builtins.print") as printed:
            failed = struc_main.structure_elucidation(str(self.formula_fixed), str(out), name_df, formula_folder)
        messages = [" ".join(map(str, c.args)) for c in printed.call_args_list]
        return failed, calls, [m for m in messages if m.startswith("MS-FINDER formula prediction")]

    def test_mode2_copies_and_runs_only_the_structure_search(self):
        failed, calls, messages = self.run_structure_step(str(self.formula_dir))
        self.assertEqual(failed, [])
        self.assertEqual(calls, ["structure"])
        self.assertEqual(messages, ["MS-FINDER formula prediction: reusing the formula step's results (3 spectra)"])
        copied = self.fed_to_structure
        self.assertIn(b"NAME: C6H12O6\nISSELECTED: True", copied["1.fgt"])
        self.assertIn(b"NAME: C9H10N2O\nISSELECTED: True", copied["2.fgt"])

        failed, calls, messages = self.run_structure_step(None)
        self.assertEqual(calls, ["formula", "structure"])
        self.assertEqual(messages, ["MS-FINDER formula prediction: running it again (no formula-step results in this run)"])
        self.assertEqual(copied, self.fed_to_structure)

    def test_missing_result_falls_back_to_the_rerun(self):
        (self.formula_dir / "2.fgt").unlink()
        failed, calls, messages = self.run_structure_step(str(self.formula_dir))
        self.assertEqual(failed, [])
        self.assertEqual(calls, ["formula", "structure"])
        self.assertEqual(messages, ["MS-FINDER formula prediction: running it again (formula-step result missing: 2.fgt)"])
        self.assertEqual(sorted(self.fed_to_structure), ["1.fgt", "2.fgt", "3.fgt"])


class CommandLineWiring(unittest.TestCase):
    """Only mode 2, with a formula step whose MS-FINDER run succeeded, hands the folder on."""

    def run_main(self, mode, formula_failures=()):
        from msemblator.cli import msemblator as cli
        from msemblator.paths import FORMULA_MSFINDER_MSP_DIR

        def fake_formula(input_msp, output_dir, name_df, failed_steps=None):
            failed_steps.extend(formula_failures)
            return pd.DataFrame({"filename": [], "formula": []})

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        structure = mock.MagicMock(return_value=[])
        argv = ["msemblator", "--input", str(tmp / "in.msp"), "--output", str(tmp / "out"), "--mode", str(mode)]
        with mock.patch.multiple(cli, validate_runtime=mock.DEFAULT, ensure_runtime_directories=mock.DEFAULT,
                                 WORK_DIR=tmp / "work", modify_msp_data_type=mock.DEFAULT,
                                 convert_name_to_peakid=mock.MagicMock(return_value=("", pd.DataFrame())),
                                 save_updated_msp=mock.DEFAULT, msp_formula_changer=mock.DEFAULT,
                                 formula_elucidation=fake_formula, structure_elucidation=structure), \
                mock.patch.object(sys, "argv", argv), mock.patch.dict(os.environ, {"SIRIUS_USER": ""}), \
                mock.patch("builtins.print"):
            cli.main()
        return structure.call_args.args, str(FORMULA_MSFINDER_MSP_DIR)

    def test_mode2_passes_the_formula_step_folder(self):
        args, folder = self.run_main(2)
        self.assertEqual(args[3], folder)

    def test_mode2_after_a_formula_step_msfinder_failure_reruns(self):
        args, _ = self.run_main(2, formula_failures=["MS-FINDER"])
        self.assertIsNone(args[3])

    def test_mode3_has_no_formula_step(self):
        args, _ = self.run_main(3)
        self.assertEqual(len(args), 3)


if __name__ == "__main__":
    unittest.main()

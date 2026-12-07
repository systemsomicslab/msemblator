import subprocess
import os
import glob
import shutil
import sys
from msemblator.chemistry.convert_struc_data_type import modify_msfinder_config_in_place
from pathlib import Path
import re

def run_msfinder(msfinder_directory, input_path, output_path, method_path, library_path, config,
                 section="structure_prediction"):

    # Modify config before running
    modify_msfinder_config_in_place(method_path, library_path, config, section)

    # Full path to MSFinder executable
    msfinder_exe = os.path.join(msfinder_directory, "MsfinderConsoleApp.exe")

    if not os.path.exists(msfinder_exe):
        raise FileNotFoundError(f"MS-FINDER executable not found: {msfinder_exe}")

    # Prepare command
    command = [
        msfinder_exe,
        "predict",
        "-i", input_path,
        "-o", output_path,
        "-m", method_path
    ]

    # MS-FINDER 3.61 exits with code 1 even after a successful run, so success is
    # judged by the result files it writes, not by the exit code.
    results_before = set(glob.glob(os.path.join(output_path, "*result*.txt")))
    try:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1) as proc:
            for line in proc.stdout:
                print(line, end="")
            return_code = proc.wait()
        if not set(glob.glob(os.path.join(output_path, "*result*.txt"))) - results_before:
            raise RuntimeError(f"MS-FINDER wrote no result files (exit code {return_code}).")

    except Exception as e:
        print(f"An error occurred during MS-FINDER execution: {e}")
        raise

def _msp_lines_without_formula(msp_path):
    lines = Path(msp_path).read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line.split(":", 1)[0].strip().upper() != "FORMULA"]

def copy_formula_step_results(formula_msp_folder, msp_folder):
    """
    Copy the formula step's MS-FINDER formula results (<id>.fgt) next to the structure
    step's <id>.msp files, in place of running MS-FINDER formula prediction again.

    MS-FINDER names each result after its input file, and both steps name the input files
    by read_msp from the same NAME lines (formula_fixed.msp is id_change.msp with only the
    FORMULA field rewritten). MS-FINDER formula prediction does not read FORMULA, so a result
    is reused only when the formula step's <id>.msp equals the structure step's <id>.msp
    apart from that field.

    Returns (True, detail) when the result of every spectrum was copied, otherwise
    (False, reason) without copying anything, so that the caller re-runs formula prediction.
    """
    if not formula_msp_folder:
        return False, "no formula-step results in this run"
    source = Path(formula_msp_folder)
    if not source.is_dir():
        return False, f"formula-step folder not found: {source}"
    msp_paths = sorted(Path(msp_folder).glob("*.msp"))
    if not msp_paths:
        return False, "no structure input spectra"

    copies = []
    for msp_path in msp_paths:
        fgt_path = source / f"{msp_path.stem}.fgt"
        if not fgt_path.is_file():
            return False, f"formula-step result missing: {fgt_path.name}"
        try:
            same_input = _msp_lines_without_formula(source / msp_path.name) == _msp_lines_without_formula(msp_path)
        except (OSError, UnicodeDecodeError):
            same_input = False
        if not same_input:
            return False, f"formula-step input differs from the structure input: {msp_path.name}"
        copies.append((fgt_path, msp_path.with_suffix(".fgt")))

    for fgt_path, target in copies:
        shutil.copyfile(fgt_path, target)
    return True, f"{len(copies)} spectra"

def extract_formulas_from_msp(msp_path):
    msp_path = Path(msp_path)
    txt = msp_path.read_text(encoding="utf-8", errors="ignore").strip()
    entries = re.split(r"\r?\n\r?\n+", txt) if txt else []
    formulas = set()

    for ent in entries:
        m = re.search(r"(?mi)^FORMULA:[ \t]*([^\r\n]+)", ent)
        if m:
            formula = m.group(1).strip()
            if formula:
                formulas.add(formula)

    return formulas

def parse_fgt_records(fgt_path):
    fgt_path = Path(fgt_path)
    txt = fgt_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"(?m)^NAME:", txt)
    if not m:
        return "", []  

    header = txt[:m.start()].strip("\r\n")
    body = txt[m.start():]

    starts = [m.start() for m in re.finditer(r"(?m)^NAME:", body)]
    records = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(body)
        rec = body[s:e].strip("\r\n")
        name_val = rec.splitlines()[0].split("NAME:", 1)[1].strip()
        records.append((name_val, rec))

    return header, records

def process_folder(folder):
    """Give structure search only the ensemble formulas, all explicitly selected.

    FormulaResultParcer.FormulaResultReader reconstructs the formula (including mass)
    from NAME and initializes empty fragment lists. For an absent formula, NAME and
    ISSELECTED are sufficient; do not copy scores/fragments from a different formula.
    See docs/msfinder-ensemble-formula.md for the upstream reader and console path.
    """
    folder = Path(folder)
    for msp_path in folder.glob("*.msp"):
        formulas = extract_formulas_from_msp(msp_path)
        if not formulas:
            print(f"[SKIP] No ensemble formula: {msp_path.name}")
            continue
        fgt_path = msp_path.with_suffix(".fgt")
        header, records = parse_fgt_records(fgt_path) if fgt_path.exists() else ("", [])
        matched_blocks = []
        matched_formulas = set()
        for name, rec in records:
            if name not in formulas:
                continue
            if re.search(r"(?mi)^ISSELECTED:", rec):
                rec = re.sub(r"(?mi)^ISSELECTED:[^\r\n]*", "ISSELECTED: True", rec)
            else:
                rec += "\nISSELECTED: True"
            matched_blocks.append(rec)
            matched_formulas.add(name)
        for formula in sorted(formulas - matched_formulas):
            if not re.fullmatch(r"(?:(?:C|H|N|O|P|S|F|Cl|Br|I|Si)[0-9]*)+", formula):
                print(f"[SKIP] Unsupported MS-FINDER ensemble formula {formula!r}: {msp_path.name}")
                continue
            matched_blocks.append(f"NAME: {formula}\nISSELECTED: True")

        out_path = fgt_path
        with out_path.open("w", encoding="utf-8", newline="\n") as f:
            if header:
                f.write(header + "\n")
            f.write("\n\n".join(matched_blocks) + "\n")

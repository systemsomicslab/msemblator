"""Fragment annotations of the structure candidates, for the GUI.

structure_fragments.csv.gz: the peaks each tool explains, per structure candidate.
  MS-FINDER  .sfd files of the structure search (fragment SMILES of each peak)
  MetFrag    the FragmentSmilesPSV output (fragment SMILES of each explained peak)
  SIRIUS     optional (structure_prediction.sirius.fragments_and_fingerprint):
             substructure annotations read from the SIRIUS project through the
             SIRIUS REST service, as atoms of the candidate
sirius_fingerprints.csv.gz: the molecular properties CSI:FingerID predicts (p >= 0.5)
  for the top formula of each spectrum, with their SMARTS (same option).

Only the candidates the GUI shows near the top of structure_score are kept, so
the files stay small.
"""
from __future__ import annotations

import glob
import json
import os
import socket
import subprocess
import time
import urllib.parse
import urllib.request

import pandas as pd

COLUMNS = ["filename", "tool", "Short_InChIKey", "candidate_smiles", "mz", "intensity", "formula",
           "fragment_smiles", "atoms"]
FINGERPRINT_COLUMNS = ["filename", "formula", "adduct", "index", "probability", "description", "type", "F1"]
TOP_CANDIDATES = 20          # MS-Emblator ranks whose fragments are written (MS-FINDER, MetFrag)
SIRIUS_TOP_CANDIDATES = 5    # SIRIUS costs about 1 s per spectrum, so fewer candidates
FINGERPRINT_MIN_PROBABILITY = 0.5


def _short_key(inchikey) -> str:
    return str(inchikey or "").strip()[:14]


def _float(text, default=None):
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


# --- MS-FINDER ---------------------------------------------------------------------

def read_sfd(path, filename) -> list[dict]:
    """Fragments of every candidate in one MS-FINDER structure result (.sfd) file."""
    rows, candidate, header, remaining = [], {}, [], 0
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.rstrip("\r\n")
            if remaining:
                remaining -= 1
                record = dict(zip(header, line.split("\t")))
                mz = _float(record.get("M/Z"))
                if mz is None:
                    continue
                rows.append({"filename": filename, "tool": "MS-FINDER",
                             "Short_InChIKey": _short_key(candidate.get("INCHIKEY")),
                             "candidate_smiles": candidate.get("SMILES", ""), "mz": mz,
                             "intensity": _float(record.get("Intensity")), "formula": record.get("Formula", ""),
                             "fragment_smiles": record.get("SMILES", ""), "atoms": ""})
            elif line.startswith("NAME:"):
                candidate = {}
            elif line.startswith("Num Fragment"):
                # "Num Fragment VS2 (M/Z Intensity ... SMILES ...): 4"
                header = line[line.find("(") + 1:line.rfind(")")].split() if "(" in line else []
                remaining = int(_float(line.rsplit(":", 1)[1], 0)) if header else 0
            elif ":" in line:
                key, _, value = line.partition(":")
                candidate[key.strip()] = value.strip()
    return rows


def msfinder_fragments(msp_folder) -> pd.DataFrame:
    """msfinder_msp/<spectrum>/<formula>.sfd of the MS-FINDER structure search."""
    rows = []
    for path in glob.glob(os.path.join(msp_folder, "*", "*.sfd")):
        rows += read_sfd(path, os.path.basename(os.path.dirname(path)))
    return pd.DataFrame(rows, columns=COLUMNS)


# --- MetFrag -----------------------------------------------------------------------

def _peak_intensities(path) -> dict:
    peaks = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) >= 2 and _float(parts[0]) is not None:
                    peaks[round(float(parts[0]), 4)] = _float(parts[1])
    return peaks


def read_metfrag_psv(path, filename, intensities=None) -> list[dict]:
    """Explained peaks of every candidate in a MetFrag FragmentSmilesPSV file.

    MetFrag 2.5.0 writes one value more than the header names (after Identifier),
    so the columns before it are read from the start and FormulasOfExplPeaks,
    the last one, from the end.
    """
    intensities = intensities or {}
    rows = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        header = handle.readline().rstrip("\r\n").split("|")
        if not {"SmilesOfExplPeaks", "SMILES", "InChIKey"} <= set(header):
            return rows
        at = {name: header.index(name) for name in ("SmilesOfExplPeaks", "SMILES", "InChIKey")}
        formulas_last = header[-1] == "FormulasOfExplPeaks"
        for line in handle:
            fields = line.rstrip("\r\n").split("|")
            if len(fields) <= max(at.values()):
                continue
            inchikey = fields[at["InChIKey"]]
            if len(_short_key(inchikey)) != 14 or "-" not in inchikey:
                continue   # not the column layout this reader knows
            formulas = {}
            if formulas_last:
                for item in fields[-1].split(";"):
                    mz, _, formula = item.partition(":")
                    formulas[mz] = formula
            for item in fields[at["SmilesOfExplPeaks"]].split(";"):
                mz, _, smiles = item.partition(":")
                value = _float(mz)
                if value is None or not smiles:
                    continue
                rows.append({"filename": filename, "tool": "MetFrag", "Short_InChIKey": _short_key(inchikey),
                             "candidate_smiles": fields[at["SMILES"]], "mz": value,
                             "intensity": intensities.get(round(value, 4)), "formula": formulas.get(mz, ""),
                             "fragment_smiles": smiles, "atoms": ""})
    return rows


def metfrag_fragments(metfrag_dir) -> pd.DataFrame:
    """<spectrum>.psv written next to <spectrum>.xls by MetFrag (MetFragCandidateWriter = XLS,FragmentSmilesPSV)."""
    rows = []
    for path in glob.glob(os.path.join(metfrag_dir, "*.psv")):
        name = os.path.splitext(os.path.basename(path))[0]
        peaks = _peak_intensities(os.path.join(metfrag_dir, f"{name}_peaklist.txt"))
        rows += read_metfrag_psv(path, name, peaks)
    return pd.DataFrame(rows, columns=COLUMNS)


# --- SIRIUS (REST service) -----------------------------------------------------------

def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class SiriusService:
    """SIRIUS started as a local REST service (sirius service) for one project; stopped on exit."""

    def __init__(self, sirius_path, project_path, start_timeout=180):
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}/api"
        self.process = subprocess.Popen([sirius_path, "service", "--port", str(self.port)],
                                        cwd=os.path.dirname(sirius_path), stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.time() + start_timeout
            while True:
                try:
                    self.get("/projects")
                    break
                except OSError:
                    if self.process.poll() is not None or time.time() > deadline:
                        raise RuntimeError("the SIRIUS service did not start")
                    time.sleep(0.5)
            self.request("PUT", "/projects/msemblator", pathToProject=os.path.abspath(project_path))
        except Exception:
            self.close()
            raise

    def request(self, method, path, raw=False, **params):
        url = self.base + path + ("?" + urllib.parse.urlencode(params) if params else "")
        with urllib.request.urlopen(urllib.request.Request(url, method=method), timeout=300) as response:
            body = response.read()
        if raw:
            return body.decode("utf-8", errors="replace")
        return json.loads(body) if body else None

    def get(self, path, **params):
        return self.request("GET", path, **params)

    def close(self):
        if self.process.poll() is None:
            if os.name == "nt":   # also its Java child process
                subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"], capture_output=True,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            else:
                self.process.kill()
        self.process.wait()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _fragment_smiles(smiles, atoms) -> str:
    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not atoms or max(atoms) >= mol.GetNumAtoms():
            return ""
        return Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms))
    except Exception:
        return ""


def _fingerprint_definitions(service, charge, cache) -> pd.DataFrame:
    if charge not in cache:
        text = service.request("GET", "/projects/msemblator/fingerid-data", raw=True, charge=charge)
        lines = [line for line in text.splitlines() if line.strip()]
        rows = [line.split("\t") for line in lines[1:]]
        table = pd.DataFrame(rows, columns=lines[0].split("\t")) if rows else pd.DataFrame()
        cache[charge] = table.set_index(table["relativeIndex"].astype(int)) if not table.empty else table
    return cache[charge]


def sirius_annotations(sirius_path, project_path, wanted, log=print):
    """SIRIUS fragments of the wanted candidates and the predicted fingerprint of each spectrum.

    wanted: {spectrum name: set of Short InChIKeys}. Returns (fragments, fingerprints).
    """
    fragments, fingerprints, definitions = [], [], {}
    with SiriusService(sirius_path, project_path) as service:
        project = "/projects/msemblator"
        features = {str(f.get("name")): f for f in service.get(f"{project}/aligned-features") or []}
        for name, keys in wanted.items():
            feature = features.get(str(name))
            if feature is None:
                continue
            fid = feature["alignedFeatureId"]
            try:
                formulas = service.get(f"{project}/aligned-features/{fid}/formulas") or []
            except OSError as exc:
                log(f"SIRIUS annotations of {name}: {exc}")
                continue
            fingerprint_done = False
            for formula in sorted(formulas, key=lambda f: f.get("rank") or 0):
                base = f"{project}/aligned-features/{fid}/formulas/{formula['formulaId']}"
                try:
                    structures = service.get(f"{base}/db-structures") or []
                except OSError:
                    structures = []
                for structure in structures:
                    key = _short_key(structure.get("inchiKey"))
                    if key not in keys:
                        continue
                    try:
                        spectrum = service.get(f"{base}/structures/{structure['inchiKey']}/annotated-spectrum") or {}
                    except OSError:
                        continue
                    smiles = structure.get("smiles", "")
                    for peak in spectrum.get("peaks") or []:
                        annotation = peak.get("peakAnnotation") or {}
                        atoms = annotation.get("substructureAtoms") or []
                        if not atoms:
                            continue
                        fragments.append({"filename": name, "tool": "SIRIUS", "Short_InChIKey": key,
                                          "candidate_smiles": smiles, "mz": peak.get("mz"),
                                          "intensity": peak.get("intensity"),
                                          "formula": annotation.get("molecularFormula", ""),
                                          "fragment_smiles": _fragment_smiles(smiles, atoms),
                                          "atoms": ";".join(str(a) for a in atoms)})
                if not fingerprint_done:
                    try:
                        probabilities = service.get(f"{base}/fingerprint")
                    except OSError:
                        probabilities = None   # SIRIUS keeps fingerprints only for some formulas
                    if probabilities:
                        fingerprint_done = True
                        table = _fingerprint_definitions(service, int(feature.get("charge") or 1), definitions)
                        for index, probability in enumerate(probabilities):
                            if probability is None or probability < FINGERPRINT_MIN_PROBABILITY:
                                continue
                            entry = table.loc[index] if index in table.index else {}
                            fingerprints.append({
                                "filename": name, "formula": formula.get("molecularFormula", ""),
                                "adduct": formula.get("adduct", ""),
                                "index": int(entry.get("absoluteIndex", index)), "probability": float(probability),
                                "description": entry.get("description", ""), "type": entry.get("TypeName", ""),
                                "F1": _float(entry.get("F1"))})
    return pd.DataFrame(fragments, columns=COLUMNS), pd.DataFrame(fingerprints, columns=FINGERPRINT_COLUMNS)


# --- selection and output ----------------------------------------------------------------

def short_inchikeys(smiles_list) -> list[str]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    keys = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(str(smiles)) if isinstance(smiles, str) else None
        keys.append(Chem.MolToInchiKey(mol)[:14] if mol is not None else "")
    return keys


def wanted_candidates(result_score, top=TOP_CANDIDATES, tool=None) -> dict:
    """{spectrum: Short InChIKeys} of the candidates ranked <= top in structure_score (optionally of one tool)."""
    table = result_score[pd.to_numeric(result_score["rank"], errors="coerce") <= top]
    if tool:
        table = table[table["Used_Tool"].astype(str).str.contains(f"{tool}_Rank", regex=False)]
    wanted = {}
    for name, key in zip(table["filename"].astype(str), short_inchikeys(table["Canonical_SMILES"])):
        if key:
            wanted.setdefault(name, set()).add(key)
    return wanted


def keep_wanted(table, wanted) -> pd.DataFrame:
    if table.empty:
        return table
    mask = [key in wanted.get(str(name), ()) for name, key in zip(table["filename"], table["Short_InChIKey"])]
    return table[mask]


def write_table(table, name_df, output_dir, stem) -> str:
    """<stem>.csv.gz (or <stem>_1.csv.gz, ...) in output_dir, with the input MSP names."""
    names = dict(zip(name_df["Updated_NAME"].astype(str), name_df["Original_NAME"].astype(str)))
    table = table.copy()
    table["filename"] = table["filename"].astype(str).map(names).fillna(table["filename"])
    counter, name = 0, f"{stem}.csv.gz"
    while os.path.exists(os.path.join(output_dir, name)):
        counter += 1
        name = f"{stem}_{counter}.csv.gz"
    table.to_csv(os.path.join(output_dir, name), index=False, compression="gzip")
    return name

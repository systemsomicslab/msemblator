# GLACIER structure features

This module compares measured MS/MS spectra with GLACIER predicted spectra and
turns the similarities into ranker features. It is the planned replacement for
SIRIUS in structure annotation (MetFrag + GLACIER + MS-FINDER).

What it does:

- For each measured spectrum, it takes every library compound with the same
  molecular formula and adduct as the query. No MS1 or precursor m/z filter is
  used to pick candidates.
- It scores the measured spectrum against each candidate's predicted spectra
  (10 and 40 eV) with cosine, reverse cosine and spectral entropy.
- It writes one feature row per candidate structure (Short InChIKey), plus
  optional labels and accuracy.

GLACIER can also run inside MS-Emblator's structure elucidation with
`msemblator --structure_tools glacier` (MS-FINDER, GLACIER, MetFrag) or `all`
(with SIRIUS as well); see "Selecting annotation tools" in `README.md`. That
needs a ranking model trained for the combination, which does not exist yet.
The default combination (MS-FINDER, SIRIUS, MetFrag, `models/structure`) is
unchanged, and GLACIER features are never given to its model.

The spectral search writes raw features. The NIST26 fitting script below produces a
reusable transformation and a GLACIER-only candidate scorer.

## Quick start

```powershell
conda activate msemblator

# 1. The GLACIER packages are part of the MS-Emblator environment (environment.yml
#    -> requirements-extras.txt). Only for an environment created before that:
python -m pip install -r envs/glacier/requirements-glacier.txt

# 2. Unit tests (synthetic libraries; no real data needed)
python -m unittest discover -s tests/glacier -t .

# 3. Features for an MSP file
python scripts/glacier/run_glacier_features.py `
  --input path\to\queries.msp `
  --output path\to\output_folder
```

Before step 3, put the predicted libraries in `external/glacier/` (see
[Libraries](#libraries)).

## Set-up

| Package | Version | Used for | License |
| --- | --- | --- | --- |
| msentity | 1.2.3 | reading MSP and MSDS | MIT |
| msentity-similarity | 2.1.0 | every similarity: cosine, reverse cosine, spectral entropy (also modified cosine, BONANZA, unweighted entropy) | MIT |

- msentity-similarity 2.1.0 requires exactly msentity 1.2.3. Spectral entropy is part of it from 2.1.0; the `ms_entropy` package is no longer used.
- The `msemblator` environment sets `PYTHONNOUSERSITE=1`. The packages must be
  installed into the environment itself; a copy in the user site-packages
  (`%APPDATA%\Python`) is ignored.

## Libraries

Put one MSDS file per adduct in `external/glacier/`. The folder is in
`.gitignore`. The file names are set in `config/glacier.yaml`:

| Adduct | File name |
| --- | --- |
| `[M-H]-` | `M_minus_H_predictions.msds` |
| `[M-H2O-H]-` | `M_minus_H2O_minus_H_predictions.msds` |
| `[M-H2O+H]+` | `M_minus_H2O_plus_H_predictions.msds` |
| `[M+H]+` | `M_plus_H_predictions.msds` |
| `[M+Na]+` | `M_plus_Na_predictions.msds` |
| `[M+NH4]+` | `M_plus_NH4_predictions.msds` |

A file with one of these names is used as soon as it is in the folder. No code
change is needed. If an adduct's file is not there yet, its queries get the
status `library_not_available` and the other adducts are still processed.

Only one library is held in memory at a time. Queries are grouped by adduct,
and each library is released after use. The `[M-H]-` library holds 1.05 M
spectra and takes about 1.3 GB.

### Library columns

Each library is read with msentity. The first column present is used:

| Field | Columns |
| --- | --- |
| spectrum ID | `SPECID`, `SpecID`, `SCANS`, `TITLE` |
| structure | `INCHIKEY` / `InChIKey`, `SMILES` (Short InChIKey falls back to RDKit from SMILES) |
| formula | `FORMULA`, `Formula` |
| adduct | `ION`, `AdductType`, `PredictionAdduct` |
| collision energy (eV) | `PredictionCollisionEnergyEV`, `CollisionEnergy`, `COLLISIONENERGY` |
| precursor m/z | `PrecursorMZ`, `PEPMASS`, `PredictionPrecursorMZ` |

### Adding or renaming a library

1. Put the MSDS in `external/glacier/` under the name in the table above. To use
   another name or folder, change `libraries` or `library_dir` in
   `config/glacier.yaml` (an absolute path is also accepted).
2. Check the adduct spelling in the library (`ION` column). Spellings in
   `adduct_aliases` are accepted, for example `[M+H-H2O]+` for `[M-H2O+H]+`.
   Spaces are ignored, and `1+` / `1-` is read as `+` / `-`.
   - If no spectrum of the file matches the adduct, the run reports the library
     as unusable. The message lists the spellings found in the file; add them
     to `adduct_aliases`.
3. Leave `formula_basis` on `auto`. The module detects whether `FORMULA` is the
   neutral molecule M or already includes the neutral part of the adduct (for
   example M − H2O for `[M-H2O+H]+`). See [Formula basis](#formula-basis).
4. Run with `--limit 100` first and check `glacier.log`. Each library logs a
   line like
   `[M+H]+ M_plus_H_predictions.msds: 199816 of 199816 spectra usable, 14550 formulas, formula basis neutral`.
5. If the adduct should get a one-hot feature column, add it to
   `adduct_features`. The default list holds the six adducts of the current
   structure models, so `[M-H2O+H]+` and `[M-H2O-H]-` rows have all one-hot
   columns at 0.

A new adduct that is not in the table (for example `[M+Cl]-`) works the same
way: add a line to `libraries` with its file name.

## Running

`scripts/glacier/run_glacier_features.py` processes every adduct in the input
that has a library. Run it from the repository root in the `msemblator`
environment.

### NIST26, correct-formula condition, with labels and the train/test split

```powershell
python scripts/glacier/run_glacier_features.py `
  --input E:\MS-Emblator\data\nist26\NIST26_id_ML.msp `
  --reference E:\MS-Emblator\data\nist26\NIST26_id_ML.msp `
  --output E:\MS-Emblator\data\nist26\tools_result\structure\glacier\M_minus_H `
  --adducts "[M-H]-" `
  --split train=E:\MS-Emblator\data\nist26\NIST26_id_train.msp `
  --split test=E:\MS-Emblator\data\nist26\NIST26_id_test.msp
```

Leave out `--adducts` to process every adduct that has a library, into one
output folder. The `adduct` column tells the rows apart.

### Other common runs

```powershell
# Quick check of a new library: first 100 spectra of one adduct
python scripts/glacier/run_glacier_features.py --input queries.msp --output out_test `
  --adducts "[M+H]+" --limit 100

# Predicted-formula condition: formulas from a CSV instead of the MSP FORMULA field
python scripts/glacier/run_glacier_features.py --input queries.msp --output out_pred `
  --formula-table predicted_formulas.csv

# Without precursor peak removal (scores the spectra as they are)
python scripts/glacier/run_glacier_features.py --input queries.msp --output out_raw `
  --remove-precursor off

# Another settings file
python scripts/glacier/run_glacier_features.py --input queries.msp --output out `
  --config my_glacier.yaml
```

Existing output files are not replaced unless `--overwrite` is given. An output
file may not replace an input file.

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--input` | required | MSP with the measured spectra. |
| `--output` | required | Output folder (created if needed). |
| `--config` | `config/glacier.yaml` | Settings file. |
| `--reference` | none | Answers for the label `TF` and the accuracy table: an MSP with InChIKey/SMILES, or a CSV such as `nist26_answer_id.csv`. Answers are used for nothing else. |
| `--formula-table` | none | CSV with `formula` and `filename` (MSP NAME) or `query_index`. Replaces the MSP formula field. |
| `--adducts` | all | Process only these adducts; aliases are accepted. Other spectra get `not_selected`. |
| `--limit N` | none | Process only the first N eligible spectra. |
| `--split NAME=MSP` | none | Adds a `split` column: spectra whose NAME is in MSP get NAME. Repeatable. |
| `--ms2-tolerance`, `--ms2-tolerance-unit` | 20, ppm | Fragment peak matching tolerance. |
| `--similarities` | `cosine reverse_cosine entropy` | Similarities to calculate. |
| `--remove-precursor {off,measured,both}` | `measured` | Where the precursor peak is removed. |
| `--precursor-tolerance`, `--precursor-tolerance-unit` | 20, ppm | Window for the precursor peak. |
| `--overwrite` | off | Replace existing output files. |

The command-line options override the settings file for that run only.

### Input MSP

The query MSP is read with msentity. Each spectrum needs:

| Field | Use |
| --- | --- |
| `NAME` | Becomes `filename`, the key shared with the MetFrag / MS-FINDER tables. |
| `PRECURSORTYPE` (adduct) | Chooses the library. Adducts without a library get `unsupported_adduct`. |
| `FORMULA` | The neutral molecular formula used to pick candidates (or `--formula-table`). |
| `PRECURSORMZ` | Only used for precursor peak removal. Spectra without it are scored unchanged. |
| peaks | The MS2 spectrum. |

Answer fields in the query MSP (InChIKey, SMILES) are not read. Answers come
only from `--reference`.

### Formula used for each query

The query formula is the neutral molecular formula decided before structure
annotation. By default it is read from the MSP `FORMULA` field. This is what the
default workflow writes into the MSP: the top formula in mode 2, or the user's
formula in mode 3.

- **Correct-formula condition:** run on `NIST26_id_ML.msp`, whose `FORMULA` is
  the answer.
- **Predicted-formula condition:** pass the predicted formulas with
  `--formula-table`.

With `--reference`, `glacier_summary.json` reports in `formula_condition` where
the formulas came from and how many equal the reference formula.

### Using it from Python

```python
from msemblator.glacier import load_config, run_glacier
from msemblator.glacier.integration import merge_with_candidates

config = load_config()                      # config/glacier.yaml
result = run_glacier("queries.msp", config, adducts=["[M-H]-"])
result.features   # one row per (query, Short InChIKey)
result.raw        # one row per (query, predicted spectrum)
result.queries    # one row per input spectrum, with status

# Join with a MetFrag / MS-FINDER table keyed by (filename, adduct, Short_InChIKey)
merged = merge_with_candidates(existing_candidates, result.features)
```

`load_config(path, overrides)` accepts a dict of single settings to replace, for
example `{"similarities": ["cosine"]}`.

## Settings (`config/glacier.yaml`)

| Setting | Default | Meaning |
| --- | --- | --- |
| `library_dir` | `external/glacier` | Library folder, relative to the repository root. |
| `libraries` | six adducts | Adduct → MSDS file. |
| `adduct_aliases` | dehydrated and NH4 spellings | Other spellings, used for the query MSP and the libraries. |
| `formula_basis` | `{default: auto}` | `auto`, `neutral` or `modified`, per adduct. |
| `collision_energies` | `[10, 40]` | Energies (eV) that become features. |
| `ms2_tolerance`, `ms2_tolerance_unit` | 20, ppm | Fragment matching tolerance. |
| `intensity_exponent` | 1.0 | Intensities are used as they are. |
| `similarities` | `[cosine, reverse_cosine, entropy]` | Also `modified_cosine`, `bonanza`, `unweighted_entropy`. Each adds five features. |
| `precursor_peak_removal` | on, `measured`, 20 ppm | See [Precursor peak removal](#precursor-peak-removal). |
| `threads` | 0 | Threads inside msentity-similarity (0 = its default). |
| `adduct_features` | six MS-Emblator adducts | One-hot columns, named as in the existing structure features. |
| `query_columns`, `library_columns` | see the file | Metadata column names. |

Use single quotes for Windows paths in YAML. In double quotes, `\n`, `\t` and so
on are read as escapes.

## How the scores are calculated

### Candidates

Candidates are all library spectra of the query's adduct whose formula has the
same element counts as the query formula (a Hill-order key).

- No precursor m/z or MS1 tolerance is used.
- The formula is never changed or re-ranked.
- Spectra of other adducts are never compared.
- Formulas with elements that have no mass in `atomic_data.yaml` (As, Se, Ge)
  are still matched; they are only left out of the formula-basis mass check.

### Formula basis

The query formula is always the neutral molecule M. When a library is loaded,
the module computes the precursor m/z from `FORMULA` in two ways:

- **neutral:** `FORMULA` is the neutral molecule M.
- **modified:** `FORMULA` already includes the neutral part of the adduct, for
  example M − H2O for `[M-H2O+H]+`.

It compares both with the library precursor m/z on up to 2,000 spectra and uses
whichever matches at least 95% of them. For "modified", the query formula is
converted once (M → M − H2O); it is never converted twice. If neither definition
fits, the library is reported as unusable. To force one definition, set for
example `formula_basis: {'[M-H2O+H]+': modified}`.

The `[M-H]-` library uses the neutral formula (all checked spectra matched).

### Peaks

Measured peaks that are not finite, or have m/z ≤ 0 or intensity ≤ 0, are
dropped and counted in `n_invalid_peaks`. By default the precursor peak is also
removed from the measured spectra (below). No other peak removal or intensity
transform is applied. Predicted spectra are used as stored, with base peak = 1.

### Precursor peak removal

`precursor_peak_removal` is on by default with `spectra: measured`. The
precursor peak is removed from the measured MS2 peak list before any similarity
is calculated. The precursor is the base peak of most measured spectra; keeping
it raised the scores of wrong candidates (see
[the comparison](#precursor-peak-removal-comparison)). Use
`--remove-precursor off`, or `enabled: false` in the settings, to score the
spectra as they are.

- A peak is the precursor peak when `|peak m/z − precursor m/z| ≤ tolerance`.
  In ppm, the tolerance is relative to the precursor m/z.
- The precursor m/z is the spectrum's own metadata value: `PRECURSORMZ` of the
  query MSP, and `PrecursorMZ` of the library.
- This tolerance is separate from `ms2_tolerance`. Neither is used to select
  candidates.

| `spectra` | Peaks removed from |
| --- | --- |
| `measured` (default) | measured spectra only |
| `both` | measured and GLACIER predicted spectra |

How removal is recorded:

- `glacier_query_status.csv` has `precursor_peak_removal`
  (`removed` / `not_found` / `no_precursor_mz` / `off`) and
  `n_precursor_peaks_removed`.
- A measured spectrum with no peak left gets the status `no_valid_peaks`.
- `n_peaks_measured` and `n_peaks_predicted` in the raw output count the peaks
  actually used.
- The totals are in `glacier_summary.json` under `precursor_peak_removal`.

### Matching (msentity-similarity)

- Tolerance: 20 ppm by default, measured on the mean of the two m/z values,
  bounds included.
- Each peak pairs at most once, closest pairs first.
- The measured spectrum is the **query** (first argument) and the predicted
  spectrum is the **reference**:

```text
cosine         = Σ a·r (matched pairs) / (‖a‖ · ‖r‖)
reverse_cosine = Σ a·r (matched pairs) / (‖a matched‖ · ‖r‖)
```

Measured peaks that GLACIER did not predict do not lower `reverse_cosine`.
Predicted peaks without a measured partner still do.

The raw output keeps the share of matched intensity:
`peak_intensity_coverage_measured` and `peak_intensity_coverage_predicted`.
Each is Σx² over the matched peaks divided by Σx² over all peaks.
msentity-similarity does not report a matched peak count.

### Spectral entropy (msentity-similarity)

`entropy` is the weighted spectral entropy similarity (Li et al., 2021),
calculated by msentity-similarity 2.1 on the same one-to-one peak pairs as
cosine:

- intensities are normalized to sum to 1;
- a spectrum with entropy H < 3 is reweighted, p^(0.25 + 0.25 H), and
  normalized again (`unweighted_entropy` skips this step);
- each matched pair adds (f(p + q) − f(p) − f(q)) / 2, with f(x) = x log2 x;
- the spectra are not cleaned: no noise filter and no merging of close peaks.

Until 2026-11-27 the `ms_entropy` package (MSEntropy) was used. MSEntropy
removes peaks below 1% of the base peak, merges peaks closer than
2 × tolerance, pairs the first eligible peaks in m/z order and measures ppm
from the measured peak. On the NIST26 [M-H]- pairs the two calculations
correlate with r = 0.91 (median absolute difference 0.002; 66% of pairs
differ by less than 0.01). The top entropy candidate is the same for 74% of
the spectra, and Top-1 accuracy is 50.6% against 50.2% before.

### Value range

Scores are between 0 and 1. A pair with no matched peaks scores 0. A failed
calculation is NaN, with status `similarity_failed`, and is never 0.

## Features (`glacier_features.csv`)

There is one row per (query, Short InChIKey). Each similarity S (Cosine,
Reverse, Entropy) adds five raw, unnormalized features:

| Column | Meaning |
| --- | --- |
| `GLACIER_S_CE10`, `GLACIER_S_CE40` | Best score of the candidate's predicted spectra at that energy. NaN if the library has none. |
| `GLACIER_S_Max` | Maximum over the configured energies, taken for each similarity separately. |
| `GLACIER_S_Rank` | 1 = highest Max within the query. Ties are ordered by Short InChIKey. |
| `GLACIER_S_ScoreDiff` | Max minus the Max of the next rank. 0 for the last rank. |

One more feature describes the query rather than the candidate:

| Column | Meaning |
| --- | --- |
| `GLACIER_Candidate_Count` | Number of candidate structures (Short InChIKeys) GLACIER scored for the query. Same value on every row of the query. |

With the default three similarities there are 3 × 5 + 1 = 16 features.

- Rank and ScoreDiff follow the existing MetFrag / MS-FINDER definitions in
  `metfrag_summary.py` and `msfinder_struc_summary.py`: rank by order within the
  query, and the difference to the next candidate.
- The candidate count matters because rank and score mean different things
  depending on it. In NIST26 [M-H]-, 815 queries had a single candidate, and
  99% of them had the answer at rank 1. Queries with more than 100 candidates
  had it at rank 1 in 2–7% of cases, depending on the similarity.
- Missing values are left as NaN. The existing pipeline fills missing tool
  scores with 0; that choice, and any normalization, belong to the training
  step.
- If a Short InChIKey has several spectra at one energy (for example
  stereoisomers), the raw output keeps all of them and the feature takes the
  maximum.
- Library spectra without an energy are kept in the raw output but are not used
  for features. Spectra at an energy that is not configured are skipped.

Other columns:

| Column | Meaning |
| --- | --- |
| `filename`, `adduct`, `Short_InChIKey`, `SMILES` | Same keys as the existing structure tables. `filename` is the MSP NAME. |
| `query_index` | 1-based position in the MSP. |
| `formula`, `InChIKey` | Query formula, and the first InChIKey of the candidate. |
| `n_spectra`, `n_inchikeys`, `n_collision_energies` | Number of predicted spectra behind the candidate. Use these to check for bias from unequal spectrum counts. |
| `adduct_*` | The existing one-hot adduct columns. |
| `reference_Short_InChIKey`, `TF` | Only with `--reference`. |
| `split` | Only with `--split`. |

### Fitting a transformation on NIST26

From the repository root, run:

```powershell
python scripts/glacier/fit_nist26_transform.py `
  --input E:\MS-Emblator\data\nist26\tools_result\structure\glacier `
  --output outputs/nist26_glacier_transform
```

The script checks the CE10, CE40 and Max columns against the pair-level output.
It uses the 15 cosine, reverse cosine and weighted entropy features and the candidate
count. It compares standardization alone, square root for similarities and gaps
plus log1p for ranks and counts, and empirical quantile maps to uniform or normal
distributions. All four use median imputation and final standardization. Each
is evaluated with the same logistic regression. Each query has unit weight,
shared equally between the labels present and then between candidates of each label.
The highest pooled out-of-fold Top-1 on five training folds determines the choice,
with mean reciprocal rank breaking ties. Folds group queries by reference Short
InChIKey. The final transform and scorer are fit on the supplied train split.

Load the fitted artifacts with the project's scikit-learn 1.6.1 environment:

```python
from pathlib import Path
import joblib
import pandas as pd

out = Path("outputs/nist26_glacier_transform")
rows = pd.read_csv("glacier_features.csv")
features = joblib.load(out / "glacier_feature_transform.pkl").transform(rows)
scores = joblib.load(out / "glacier_candidate_scorer.pkl").decision_function(rows)
ranked = rows.assign(score=scores).sort_values(
    ["filename", "score", "Short_InChIKey"], ascending=[True, False, True]
)
```

`nist26_glacier_features.pkl` is a pandas candidate table with the three raw
Max scores, the 16 `transformed_` columns, identifiers, adducts, split and answer
labels. The transformer accepts rows from `glacier_features.csv` with their original
column names. Apply it to scored candidate rows before filling missing tool scores.
`evaluation.csv` contains training-fold comparisons and held-out Top-1/5/10 and
mean reciprocal rank, with candidate-free queries counted as misses. The adduct
breakdown uses the measured adduct, including the chloride and formate queries
searched against the deprotonated library.

### Joining with MetFrag / MS-FINDER

`integration.merge_with_candidates()` joins the features with a MetFrag /
MS-FINDER table on (`filename`, `adduct`, `Short_InChIKey`):

- The join is an outer join, so candidates from either side are kept, and
  GLACIER-only candidates are added.
- Queries without GLACIER output keep their candidates.
- `candidate_source` records where each candidate came from: `existing`,
  `glacier` or `both`.
- `GLACIER_Candidate_Count` is filled for every candidate of a query GLACIER
  processed. The other GLACIER columns stay NaN for candidates GLACIER did not
  score.

## Outputs

| File | Content |
| --- | --- |
| `glacier_features.csv` | Features (above). This is the file to use for training. |
| `glacier_similarity_raw.csv` | One row per (query, predicted spectrum): energy, the scores, peak counts, coverages, status. |
| `glacier_query_status.csv` | One row per input spectrum: adduct, formula, peak counts, precursor removal, candidate counts, status and message. |
| `glacier_accuracy.csv` | Only with `--reference`. Top-1/5/10 per similarity and adduct, with two denominators: all queries, and queries with the answer among the candidates. |
| `glacier_spectra_count_check.csv` | Mean Max by number of predicted spectra per candidate. |
| `glacier_summary.json` | Counts, library checks, precursor removal, timings, settings, package versions, the command line. |
| `glacier.log` | The run log. |

CSV files are written as UTF-8 with BOM, so Excel opens them correctly.

### Query status

| Status | Meaning |
| --- | --- |
| `ok` | Scored. |
| `no_candidate` | The library has no compound with this formula. |
| `unsupported_adduct` | The adduct has no entry in `libraries` (for example `[M+Cl]-`). |
| `library_not_available` | The adduct's library is missing or unusable; `message` says why. |
| `missing_formula`, `invalid_formula` | No formula, or one that cannot be read. |
| `no_valid_peaks` | No peak left (for example, only the precursor peak). |
| `similarity_failed` | The calculation raised an error; scores are NaN. |
| `not_selected` | Left out by `--adducts` or `--limit`. |

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `ModuleNotFoundError: msentity` (or `msentity_similarity`) | Start MS-Emblator with `msemblator.cmd` / `msemblator_gui.cmd` (they update the environment), or install `envs/glacier/requirements-glacier.txt` into it. |
| `Output files already exist ... Use --overwrite` | Add `--overwrite`, or choose another `--output`. |
| All queries of an adduct are `library_not_available` with `file_missing` | The MSDS is not in `library_dir` under the configured name. |
| `... no usable spectrum for [M+X]+ ...; adduct values in the file: [...]` | The library writes the adduct in another spelling. Add it to `adduct_aliases`. |
| `... cannot tell how FORMULA is defined ...` | The formula basis check failed. Set `formula_basis` for that adduct. |
| Many `unsupported_adduct` | Expected for adducts without a GLACIER library (`[M+Cl]-`, `[M+CHO2]-` in NIST26). |
| Many `no_candidate` | The query formulas are not in the library (the library is built from the MS-FINDER structure DB). |

Do not call `run_glacier` from several Python threads at once. msentity
datasets are not thread-safe, and parallel use crashed the process.

## NIST26 [M-H]- results (correct-formula condition)

This run compared 4,417 [M-H]- spectra from `NIST26_id_ML.msp` with
`M_minus_H_predictions.msds` (527,288 compounds at 10 and 40 eV), with the
default settings (precursor peak removed from the measured spectra).

- 4,383 queries had candidates (median 9, maximum 1,761 structures).
- 33 queries had no candidate, and 1 query had no peak left after precursor
  peak removal (`no_valid_peaks`).
- For 4,333 queries, the answer was among the candidates.
- 290,380 query × predicted-spectrum pairs were scored.

| Similarity | Top-1 | Top-5 | Top-10 | Top-1 (answer among candidates) |
| --- | --- | --- | --- | --- |
| cosine | 47.3% | 72.4% | 80.7% | 48.2% |
| reverse cosine | 44.6% | 70.5% | 79.2% | 45.5% |
| entropy | 50.6% | 75.5% | 83.0% | 51.6% |
| unweighted entropy (not a default) | 49.8% | 74.8% | 82.8% | 50.8% |

The first three columns use all 4,417 queries as the denominator. The entropy
rows use msentity-similarity 2.1.0 (with MSEntropy, before 2026-11-27, entropy
reached 50.2%, 75.8% and 82.5%).

### Run time

Run times are in seconds, on a 20-thread Windows machine. The default column is
the run above (msentity-similarity 2.1.0, 2026-11-27); the other columns change
one setting and were measured with the MSEntropy-based entropy.

| Step | Default (measured removal, 3 similarities) | No removal | No removal, cosine and reverse only | Removal on both sides |
| --- | --- | --- | --- | --- |
| Read the query MSP (17,401 spectra) | 0.8 | 0.8 | 0.7 | 0.9 |
| Load the library and build the index | 10.0 | 9.5 | 9.9 | 10.9 |
| Score the pairs (about 290,000) | 10.4 | 15.3 | 11.0 | 18.6 |
| Build the features | 1.4 | 1.4 | 1.4 | 1.4 |
| Total, including writing the CSVs | 27.5 | 31.7 | 26.9 | 35.8 |

- Calculated in msentity-similarity, entropy costs almost nothing extra; with
  MSEntropy it added about 4 s.
- The library is loaded once per adduct.
- Scoring time grows with the number of pairs: the sum, over queries, of the
  candidate spectra per query. `[M+H]+` has about twice as many NIST26 queries
  as `[M-H]-`.

### Precursor peak removal comparison

In 92.5% of the measured [M-H]- spectra, the base peak is the precursor peak.
That is true for only 27% of the predicted spectra.

4,328 of the 4,417 measured spectra had exactly one peak within the window, and
89 had none. Top-1 (all queries; entropy with MSEntropy, as measured then):

| Similarity | Off | Measured, 20 ppm (default) | Measured, 0.01 Da | Both, 20 ppm |
| --- | --- | --- | --- | --- |
| cosine | 31.4% | 47.3% | 47.3% | 46.9% |
| reverse cosine | 30.0% | 44.6% | 44.6% | 44.3% |
| entropy | 40.0% | 50.2% | 50.2% | 50.5% |

- With "Both, 20 ppm", the peak was also removed from 117,480 of the
  1,054,576 predicted spectra.
- The 20 ppm and 0.01 Da windows differed in only 4 spectra.
- "Measured, 20 ppm" is the default. It is about as accurate as "Both", faster,
  and it leaves the predicted spectra as GLACIER wrote them.

### Other adducts

The other five libraries have not been generated yet. The loading, formula
basis detection and adduct handling were checked with libraries derived from
the `[M-H]-` file (same columns, with `ION`, `FORMULA` and `PrecursorMZ`
rewritten for each adduct, including the `[M+H-H2O]+` spelling and a
dehydrated `FORMULA`). All five loaded, the formula basis was detected
correctly, and no rows were compared across adducts. Accuracy for these
adducts needs the real libraries.

## Package layout

| File | Role |
| --- | --- |
| `config.py` | Settings (`config/glacier.yaml`) and their checks. |
| `formula.py` | Formula parsing, Hill-order keys, masses. |
| `adducts.py` | Adduct spellings, parsing, ion m/z, the neutral part of an adduct. |
| `queries.py` | Measured spectra from the MSP (no answer fields). |
| `preprocessing.py` | Precursor peak removal. |
| `library.py` | Predicted libraries: file lookup, loading, checks, formula index. |
| `similarity.py` | Cosine, reverse cosine and spectral entropy (msentity-similarity). |
| `features.py` | Energy and Short InChIKey aggregation; Max, Rank, ScoreDiff, candidate count. |
| `pipeline.py` | `run_glacier()`: the whole flow, shared by training and inference. |
| `labels.py` | Answers and the `TF` label (training only). |
| `evaluation.py` | Run summary and top-k accuracy. |
| `integration.py` | Join with MetFrag / MS-FINDER candidates. |

The command-line script is `scripts/glacier/run_glacier_features.py`, and the
tests are in `tests/glacier/`.

## Not implemented yet

- A matched peak count; msentity-similarity does not report one.
- A cache of the formula index. Loading the library and building the index takes
  about 10 s per adduct, so a cache was not needed.
- Scoring several formula groups in parallel (msentity is not thread-safe).
  msentity-similarity still uses its own threads inside one call.
- Ranking models for the GLACIER tool combinations.

## GLACIER in structure elucidation

`--structure_tools glacier` (or `all`) runs GLACIER in
`workflows/struc_main.py` on the same formula-fixed MSP as the other tools.

- `summaries/glacier_struc_summary.py` runs `run_glacier` and keeps
  `glacier_features.csv` and `glacier_query_status.csv` in
  `work/structure/glacier_output/`.
- The GLACIER features are joined to the MetFrag / MS-FINDER (/ SIRIUS)
  candidates on (`filename`, `Short_InChIKey`). The join is an outer join, so
  GLACIER-only candidates are added. GLACIER columns of candidates GLACIER did
  not score are 0 for the ranker, except `GLACIER_Candidate_Count`, which is
  set for every candidate of the query.
- `structure_summary.csv` gets `glacier_structure_1..5`, ordered by the entropy
  rank (the first similarity if entropy is not computed).
- The ranker reads the features named in the model. The 4 GLACIER ranker
  features are scaled with `models/structure/pipeline_glacier_features.pkl`
  (in the combination's model folder, or `models/structure`); `Used_tools` and
  the summary columns keep the raw ranks. See "Ranker preprocessing" below.

### Ranker preprocessing (`pipeline_glacier_features.pkl`)

A dict {feature: sklearn Pipeline}, fitted on the NIST26 train split
(own-library runs only) by `scripts/glacier/fit_glacier_preprocessing.py`.
Only the entropy similarity is a ranker feature: cosine and reverse cosine rank
the candidates like entropy (Spearman 0.92-0.96) and did not change the NIST26
test Top-1 (0.671 with 4 GLACIER features, 0.670 with 10). They are still
computed for the mirror plots.

| Feature | Transform |
|---|---|
| `GLACIER_Entropy_Max` | clip to [0, 1] -> z-score (as the other tools' scores) |
| `GLACIER_Entropy_ScoreDiff` | clip to [0, 1] -> sqrt (0 stays 0) |
| `GLACIER_Entropy_Rank` | 1 - log(rank) / log(R + 1), R = 99.5 % quantile of train ranks |
| `GLACIER_Candidate_Count` | clip to [1, C] -> log1p -> / log1p(C), C = 99.5 % quantile per query |

Only scored values are transformed; missing values are filled with 0 afterwards,
which for rank means below the worst rank. Adducts without a GLACIER library
(`[M+Cl]-`, `[M+FA-H]-`) get no GLACIER features: searching them against the
`[M-H]-` library did not improve the NIST26 test Top-1 of a ranker.

Training tables built the same way as at run time:

```powershell
python scripts/glacier/build_structure_training_csv.py `
  --structure-table outputs/nist26_structure_20ppm/structure_ml_input_train.csv `
  --glacier-runs <run>/M_minus_H <run>/M_plus_H <run>/M_plus_NH4 <run>/M_plus_Na `
  --pipelines models/structure/pipeline_glacier_features.pkl `
  --output structure_train_msfinder_sirius_metfrag_glacier.csv   # add --without-sirius for 3 tools
```

Still to do for a GLACIER ranker:

- Train the models for `models/structure/msfinder_glacier_metfrag/` and
  `models/structure/msfinder_sirius_metfrag_glacier/` from the tables of
  `build_structure_training_csv.py`.
- `analysis/make_training_data.py` (local): add GLACIER to `STRUCTURE_FEATURES`
  and the readers.
- GLACIER libraries for `[M+Cl]-` and `[M+FA-H]-` (MS-Emblator adducts that
  GLACIER does not cover yet), and one-hot columns for the dehydrated adducts.

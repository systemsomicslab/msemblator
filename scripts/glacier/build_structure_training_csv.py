#!/usr/bin/env python3
"""Structure ranker training table with the GLACIER features (labeled NIST runs).

    python scripts/glacier/build_structure_training_csv.py --structure-table <wide csv> \
        --glacier-runs <run folders> --pipelines models/structure/pipeline_glacier_features.pkl \
        --output <csv> [--without-sirius]

<wide csv> is the normalized MetFrag / MS-FINDER (/ SIRIUS) table, one row per
(filename, Short_InChIKey), e.g. structure_score_train_df.csv. Each run folder holds
glacier_features.csv and glacier_query_status.csv (run with --reference). The
GLACIER features are joined and scaled as at run time (add_glacier_features), and
missing features are filled with 0 as the ranker does. TF is recomputed from the
answers in glacier_query_status.csv (reference_Short_InChIKey), for every query.

--without-sirius drops the SIRIUS columns, the SIRIUS entries of Used_tools and the
candidates that only SIRIUS proposed (they do not exist when SIRIUS is not run).
Runs searched against another adduct's library are skipped: adducts without a
GLACIER library get no GLACIER features.
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from msemblator.summaries.glacier_struc_summary import add_glacier_features
from msemblator.toolsets import GLACIER_RANKING_FEATURES

RANK_COLUMN = "GLACIER_Entropy_Rank"   # as glacier_rank_column() with entropy configured


def read_runs(folders):
    features, status = [], []
    for folder in folders:
        f = pd.read_csv(folder / "glacier_features.csv", dtype={"filename": str})
        if "library_adduct" in f and f["library_adduct"].ne(f["adduct"]).any():
            print(f"skipped (substitute library): {folder}")
            continue
        features.append(f)
        status.append(pd.read_csv(folder / "glacier_query_status.csv", dtype={"filename": str},
                                  usecols=["filename", "reference_Short_InChIKey", "split"]))
    status = pd.concat(status).dropna(subset=["reference_Short_InChIKey"])
    if status.groupby("filename")["reference_Short_InChIKey"].nunique().gt(1).any():
        raise SystemExit("Conflicting answers for one filename in glacier_query_status.csv")
    return pd.concat(features, ignore_index=True), status.drop_duplicates("filename").set_index("filename")


def without_sirius(df):
    tokens = df["Used_tools"].fillna("").str.split(",")
    df["Used_tools"] = [",".join(t.strip() for t in ts if t.strip() and not t.strip().startswith("SIRIUS"))
                        for ts in tokens]
    df = df[df["Used_tools"].ne("")]
    return df.drop(columns=[c for c in df if c.endswith("_sirius")])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--structure-table", required=True, type=Path)
    parser.add_argument("--glacier-runs", required=True, type=Path, nargs="+")
    parser.add_argument("--pipelines", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--without-sirius", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; remove it first")

    base = pd.read_csv(args.structure_table, dtype={"filename": str}, low_memory=False)
    # The answer columns of the wide table are incomplete; TF is recomputed below.
    base = base.drop(columns=[c for c in ("reference_name", "reference_matched", "reference_Short_InChIKey", "TF")
                              if c in base])
    n_rows = len(base)
    if args.without_sirius:
        base = without_sirius(base)
    features, answers = read_runs(args.glacier_runs)
    features = features[features["filename"].isin(base["filename"])]
    name_adduct = base[["filename", "adduct"]].drop_duplicates("filename")
    pipelines = joblib.load(args.pipelines)   # local file written by fit_glacier_preprocessing.py

    df = add_glacier_features(base, features, RANK_COLUMN, name_adduct, pipelines)
    tool_columns = [c for c in base if c.startswith(("normalization_", "normalized_rank_"))]
    adduct_columns = [c for c in df if c.startswith("adduct_M")]
    feature_columns = tool_columns + GLACIER_RANKING_FEATURES + adduct_columns
    df[feature_columns] = df[feature_columns].fillna(0)

    missing = sorted(set(df["filename"]) - set(answers.index))
    if missing:
        raise SystemExit(f"No answer for {len(missing)} queries, e.g. {missing[:5]}")
    df = df.join(answers, on="filename")
    df["TF"] = df["Short_InChIKey"].eq(df["reference_Short_InChIKey"]).astype(int)
    df = df[["filename", "adduct", "Short_InChIKey", "SMILES", "Used_tools"] + feature_columns
            + ["reference_Short_InChIKey", "split", "TF"]]
    df = df.sort_values(["filename", "Short_InChIKey"], kind="mergesort").reset_index(drop=True)

    assert not df.duplicated(["filename", "Short_InChIKey"]).any()
    assert df.groupby("filename")["TF"].sum().le(1).all()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    queries = df.groupby("filename")["TF"].max()
    glacier_rows = df[RANK_COLUMN].gt(0)
    print(f"{args.output.name}: {len(df)} rows (input {n_rows}), {len(queries)} queries, "
          f"answer in candidates {queries.mean():.3f}, rows with GLACIER {glacier_rows.mean():.3f}, "
          f"features {len(feature_columns)}")


if __name__ == "__main__":
    main()

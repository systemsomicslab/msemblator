#!/usr/bin/env python3
"""Fit the preprocessing of the 4 GLACIER ranker features on the train split.

    python scripts/glacier/fit_glacier_preprocessing.py --input <glacier runs> --output <folder>

<glacier runs> holds one folder per run with glacier_features.csv (with a split
column), e.g. E:/MS-Emblator/data/nist26/tools_result/structure/glacier. Runs
searched against another adduct's library (library_adduct differs from adduct) are
skipped: adducts without a library get no GLACIER features at run time.
Writes <folder>/pipeline_glacier_features.pkl, a dict {column: sklearn Pipeline}:

    GLACIER_Entropy_Max                      clip to [0, 1] -> z-score       (as the other tools' scores)
    GLACIER_Entropy_ScoreDiff                clip to [0, 1] -> sqrt          (0 stays 0)
    GLACIER_Entropy_Rank                         1 - log(rank) / log(R + 1)      (rank 1 -> 1, R -> ~0)
    GLACIER_Candidate_Count                  clip to [1, C] -> log1p -> / log1p(C)

R = 99.5 % quantile of the train ranks (candidate rows), C = 99.5 % quantile of the
train candidate counts (one value per query). Larger is better for score/diff/rank.
Diff, rank and count are in [0, 1] and a missing value filled with 0 after the
transform means "no GLACIER evidence" (rank: below the worst rank); a missing Max
filled with 0 is the train mean, as for the other tools.

Apply to scored GLACIER rows before the missing tool scores are filled with 0:
    pipes = joblib.load(".../pipeline_glacier_features.pkl")
    for column, pipe in pipes.items():
        df.loc[df[column].notna(), column] = pipe.transform(df.loc[df[column].notna(), [column]]).ravel()
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler, StandardScaler

from msemblator.scoring.struc_score_normalization import ClippingTransformer, rank_to_unit, safe_sqrt

# Cosine / Reverse rank like Entropy (Spearman 0.92-0.96) and added no Top-1 in NIST26.
LABELS = ("Entropy",)
COUNT = "GLACIER_Candidate_Count"
QUANTILE = 0.995


def read_train(root: Path) -> pd.DataFrame:
    columns = [f"GLACIER_{m}_{s}" for m in LABELS for s in ("Max", "Rank", "ScoreDiff")] + [COUNT]
    frames = []
    for path in sorted(root.glob("*/glacier_features.csv")):
        df = pd.read_csv(path, usecols=lambda c: c in ["query_index", "split", "adduct", "library_adduct"] + columns)
        if "library_adduct" in df and df["library_adduct"].ne(df["adduct"]).any():
            print(f"skipped (substitute library): {path.parent.name}")
            continue
        frames.append(df[df["split"] == "train"].assign(run=path.parent.name))
    if not frames:
        raise SystemExit(f"No */glacier_features.csv in {root}")
    return pd.concat(frames, ignore_index=True)


def fit(train: pd.DataFrame) -> tuple[dict, dict]:
    pipes, params = {}, {}
    for label in LABELS:
        pipes[f"GLACIER_{label}_Max"] = Pipeline([
            ("clip", ClippingTransformer(q_low=0.0, q_high=1.0)),
            ("z_score", StandardScaler()),
        ])
        pipes[f"GLACIER_{label}_ScoreDiff"] = Pipeline([
            ("clip", ClippingTransformer(q_low=0.0, q_high=1.0)),
            ("sqrt", FunctionTransformer(safe_sqrt, validate=True)),
        ])
    max_rank = float(np.ceil(train[f"GLACIER_{LABELS[0]}_Rank"].quantile(QUANTILE)))
    for label in LABELS:
        pipes[f"GLACIER_{label}_Rank"] = Pipeline([
            ("rank", FunctionTransformer(rank_to_unit, kw_args={"max_rank": max_rank}, validate=True)),
        ])
    counts = train.drop_duplicates(["run", "query_index"])[COUNT]
    max_count = float(np.ceil(counts.quantile(QUANTILE)))
    pipes[COUNT] = Pipeline([
        ("clip", ClippingTransformer(q_low=1.0, q_high=max_count)),
        ("log", FunctionTransformer(np.log1p, validate=True)),
        ("scale", MaxAbsScaler()),
    ])
    for column, pipe in pipes.items():
        pipe.fit(train[[column]])
    params.update(max_rank=max_rank, max_count=max_count, quantile=QUANTILE,
                  n_train_rows=len(train), n_train_queries=int(len(counts)))
    return pipes, params


def self_check(pipes: dict, train: pd.DataFrame, max_rank: float) -> None:
    for column, pipe in pipes.items():
        out = pipe.transform(train[[column]]).ravel()
        assert np.isfinite(out).all(), column
        if column.endswith("_Max"):
            assert abs(out.mean()) < 1e-9 and abs(out.std() - 1) < 1e-6, column
        else:
            assert out.min() >= 0 and out.max() <= 1 + 1e-12, column
        order = np.argsort(train[column].to_numpy(), kind="mergesort")
        step = np.diff(out[order])
        assert (step <= 1e-12).all() if column.endswith("_Rank") else (step >= -1e-12).all(), column
    diff, rank = f"GLACIER_{LABELS[0]}_ScoreDiff", f"GLACIER_{LABELS[0]}_Rank"
    assert pipes[diff].transform(pd.DataFrame({diff: [0.0]})).item() == 0
    rank = pipes[rank].transform(pd.DataFrame({rank: [1, max_rank]})).ravel()
    assert rank[0] == 1 and 0 < rank[1] < 0.01, rank
    assert pipes[COUNT].transform(pd.DataFrame({COUNT: [1]})).item() > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    train = read_train(args.input)
    pipes, params = fit(train)
    self_check(pipes, train, params["max_rank"])
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipes, args.output / "pipeline_glacier_features.pkl")
    params["runs"] = sorted(train["run"].unique())
    (args.output / "pipeline_glacier_features.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    print(json.dumps(params, indent=2))


if __name__ == "__main__":
    main()

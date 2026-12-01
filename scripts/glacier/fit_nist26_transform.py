"""Fit and compare feature transforms on labeled, per-adduct NIST26 GLACIER runs.

python scripts/glacier/fit_nist26_transform.py --input <glacier runs> --output <new folder>
The saved sklearn transformer accepts the named GLACIER columns of glacier_features.csv.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer, StandardScaler
from threadpoolctl import threadpool_limits


METHODS = {"cosine": "Cosine", "reverse_cosine": "Reverse", "entropy": "Entropy"}
KEY = ["filename", "Short_InChIKey"]
SCORES = [f"GLACIER_{m}_{s}" for m in METHODS.values()
          for s in ("CE10", "CE40", "Max", "ScoreDiff")]
ORDINAL = [f"GLACIER_{m}_Rank" for m in METHODS.values()] + ["GLACIER_Candidate_Count"]
INPUTS = SCORES + ORDINAL
TRANSFORMS = ("standard", "sqrt_log", "quantile_uniform", "quantile_normal")


def read_runs(root):
    frames, statuses = [], []
    raw_pairs = 0
    for path in sorted(root.glob("*/glacier_features.csv")):
        run = path.parent
        features = pd.read_csv(path, usecols=lambda c: c in KEY + INPUTS + [
            "adduct", "library_adduct", "split", "TF", "reference_Short_InChIKey"])
        if "library_adduct" not in features:
            features["library_adduct"] = features["adduct"]
        status = pd.read_csv(run / "glacier_query_status.csv", usecols=[
            "filename", "split", "adduct_raw", "reference_Short_InChIKey", "status"])
        status = status[status.adduct_raw.isin(features.adduct.unique())]
        statuses.append(status)

        # Reaggregate the actual pair scores, including multiple spectra per structure.
        raw = pd.concat([pd.read_csv(p, usecols=KEY + ["collision_energy", *METHODS])
                         for p in sorted(run.glob("glacier_similarity_raw*.csv"))])
        raw_pairs += len(raw)
        ce = (raw[raw.collision_energy.isin([10, 40])]
              .groupby(KEY + ["collision_energy"])[list(METHODS)].max().unstack())
        target = features.set_index(KEY)
        if not ce.index.sort_values().equals(target.index.sort_values()):
            raise ValueError(f"Raw/feature candidate mismatch in {run}")
        ce = ce.reindex(target.index)
        for method, label in METHODS.items():
            energies = ce[method].reindex(columns=[10, 40])
            expected = target[[f"GLACIER_{label}_{s}" for s in ("CE10", "CE40", "Max")]]
            actual = np.column_stack([energies, energies.max(axis=1)])
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=True)
        frames.append(features)
    data = pd.concat(frames, ignore_index=True)
    status = pd.concat(statuses, ignore_index=True)
    if data.duplicated(KEY).any() or status.filename.duplicated().any():
        raise ValueError("Overlapping runs or duplicate candidates")
    if (set(status.split) != {"train", "test"} or status.reference_Short_InChIKey.isna().any()
            or status.groupby("reference_Short_InChIKey").split.nunique().max() != 1):
        raise ValueError("Missing split/answer or reference structure shared between splits")
    lookup = status.set_index("filename").loc[data.filename]
    for col in ("split", "reference_Short_InChIKey"):
        np.testing.assert_array_equal(data[col], lookup[col])
    np.testing.assert_array_equal(data.TF, data.Short_InChIKey.eq(data.reference_Short_InChIKey))
    return data, status, raw_pairs


def make_transform(name):
    if name == "sqrt_log":
        parts = [(key, FunctionTransformer(fn, feature_names_out="one-to-one"), cols)
                 for key, fn, cols in [("scores", np.sqrt, SCORES), ("counts", np.log1p, ORDINAL)]]
    elif name.startswith("quantile_"):
        quantiles = QuantileTransformer(n_quantiles=300, output_distribution=name.split("_")[1],
                                        subsample=None, random_state=26)
        parts = [("quantiles", quantiles, INPUTS)]
    else:
        parts = [("raw", "passthrough", INPUTS)]
    select = ColumnTransformer(parts, verbose_feature_names_out=False)
    return make_pipeline(select, SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler()).set_output(transform="pandas")


def fit_method(train, name):
    transformer = make_transform(name)
    x = transformer.fit_transform(train[INPUTS])
    # Give each query unit total weight, divided equally between its observed classes.
    counts = train.groupby(["filename", "TF"]).TF.transform("size")
    classes = train.groupby("filename").TF.transform("nunique")
    weights = 1.0 / (counts * classes)
    scorer = LogisticRegression(C=1.0, max_iter=400)
    scorer.fit(x, train.TF, sample_weight=weights)
    return transformer, scorer


def answer_ranks(data, scores):
    rows = data[KEY + ["TF"]].assign(score=np.asarray(scores))
    rows = rows.sort_values(["filename", "score", "Short_InChIKey"], ascending=[True, False, True])
    rows["rank"] = rows.groupby("filename").cumcount() + 1
    return rows.loc[rows.TF.eq(1) & rows.score.notna()].set_index("filename")["rank"]


def metrics(stage, method, status, ranks, adduct="all"):
    if adduct != "all":
        status = status[status.adduct_raw.eq(adduct)]
    ranks = ranks.reindex(status.filename)
    result = dict(stage=stage, method=method, adduct=adduct, queries=len(status))
    for k in (1, 5, 10):
        result[f"hits{k}"] = int(ranks.le(k).sum())
        result[f"top{k}"] = result[f"hits{k}"] / len(status)
    result["mrr"] = ranks.rdiv(1).fillna(0).mean()
    return result


def run(root, output):
    data, status, raw_pairs = read_runs(root)
    train = data[data.split.eq("train")]
    train_status = status[status.split.eq("train")]
    cv = GroupKFold(5, shuffle=True, random_state=26)
    folds = list(cv.split(train_status, groups=train_status.reference_Short_InChIKey))
    results = []
    for name in TRANSFORMS:
        ranks = []
        for _, valid_idx in folds:
            held = train.filename.isin(train_status.iloc[valid_idx].filename)
            mapper, scorer = fit_method(train[~held], name)
            valid = train[held]
            scores = scorer.decision_function(mapper.transform(valid[INPUTS]))
            ranks.append(answer_ranks(valid, scores))
        row = metrics("train_oof", name, train_status, pd.concat(ranks))
        results.append(row)
        print(f"{name}: OOF Top-1 {row['top1']:.4%}", flush=True)
    winner = max(results, key=lambda r: (r["hits1"], r["mrr"]))["method"]
    mapper, scorer = fit_method(train, winner)

    test = data[data.split.eq("test")]
    test_status = status[status.split.eq("test")]
    combined = scorer.decision_function(mapper.transform(test[INPUTS]))
    scores = {method: test[f"GLACIER_{label}_Max"] for method, label in METHODS.items()}
    for name, values in {**scores, winner: combined}.items():
        ranks = answer_ranks(test, values)
        for adduct in ["all", *sorted(test_status.adduct_raw.unique())]:
            results.append(metrics("test", name, test_status, ranks, adduct))

    output.mkdir(parents=True, exist_ok=True)
    # Standard pickle works with both pickle.load and the project's joblib.load.
    model_path = output / "glacier_feature_transform.pkl"
    with model_path.open("wb") as f:
        pickle.dump(mapper, f, protocol=5)
    with model_path.open("rb") as f:
        restored = pickle.load(f)
    transformed = restored.transform(data[INPUTS])
    np.testing.assert_array_equal(scorer.decision_function(transformed.loc[test.index]), combined)
    if not np.isfinite(transformed.to_numpy()).all():
        raise ValueError("Non-finite transformed features")
    with (output / "glacier_candidate_scorer.pkl").open("wb") as f:
        pickle.dump(Pipeline([("features", restored), ("score", scorer)]), f, protocol=5)
    metadata = data[KEY + ["adduct", "library_adduct", "split", "reference_Short_InChIKey", "TF"] +
                    [f"GLACIER_{label}_Max" for label in METHODS.values()]]
    table = pd.concat([metadata, transformed.add_prefix("transformed_")], axis=1)
    table.to_pickle(output / "nist26_glacier_features.pkl", protocol=5)
    pd.DataFrame(results).to_csv(output / "evaluation.csv", index=False)
    print(f"{winner}: {raw_pairs:,} pairs, {len(table):,} candidates, {len(status):,} queries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.input, args.output)

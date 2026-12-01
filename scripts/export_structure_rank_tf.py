"""Write filename,tool_name,rank,TF for each structure tool and for MS-Emblator.

Input is the output of analysis/make_training_data.py (<data-dir>/<split>/structure_score_long.csv
and structure_ml_input.csv for each split).

Example:
    python scripts/export_structure_rank_tf.py ^
        --data-dir E:/MS-Emblator/model/msemblator_3tools_structure/result ^
        --model E:/MS-Emblator/model/msemblator_3tools_structure/model_rank/catboostranker_final_all.pkl

Outputs (in --data-dir unless --out-dir is given):
    structure_rank_tf_all_tools.csv   filename,tool_name,rank,TF,split  (tools + msemblator)
    structure_rank_tf_msemblator.csv  filename,tool_name,rank,TF,softmax_score,split
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from msemblator.chemistry.convert_struc_data_type import convert_to_shortinchikey
from msemblator.scoring.calculating_score import model_feature_names
from msemblator.scoring.struc_score_calc import aggregate_probability_with_rank

KEYS = ["filename", "adduct", "Short_InChIKey"]


def tool_ranking(long, wide):
    """TF of every tool candidate: its Short InChIKey equals the spectrum's reference."""
    smiles = long[["SMILES"]].drop_duplicates()
    convert_to_shortinchikey(smiles, "SMILES")
    long = long.merge(smiles, on="SMILES", how="left")
    answers = wide.drop_duplicates("filename").set_index("filename")["reference_Short_InChIKey"]
    long["TF"] = (long["Short_InChIKey"].notna()
                  & long["Short_InChIKey"].eq(long["filename"].map(answers))).astype(int)
    long["rank"] = long["rank"].astype("Int64")
    return long[["filename", "tool_name", "rank", "TF"]]


def msemblator_ranking(wide, model):
    """Score each candidate with the ranker and rank it within filename/adduct."""
    features = model_feature_names(model, [])
    missing = [c for c in features if c not in wide.columns]
    if missing:
        raise KeyError(f"Model features missing from the score table: {missing}")
    wide = wide.assign(rank_score=model.predict(wide[features].fillna(0)))
    # Same ranking/softmax (top 10) as the MS-Emblator structure summary, but every rank is kept.
    ranked = aggregate_probability_with_rank(wide, top_n=len(wide), smiles_col="Short_InChIKey")
    ranked = ranked.merge(wide[KEYS + ["TF", "SMILES"]], on=KEYS, how="left", validate="one_to_one")
    ranked["tool_name"] = "msemblator"
    return ranked[["filename", "tool_name", "rank", "TF", "softmax_score", "SMILES"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True, help="output_dir of make_training_data.py")
    parser.add_argument("--model", type=Path, required=True, help="ranker .pkl")
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    out_dir = args.out_dir or args.data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    # Local model file trained for MS-Emblator; do not load pickles from other sources.
    model = joblib.load(args.model)

    tools, ems = [], []
    for split in args.splits:
        split_dir = args.data_dir / split
        long = pd.read_csv(split_dir / "structure_score_long.csv", encoding="utf-8-sig", dtype={"filename": str})
        wide = pd.read_csv(split_dir / "structure_ml_input.csv", encoding="utf-8-sig", dtype={"filename": str})
        tools.append(tool_ranking(long, wide).assign(split=split))
        ems.append(msemblator_ranking(wide, model).assign(split=split))
    tools, ems = pd.concat(tools, ignore_index=True), pd.concat(ems, ignore_index=True)
    assert ems.groupby("filename")["TF"].sum().le(1).all(), "more than one correct candidate per spectrum"

    ems.to_csv(out_dir / "structure_rank_tf_msemblator.csv", index=False)
    all_tools = pd.concat([tools, ems.drop(columns="softmax_score")], ignore_index=True)
    all_tools.to_csv(out_dir / "structure_rank_tf_all_tools.csv", index=False)

    top1 = all_tools[all_tools["rank"] == 1].drop_duplicates(["split", "tool_name", "filename"])
    print("Top-1 (spectra with output, correct, rate):")
    print(top1.groupby(["split", "tool_name"])["TF"].agg(["count", "sum", "mean"]))


if __name__ == "__main__":
    main()

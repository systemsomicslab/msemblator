import numpy as np
import os
import joblib
import pandas as pd
from msemblator.paths import find_ranker_model
from msemblator.scoring.struc_score_normalization import ClippingTransformer
from msemblator import toolsets


def model_feature_names(model, default):
    """Feature names stored in the model (XGBoost, LightGBM or CatBoost), else default."""
    for attr in ("feature_names_in_", "feature_names_", "feature_name_"):
        names = getattr(model, attr, None)
        if isinstance(names, (list, tuple, np.ndarray)) and len(names):
            return [str(n) for n in names]
    get_booster = getattr(model, "get_booster", None)
    if callable(get_booster):
        try:
            names = get_booster().feature_names
        except Exception:
            names = None
        if isinstance(names, (list, tuple)) and names:
            return [str(n) for n in names]
    return list(default)


def predict_with_ranker(df, machine_dir, selection, label):
    """Add rank_score from the ranking model in machine_dir.

    The feature list comes from the model itself, so a model trained for another
    tool combination is refused instead of being given zero-filled columns.
    Features of a tool without output are 0, as before.
    """
    model_path = find_ranker_model(machine_dir, selection.ranker)
    print(f"{label} ranking model: {model_path}")
    # The models are local files installed with MS-Emblator (models/, see
    # config/toolsets.yaml); pickles from other sources must not be put there.
    model = joblib.load(model_path)
    feature_columns = model_feature_names(model, toolsets.ranking_features(selection))
    toolsets.check_model_features(feature_columns, selection, model_path.name)

    df_original = df.copy()
    X = df.reindex(columns=feature_columns, fill_value=0).fillna(0)
    df_original["rank_score"] = model.predict(X)
    return df_original


def predict_and_append(df, machine_dir, selection=None):
    selection = selection or toolsets.resolve_selection(toolsets.FORMULA)
    return predict_with_ranker(df, machine_dir, selection, "Formula")

def _tool_support(used_tool, preferred_tool=None):
    """Return (number of tools, best tool rank, preferred tool rank) from a "TOOL_Rank:n,..." string."""
    tools = set()
    best_rank = float("inf")
    preferred_rank = float("inf")
    for token in str(used_tool).split(","):
        name, separator, rank = token.strip().rpartition("_Rank:")
        if not separator:
            continue
        tools.add(name)
        try:
            rank = float(rank)
        except ValueError:
            continue
        best_rank = min(best_rank, rank)
        if name == preferred_tool:
            preferred_rank = min(preferred_rank, rank)
    return len(tools), best_rank, preferred_rank


def sort_by_score_and_tool_support(grouped, group_cols, preferred_tool=None):
    """Sort candidates by rank_score; break ties by tool agreement, then best tool rank,
    then the rank given by preferred_tool (e.g. "MS-FINDER").

    Without a tie-breaker, equal scores (e.g. a constant model output) keep the
    alphabetical order left by groupby, which puts "B..." formulas first.
    """
    sort_cols = group_cols + ["rank_score"]
    ascending = [True] * len(group_cols) + [False]
    if "Used_Tool" in grouped.columns:
        support = grouped["Used_Tool"].apply(_tool_support, preferred_tool=preferred_tool)
        grouped = grouped.assign(
            _n_tools=support.str[0],
            _best_tool_rank=support.str[1],
            _preferred_tool_rank=support.str[2],
        )
        sort_cols += ["_n_tools", "_best_tool_rank", "_preferred_tool_rank"]
        ascending += [False, True, True]
    return (
        grouped.sort_values(sort_cols, ascending=ascending, kind="stable")
        .drop(columns=["_n_tools", "_best_tool_rank", "_preferred_tool_rank"], errors="ignore")
        .reset_index(drop=True)
    )


def aggregate_probability_with_rank(
    df: pd.DataFrame,
    top_n: int = 3,
    softmax_top_k: int = 10,
    group_col: str = "filename",
    subgroup_col: str = "adduct",
    smiles_col: str = "formula",
    score_col: str = "rank_score",
) -> pd.DataFrame:

    required_cols = [group_col, smiles_col, score_col]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}. Existing columns: {df.columns.tolist()}")

    group_cols = [group_col]
    if subgroup_col in df.columns:
        group_cols.append(subgroup_col)

    agg_kwargs = {"rank_score": (score_col, "sum")}
    if "Used_tools" in df.columns:
        agg_kwargs["Used_Tool"] = (
            "Used_tools",
            lambda values: ",".join(
                sorted(
                    {
                        token.strip()
                        for value in values.dropna().astype(str)
                        for token in value.split(",")
                        if token.strip()
                    }
                )
            ),
        )

    grouped = (
        df.groupby(group_cols + [smiles_col], as_index=False, dropna=False)
          .agg(**agg_kwargs)
    )

    # MS-FINDER is the most accurate single tool for formula prediction.
    grouped = sort_by_score_and_tool_support(grouped, group_cols, preferred_tool="MS-FINDER")

    grouped["rank"] = grouped.groupby(group_cols, dropna=False).cumcount() + 1

    def softmax_topk(s: pd.Series) -> pd.Series:
        scores = s.to_numpy(dtype=float)
        out = np.zeros_like(scores, dtype=float)

        k = min(softmax_top_k, len(scores))
        if k > 0:
            top_scores = scores[:k]
            shifted = top_scores - np.max(top_scores)
            exp_s = np.exp(shifted)
            out[:k] = exp_s / (exp_s.sum() + 1e-12)

        return pd.Series(out, index=s.index)

    grouped["softmax_score"] = (
        grouped.groupby(group_cols, dropna=False)["rank_score"]
               .transform(softmax_topk)
    )

    grouped["next_rank_score"] = (
        grouped.groupby(group_cols, dropna=False)["rank_score"]
               .shift(-1)
    )

    grouped["margin_score"] = grouped["rank_score"] - grouped["next_rank_score"]
    grouped = grouped.drop(columns=["next_rank_score"])

    return (
        grouped[grouped["rank"] <= top_n]
        .sort_values(group_cols + ["rank"])
        .reset_index(drop=True)
    )

ADDUCT_FEATURE_LIST = ['[M+H]+', '[M+Na]+', '[M+NH4]+', '[M-H]-', '[M+Cl]-', '[M+FA-H]-']
# Spellings of the formate adduct (as in sirius_free.msp_io; [M+CO2]- is a different ion).
FORMATE_SPELLINGS = ("[M+CHO2]-", "[M+HCOO]-", "[M+HCO2]-")


def add_adduct_features(wide_df):
    """One-hot adduct columns (adduct_MplusHplus, ...).

    Formate spectra written [M+CHO2]- (as in NIST) count as [M+FA-H]-. Only the
    one-hot columns use this; the adduct column keeps the MSP spelling, so the
    results still join with the per-tool summaries on (filename, adduct).
    """
    normalized = (wide_df['adduct'].fillna("").astype(str).str.replace(" ", "", regex=False)
                  .replace({spelling: "[M+FA-H]-" for spelling in FORMATE_SPELLINGS}))
    for ad in ADDUCT_FEATURE_LIST:
        ad_norm = ad.replace("+", "plus").replace("-", "minus").replace("[", "").replace("]", "")
        wide_df[f"adduct_{ad_norm}"] = (normalized == ad).astype(int)
    return wide_df


def formula_machine_input(df):
    df = df.copy()

    df["adduct"] = df["adduct"].fillna("").astype(str)

    base_columns = ['filename', 'adduct', 'formula']
    score_cols = ["Score_NZ", "Score_NZ_diff", "normalized_rank"]

    long_df = df[
        base_columns + ['tool_name'] + score_cols
    ].copy()

    wide_df = long_df.pivot_table(
        index=base_columns,
        columns='tool_name',
        values=score_cols,
        aggfunc='max'
    )

    # カラム名の対応
    score_name_map = {
        "Score_NZ": "normalization_score",
        "Score_NZ_diff": "normalization_score_diff",
        "normalized_rank": "normalization_rank",
    }

    # flatten MultiIndex columns
    wide_df.columns = [
        f'{score_name_map[score]}_{tool}'
        for score, tool in wide_df.columns
    ]

    wide_df = wide_df.reset_index()
    wide_df = wide_df.fillna(0)

    used_tools_df = (
        df.groupby(base_columns)['Used_tools']
        .apply(lambda x: ','.join(sorted(', '.join(x).split(','))))
        .reset_index()
    )

    wide_df = wide_df.merge(
        used_tools_df,
        on=base_columns,
        how='left'
    )

    return add_adduct_features(wide_df)

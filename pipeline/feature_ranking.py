import os, sys, pathlib
sys.path.insert(0, os.path.dirname(pathlib.Path(__file__).parent.absolute()))

import pandas as pd

def build_consensus_feature_ranking(
    imp_lr_norm: pd.DataFrame,
    imp_rf_norm: pd.DataFrame,
    imp_xgb_norm: pd.DataFrame,
    feature_col: str = "feature",
    importance_col: str = "normalized_importance",
    rank_method: str = "average",          # how to rank within each model when ties exist
    consensus: str = "median",             # "median" or "mean"
    fill_missing_rank: str = "max_plus_1"  # how to rank features missing from a model
) -> pd.DataFrame:
    """
    Build a consensus feature ranking from three per-model normalized importance tables.

    Expected input format for each DataFrame:
        columns: [feature_col, importance_col]
        e.g., ["feature", "normalized_importance"]

    Output:
        A DataFrame with per-model importance + per-model ranks + consensus rank,
        sorted by consensus rank (best first).

    Notes:
      - If a feature is missing from one model's table (rare), we assign it the worst rank.
      - Lower rank = more important (rank 1 is top feature).
    """

    def prep(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
        if feature_col not in df.columns or importance_col not in df.columns:
            raise ValueError(
                f"{model_name} DataFrame must contain '{feature_col}' and '{importance_col}'."
            )
        out = df[[feature_col, importance_col]].copy()
        out = out.groupby(feature_col, as_index=False)[importance_col].sum()  # safety if duplicates exist
        out.rename(columns={importance_col: f"{model_name}_imp"}, inplace=True)
        # rank: 1 is highest importance
        out[f"{model_name}_rank"] = out[f"{model_name}_imp"].rank(
            ascending=False, method=rank_method
        )
        return out

    lr = prep(imp_lr_norm, "lr")
    rf = prep(imp_rf_norm, "rf")
    xgb = prep(imp_xgb_norm, "xgb")

    # Outer join so we keep every feature that appears anywhere
    merged = lr.merge(rf, on=feature_col, how="outer").merge(xgb, on=feature_col, how="outer")

    # Fill missing importances with 0 (means "not present / not important in that model table")
    for col in ["lr_imp", "rf_imp", "xgb_imp"]:
        merged[col] = merged[col].fillna(0.0)

    # Fill missing ranks with worst-rank strategy
    max_lr = merged["lr_rank"].max(skipna=True)
    max_rf = merged["rf_rank"].max(skipna=True)
    max_xgb = merged["xgb_rank"].max(skipna=True)

    if fill_missing_rank == "max_plus_1":
        merged["lr_rank"] = merged["lr_rank"].fillna(max_lr + 1)
        merged["rf_rank"] = merged["rf_rank"].fillna(max_rf + 1)
        merged["xgb_rank"] = merged["xgb_rank"].fillna(max_xgb + 1)
    elif fill_missing_rank == "max":
        merged["lr_rank"] = merged["lr_rank"].fillna(max_lr)
        merged["rf_rank"] = merged["rf_rank"].fillna(max_rf)
        merged["xgb_rank"] = merged["xgb_rank"].fillna(max_xgb)
    else:
        raise ValueError("fill_missing_rank must be 'max_plus_1' or 'max'.")

    # Consensus rank
    if consensus == "median":
        merged["consensus_rank"] = merged[["lr_rank", "rf_rank", "xgb_rank"]].median(axis=1)
    elif consensus == "mean":
        merged["consensus_rank"] = merged[["lr_rank", "rf_rank", "xgb_rank"]].mean(axis=1)
    else:
        raise ValueError("consensus must be 'median' or 'mean'.")

    # Optional: also compute average normalized importance (useful secondary signal)
    merged["avg_norm_importance"] = merged[["lr_imp", "rf_imp", "xgb_imp"]].mean(axis=1)

    # Sort by consensus rank, then by avg normalized importance (tie-breaker)
    merged = merged.sort_values(
        by=["consensus_rank", "avg_norm_importance"],
        ascending=[True, False]
    ).reset_index(drop=True)

    return merged

def get_top_features_from_consensus(consensus_csv_path, top_n=20, feature_col="feature"):
    consensus_df = pd.read_csv(consensus_csv_path)
    top_features = consensus_df[feature_col].head(top_n).tolist()
    return top_features

def filter_to_selected_features(X_train, X_test, selected_features):
    missing_train = [f for f in selected_features if f not in X_train.columns]
    missing_test  = [f for f in selected_features if f not in X_test.columns]

    if missing_train or missing_test:
        missing = sorted(set(missing_train + missing_test))
        raise ValueError(f"Selected features missing from X_train/X_test columns: {missing[:10]} ... (total {len(missing)})")

    X_train_sel = X_train[selected_features].copy()
    X_test_sel  = X_test[selected_features].copy()
    return X_train_sel, X_test_sel

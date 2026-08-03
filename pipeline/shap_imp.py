import numpy as np
import pandas as pd
import shap
import re

def shap_feature_importance(
    fitted_pipeline,
    X,
    class_index=1,
    max_samples=300,
    background_samples=200,
    random_state=42,
    merge_missing_indicators=True
):
    """
    Compute global SHAP feature importance for a fitted sklearn Pipeline that may include:
      - SimpleImputer(strategy="median", add_indicator=True)
      - StandardScaler()
      - Classifier (LogisticRegression / RandomForestClassifier / XGBClassifier)

    If merge_missing_indicators=True:
      merges missingness-indicator features back into their base feature by summing mean(|SHAP|).
      Result has one row per *original* feature (your desired output).
    """

    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)

    rng = np.random.default_rng(random_state)

    n = len(X)
    if n > max_samples:
        idx = rng.choice(n, size=max_samples, replace=False)
        X_eval = X.iloc[idx].copy()
    else:
        X_eval = X.copy()

    if not hasattr(fitted_pipeline, "named_steps"):
        raise ValueError("Expected a fitted sklearn Pipeline with named_steps.")

    clf = fitted_pipeline.steps[-1][1]

    from sklearn.pipeline import Pipeline
    preproc_steps = [(name, step) for name, step in fitted_pipeline.steps[:-1]]
    preproc = Pipeline(preproc_steps) if len(preproc_steps) > 0 else None

    if preproc is not None and len(preproc_steps) > 0:
        X_eval_t = preproc.transform(X_eval)
    else:
        X_eval_t = X_eval.values

    # Feature names after preprocessing
    if preproc is not None and hasattr(preproc, "get_feature_names_out"):
        try:
            feature_names = list(preproc.get_feature_names_out(input_features=X.columns))
        except TypeError:
            feature_names = list(preproc.get_feature_names_out())
    else:
        feature_names = list(X.columns)
        if hasattr(X_eval_t, "shape") and X_eval_t.shape[1] != len(feature_names):
            extra = X_eval_t.shape[1] - len(feature_names)
            feature_names += [f"missing_indicator_{i+1}" for i in range(extra)]

    # Dense if needed
    try:
        import scipy.sparse as sp
        if sp.issparse(X_eval_t):
            X_eval_t = X_eval_t.toarray()
    except Exception:
        pass

    m = len(X_eval_t)
    if m > background_samples:
        bidx = rng.choice(m, size=background_samples, replace=False)
        X_bg = X_eval_t[bidx]
    else:
        X_bg = X_eval_t

    model_type = clf.__class__.__name__.lower()

    if "logisticregression" in model_type:
        explainer = shap.LinearExplainer(clf, X_bg)
        shap_values = explainer.shap_values(X_eval_t)
    else:
        explainer = shap.TreeExplainer(clf, data=X_bg)
        shap_values = explainer.shap_values(X_eval_t, check_additivity=False)

    # Normalize SHAP output to sv: (n_samples, n_features)
    if isinstance(shap_values, list):
        sv = shap_values[class_index]
    else:
        sv = shap_values
        if hasattr(sv, "values"):
            sv = sv.values
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, class_index]

    mean_abs = np.mean(np.abs(sv), axis=0)  # (n_features,)
    mean_abs = np.asarray(mean_abs).ravel()

    if len(feature_names) != len(mean_abs):
        raise ValueError(f"Feature mismatch: {len(feature_names)=} vs {len(mean_abs)=}")

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs
    })

    if not merge_missing_indicators:
        return importance_df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True), explainer

    # ---- Merge missing-indicator features back into original features ----
    # We map indicator feature name -> base feature name.
    # Handle common sklearn patterns:
    #   - "missingindicator_<feature>"
    #   - "<feature>_missingindicator"
    #   - "Missing indicator for <feature>" (less common)
    #
    def indicator_to_base(name: str):
        s = str(name)

        # pattern 1: missingindicator_<base>
        m1 = re.match(r"^missingindicator_(.+)$", s)
        if m1:
            return m1.group(1)

        # pattern 2: <base>_missingindicator
        m2 = re.match(r"^(.+)_missingindicator$", s)
        if m2:
            return m2.group(1)

        # pattern 3: "Missing indicator for <base>"
        m3 = re.match(r"^Missing indicator for (.+)$", s)
        if m3:
            return m3.group(1)

        return None

    base = importance_df["feature"].apply(indicator_to_base)
    importance_df["base_feature"] = base.fillna(importance_df["feature"])

    # Sum importance of base + its indicator(s)
    merged = (
        importance_df.groupby("base_feature", as_index=False)["mean_abs_shap"]
        .sum()
        .rename(columns={"base_feature": "feature"})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    return merged, explainer


def normalize_importance(importance_df, inplace=False):
    """
    Normalize SHAP importance values so they sum to 1.

    Parameters:
    -----------
    importance_df : pd.DataFrame
        Must contain columns:
            - 'feature'
            - 'mean_abs_shap'

    inplace : bool
        If True, modifies the input DataFrame.
        If False, returns a new DataFrame.

    Returns:
    --------
    pd.DataFrame with an added column:
        - 'normalized_importance'
    """

    if not inplace:
        importance_df = importance_df.copy()

    if "mean_abs_shap" not in importance_df.columns:
        raise ValueError("DataFrame must contain 'mean_abs_shap' column.")

    total = importance_df["mean_abs_shap"].sum()

    if total == 0:
        raise ValueError("Sum of mean_abs_shap is zero. Cannot normalize.")

    importance_df["normalized_importance"] = (
        importance_df["mean_abs_shap"] / total
    )

    return importance_df
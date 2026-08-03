from __future__ import annotations
import os, sys, pathlib
sys.path.insert(0, os.path.dirname(pathlib.Path(__file__).parent.absolute()))
os.environ["KMP_WARNINGS"] = "0"

import warnings

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=".*tight_layout.*"
)

import re
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.patches as mpatches
from sklearn.pipeline import Pipeline
import matplotlib as mpl

from utils.data_utils import (
    DescriptorColumns,
    get_numeric_feature_columns,
    safe_savefig,
)

FONT = "Arial"
FONT_SIZE = 16
OFFSET = 1
DPI = 300

COLOR_PALETTE1 = ['#B45555', '#5B78B8', '#E6D3A7', '#1B9E77', "#E2A412"]
COLOR_PALETTE_SHAP = ['#B45555', '#1B9E77', '#5B78B8', '#E6D3A7', '#9A9A9A']
MPL_DEFAULT_COLORS = mpl.rcParams["axes.prop_cycle"].by_key().get("color", [])
    

def set_plot_style():
    sns.set_context("paper", font_scale=1.2)
    sns.set_style(
        "ticks",
        rc={
            "font.family": FONT,
            "axes.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        },
    )
    mpl.rcParams.update(
        {
            "font.family": FONT,
            "font.size": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

def plot_pca_projection(desc_df: pd.DataFrame, cols: DescriptorColumns, outpath: str, use_all_numeric: bool = True) -> None:
    """
    PCA projection colored by class.
    Uses numeric columns (composition + Mw + descriptors).
    Missing values are imputed with median.
    """
    label = cols.label

    # Choose features: either all numeric except label, or only composition+Mw+descriptors numeric
    if use_all_numeric:
        feat_cols = get_numeric_feature_columns(desc_df, exclude=[label])
    else:
        exclude = [label]
        feat_cols = get_numeric_feature_columns(desc_df, exclude=exclude)

    X = desc_df[feat_cols].apply(pd.to_numeric, errors="coerce")
    y = desc_df[label].copy()

    # Impute then standardize for PCA
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("pca", PCA(n_components=2, random_state=42)),
    ])
    X2 = pipe.fit_transform(X)

    plt.figure(figsize=(6.5, 5.2))
    for cls in sorted(y.unique()):
        idx = (y == cls).values
        plt.scatter(X2[idx, 0], X2[idx, 1], s=18, alpha=0.75, label=str(cls))
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA of formulation + descriptors")
    plt.legend(frameon=True)
    safe_savefig(outpath)


def plot_umap_projection(desc_df: pd.DataFrame, cols: DescriptorColumns, outpath: str) -> None:
    """
    UMAP projection colored by class.
    Requires: pip install umap-learn
    """
    try:
        import umap  # type: ignore
    except Exception as e:
        print("UMAP not available. Install with: pip install umap-learn")
        print(f"UMAP import error: {e}")
        return

    label = cols.label
    feat_cols = get_numeric_feature_columns(desc_df, exclude=[label])
    X = desc_df[feat_cols].apply(pd.to_numeric, errors="coerce")
    y = desc_df[label].copy()

    # Impute + scale then UMAP
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_imp = imputer.fit_transform(X)
    X_sc = scaler.fit_transform(X_imp)

    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
    )
    X2 = reducer.fit_transform(X_sc)

    plt.figure(figsize=(6.5, 5.2))
    for cls in sorted(y.unique()):
        idx = (y == cls).values
        plt.scatter(X2[idx, 0], X2[idx, 1], s=18, alpha=0.75, label=str(cls))
    plt.xlabel("UMAP1")
    plt.ylabel("UMAP2")
    plt.title("UMAP of formulation + descriptors")
    plt.legend(frameon=True)
    safe_savefig(outpath)

def plot_tsne_projection(desc_df: pd.DataFrame, cols: DescriptorColumns, outpath: str) -> None:
    """
    t-SNE projection colored by class.
    Uses numeric columns (composition + Mw + descriptors).
    Missing values are imputed with median and features are standardized.
    """
    from sklearn.manifold import TSNE

    label = cols.label
    feat_cols = get_numeric_feature_columns(desc_df, exclude=[label])

    X = desc_df[feat_cols].apply(pd.to_numeric, errors="coerce")
    y = desc_df[label].copy()

    # Impute + scale then t-SNE
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_imp = imputer.fit_transform(X)
    X_sc = scaler.fit_transform(X_imp)

    reducer = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        random_state=42
    )
    X2 = reducer.fit_transform(X_sc)

    plt.figure(figsize=(6.5, 5.2))
    for cls in sorted(y.unique()):
        idx = (y == cls).values
        plt.scatter(X2[idx, 0], X2[idx, 1], s=18, alpha=0.75, label=str(cls))
    plt.xlabel("t-SNE1")
    plt.ylabel("t-SNE2")
    plt.title("t-SNE of formulation + descriptors")
    plt.legend(frameon=True)
    safe_savefig(outpath)


def plot_unique_smiles_counts(uniq_df: pd.DataFrame, outpath: str, figsize=(6, 5)) -> None:
    """
    Bar plot of unique SMILES counts per class.
    Expects a DataFrame with columns: label_col, smiles_type, unique_count
    """

    uniq_df = uniq_df.loc[
            ~uniq_df["smiles_column"].astype(str).str.contains("Polymer", case=False, na=False)
        ].copy()

    def clean_label(text):
        text = text.replace(" SMILES", "")
        text = text.replace("IL", "Ionizable\nLipid")
        text = text.replace("Helper", "Helper\nLipid")
        text = text.replace("PEG", "PEGylated\nLipid")
        text = text.replace("Add", "Additional\nLipid")
        return text

    uniq_df["smiles_column"] = uniq_df["smiles_column"].apply(clean_label)

    set_plot_style()

    plt.figure(figsize=figsize)

    palette = {
        "Liver": COLOR_PALETTE1[0],  
        "Non-Liver": COLOR_PALETTE1[1],
        "ALL": COLOR_PALETTE1[2],  
    }

    ax = sns.barplot(
        data=uniq_df,
        x="smiles_column",
        y="unique_smiles",
        hue="group",
        palette=palette,
        edgecolor="black",
        linewidth=0.8,
        width=0.7
    )

    plt.ylabel("Number of Unique Structures", fontname=FONT, fontsize=FONT_SIZE, labelpad=8)
    plt.xlabel("")
    plt.xticks(rotation=0, ha='center', fontname=FONT, fontsize=FONT_SIZE)
    plt.yticks(fontname=FONT, fontsize=FONT_SIZE)

    ax.yaxis.grid(True, linestyle='-', linewidth=0.5, alpha=0.3)
    ax.set_axisbelow(True)

    handles, labels = ax.get_legend_handles_labels()
    labels = ["All" if label == "ALL" else label for label in labels]
    plt.legend(handles, labels, title="", frameon=True, prop={'family': FONT, 'size': FONT_SIZE})

    sns.despine()

    plt.tight_layout()
    plt.savefig(outpath, bbox_inches="tight", dpi=DPI)
    plt.close()


def plot_shap_beeswarm(
    fitted_pipeline,
    X,
    outpath: str,
    top_features: list[str] | None = None,
    top_n: int = 20,
    class_index: int = 1,
    max_samples: int = 400,
    background_samples: int = 200,
    random_state: int = 42
) -> None:
    """
    Saves a SHAP beeswarm summary plot (Top-N features) for a fitted sklearn Pipeline.

    - Works for: LogisticRegression / RandomForestClassifier / XGBClassifier
    - Explains the classifier on the transformed feature space (imputer indicators + scaling, etc.)
    - Uses a subsample of X for speed (max_samples)
    - Uses median-imputed + indicator features if your pipeline includes them

    outpath: where to save the plot (png/pdf/etc.)
    """

    # Ensure DataFrame for feature names

    set_plot_style()
    
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)

    rng = np.random.default_rng(random_state)

    # Subsample evaluation set for clearer plot + speed
    n = len(X)
    if n > max_samples:
        idx = rng.choice(n, size=max_samples, replace=False)
        X_eval = X.iloc[idx].copy()
    else:
        X_eval = X.copy()

    # Split pipeline into preprocessing and classifier
    if not hasattr(fitted_pipeline, "named_steps"):
        raise ValueError("Expected a fitted sklearn Pipeline with named_steps.")

    steps = fitted_pipeline.named_steps
    clf = steps[list(steps.keys())[-1]]  # last step

    preproc_steps = [(name, step) for name, step in fitted_pipeline.steps[:-1]]
    preproc = Pipeline(preproc_steps) if len(preproc_steps) > 0 else None

    # Transform X through preprocessing
    if preproc is not None and len(preproc_steps) > 0:
        X_eval_t = preproc.transform(X_eval)
    else:
        X_eval_t = X_eval.values

    # Feature names after preprocessing (includes missingness indicators)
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

    feature_names = [clean_label_shap(str(s)) for s in feature_names]

    # Convert sparse -> dense
    try:
        import scipy.sparse as sp
        if sp.issparse(X_eval_t):
            X_eval_t = X_eval_t.toarray()
    except Exception:
        pass

    # Background for SHAP
    m = len(X_eval_t)
    if m > background_samples:
        bidx = rng.choice(m, size=background_samples, replace=False)
        X_bg = np.asarray(X_eval_t)[bidx]
    else:
        X_bg = np.asarray(X_eval_t)

    X_eval_t = np.asarray(X_eval_t)

    # Choose explainer
    model_type = clf.__class__.__name__.lower()

    if "logisticregression" in model_type:
        explainer = shap.LinearExplainer(clf, X_bg)
        shap_values = explainer.shap_values(X_eval_t)
    else:
        explainer = shap.TreeExplainer(clf, data=X_bg, feature_names=feature_names)
        shap_values = explainer.shap_values(X_eval_t, check_additivity=False)

    # Select class-1 SHAP values robustly across SHAP versions
    if isinstance(shap_values, list):
        sv = shap_values[class_index]
    else:
        sv = shap_values

    if hasattr(sv, "values"):  # Explanation object
        sv = sv.values

    if sv.ndim == 3:
        sv = sv[:, :, class_index]

    # Build a DataFrame for SHAP plotting (so feature names are correct)
    X_plot = pd.DataFrame(X_eval_t, columns=feature_names)

    # --- NEW: restrict to user-specified features (and preserve their order) ---
    if top_features is not None:
        # make sure names match your cleaned labels (you already clean feature_names)
        requested = [clean_label_shap(str(s)) for s in top_features]

        # keep only features that exist
        present = [f for f in requested if f in X_plot.columns]
        missing = [f for f in requested if f not in X_plot.columns]

        if len(present) == 0:
            raise ValueError(
                "None of the requested features were found after preprocessing/cleaning.\n"
                f"Missing examples: {missing[:10]}"
            )

        # reorder columns to match the given list
        X_plot = X_plot.loc[:, present]

        # slice SHAP values to the same columns (same order)
        col_idx = [feature_names.index(f) for f in present]
        sv = sv[:, col_idx]

        # override top_n for plotting size / display
        top_n = len(present)

    # Beeswarm summary plot (Top-N)
    plt.figure(figsize=(7.2, max(4.0, 0.28 * top_n + 1.5)), dpi=DPI)

    shap.summary_plot(
        sv,
        X_plot,
        max_display=top_n,
        show=False,
        plot_type="dot",
        plot_size=(7.2, max(4.0, 0.28 * top_n + 1.5)),
    )
    fig = plt.gcf()
    ax = plt.gca()


    ax.set_xlabel("SHAP Value", fontsize=FONT_SIZE -  OFFSET, fontname=FONT, labelpad=6)
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE -  OFFSET)
    ax.tick_params(axis="y", pad=6) 

    # Ensure tick font family (matplotlib doesn't always inherit for ticklabels)
    for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        t.set_fontname(FONT)

    if len(fig.axes) > 1:
        cax = fig.axes[-1]

        # colorbar label + tick labels
        cax.tick_params(axis="y", which="major", labelsize=FONT_SIZE -OFFSET)
        for t in list(cax.get_yticklabels()) + list(cax.get_xticklabels()):
            t.set_fontname(FONT)

        cax.set_ylabel("Feature Value", fontsize=FONT_SIZE -  OFFSET, fontname=FONT, labelpad=-10)

        # "Feature value" label font
        if cax.get_ylabel():
            cax.set_ylabel(cax.get_ylabel(), fontsize=FONT_SIZE - OFFSET, fontname=FONT, labelpad=-10)

        # "High" / "Low" texts are plain text objects on the colorbar axis
        for txt in getattr(cax, "texts", []):
            txt.set_fontname(FONT)
            txt.set_fontsize(FONT_SIZE -  OFFSET)

    # Subtle x-grid like your other figures
    ax.xaxis.grid(True, linestyle="-", linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)

    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", which="both", left=False, length=0) 

    sns.despine(ax=ax, left=True, bottom=False)

    # sns.despine(ax=ax)

    # Save
    safe_savefig(outpath, dpi=DPI)
    plt.close(fig)


def clean_label_shap(text):
        text = text.replace("_", " ")
        text = text.replace("Ionizable", "IL")
        text = text.replace("PEGylated", "PL")
        text = text.replace("PEG", "PL")
        text = text.replace("Sterol", "SL")
        text = text.replace("Helper", "HL")
        text = text.replace(" SMILES ", "-")
        text = text.replace("Additional", "AL")
        text = text.replace("Add", "AL")
        return text


def plot_shap_bar_from_importance(importance_df, outpath, top_features) -> None:
    """
    Publication-style horizontal bar plot for mean(|SHAP|) feature importance.

    Expects columns: 'feature' and 'mean_abs_shap' (or similar).
    """
    set_plot_style()

    code_colors = {
        "PL": COLOR_PALETTE_SHAP[0],  
        "HL": COLOR_PALETTE_SHAP[1],
        "IL": COLOR_PALETTE_SHAP[2],
        "SL": COLOR_PALETTE_SHAP[3],  
        "AL": COLOR_PALETTE_SHAP[4],
    }
    default_color = COLOR_PALETTE_SHAP[-1]
    
    df = importance_df[importance_df["feature"].isin(top_features)].copy()
    df.loc[:, "feature"] = df["feature"].astype(str).apply(clean_label_shap)

    # If not already sorted, sort so biggest is on top
    if "mean_abs_shap" in df.columns:
        df = df.sort_values("mean_abs_shap", ascending=True)

    def _extract_code(label: str) -> str | None:
        m = re.search(r"(?<![A-Za-z0-9])(IL|AL|SL|HL|PL)(?![A-Za-z0-9])", str(label))
        return m.group(1) if m else None

    codes = df["feature"].astype(str).apply(_extract_code)
    colors = codes.apply(lambda c: code_colors.get(c, default_color)).tolist()

    fig_h = max(3.6, 0.28 * len(df) + 1.2)
    fig, ax = plt.subplots(figsize=(7.0, fig_h), dpi=DPI)

    ax.barh(
        df["feature"],
        df["mean_abs_shap"],
        color=colors,
        edgecolor="#222222",
        linewidth=0.8,
        alpha=0.9,
    )

    ax.set_xlabel("Mean |SHAP value|", fontsize=FONT_SIZE - OFFSET, fontname=FONT, labelpad=6)
    ax.set_ylabel("")
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE - OFFSET)

    # Subtle gridlines (ACS-like)
    ax.xaxis.grid(True, linestyle="-", linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)

    legend_order = ["IL", "HL", "SL", "PL", "AL"]
    handles = [
        mpatches.Patch(facecolor=code_colors[k], edgecolor="#222222", label=k)
        for k in legend_order
        if k in code_colors
    ]

    leg = ax.legend(handles=handles, title="", frameon=True, loc="lower right", fontsize=FONT_SIZE - OFFSET)
    leg.get_frame().set_edgecolor("#333333")
    leg.get_frame().set_linewidth(0.8)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_alpha(1.0)

    sns.despine(ax=ax)
    fig.tight_layout()
    safe_savefig(outpath, dpi=DPI)
    plt.close(fig)

def plot_calibration_curve(
    model,
    X_test,
    y_test,
    outpath: str,
    name: str = "Model",
    n_bins: int = 10,
    strategy: str = "quantile",
) -> dict:
    """
    Calibration (reliability) curve for a binary classifier.

    What it shows:
      - x-axis: predicted probability (mean in each bin)
      - y-axis: observed positive rate in that bin
      - perfect calibration is the dashed diagonal

    Notes:
      - Requires model.predict_proba(X)[:, 1]
      - y_test should be 0/1 with 1 = "positive class" (in your case: Liver=1)

    Returns a dict with useful scalar metrics:
      - brier: Brier score (lower is better)
      - auc: ROC AUC (for reference)
    """
    os.makedirs(os.path.dirname(outpath), exist_ok=True)

    # predicted probabilities for the positive class
    y_proba = model.predict_proba(X_test)[:, 1]

    # calibration curve data
    frac_pos, mean_pred = calibration_curve(
        y_test, y_proba, n_bins=n_bins, strategy=strategy
    )

    # scalar metrics
    brier = brier_score_loss(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)

    # plot
    plt.figure(figsize=(6.2, 5.0))
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, label="Perfectly calibrated")
    plt.plot(mean_pred, frac_pos, marker="o", linewidth=2.0, label=f"{name}")

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed positive rate")
    plt.title(f"Calibration curve: {name}\nBrier={brier:.3f}, AUC={auc:.3f}")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(outpath, dpi=DPI)
    plt.close()

    return {"brier": float(brier), "auc": float(auc)}


def add_space_to_model_name(name):
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return name


def plot_calibration_with_hist(
    model,
    X_test,
    y_test,
    outpath: str,
    name: str = "Model",
    n_bins: int = 10,
    strategy: str = "quantile",
) -> dict:
    """
    Same calibration curve, plus a histogram of predicted probabilities.
    This is often nicer for papers because it shows how predictions are distributed.
    """
    os.makedirs(os.path.dirname(outpath), exist_ok=True)

    set_plot_style()

    model_color = COLOR_PALETTE1[0]
    ref_color = COLOR_PALETTE1[1]
    hist_color = COLOR_PALETTE1[2]

    y_proba = model.predict_proba(X_test)[:, 1]
    frac_pos, mean_pred = calibration_curve(
        y_test, y_proba, n_bins=n_bins, strategy=strategy
    )
    brier = brier_score_loss(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)

    fig = plt.figure(figsize=(6.2, 6.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.15)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    # top: reliability curve
    ax1.plot([0, 1], [0, 1], linestyle="--", linewidth=2.0, color=ref_color, label="Ideal")
    ax1.plot(mean_pred, frac_pos, marker="o", linewidth=2.0, color=model_color, label=f"{add_space_to_model_name(name)}")
    ax1.set_ylabel("Observed Positive Rate")
    # ax1.set_title(f"Calibration: {name}  (Brier={brier:.3f}, AUC={auc:.3f})")
    # ax1.legend(frameon=False)

    leg1 = ax1.legend(frameon=True, fontsize=FONT_SIZE)
    leg1.get_frame().set_edgecolor("#333333")
    leg1.get_frame().set_linewidth(0.8)
    leg1.get_frame().set_facecolor("white")
    leg1.get_frame().set_alpha(1.0)

    # bottom: histogram of predicted probs
    ax2.hist(y_proba, bins=20, color=hist_color, alpha=0.85, edgecolor="#222222", linewidth=0.6)
    ax2.set_xlabel("Predicted Probability", fontsize=FONT_SIZE, fontname=FONT, labelpad=6)
    ax2.set_ylabel("Count", fontsize=FONT_SIZE, fontname=FONT, labelpad=6)

    # grids + ticks + fonts
    for ax in (ax1, ax2):
        ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE)
        for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            t.set_fontname(FONT)
        ax.yaxis.grid(True, linestyle="-", linewidth=0.5, alpha=0.5)
        ax.set_axisbelow(True)

    # cleaner look: keep bottom spine, remove top/right (like others)
    sns.despine(ax=ax1)
    sns.despine(ax=ax2)

    fig.tight_layout()
    safe_savefig(outpath, dpi=DPI)
    plt.close(fig)

    return {"brier": float(f"{brier:.5f}"), "auc": float(f"{auc:.5f}")}


def plot_performance_vs_feature_count_clean(
    perf_csv_paths: list[str],
    outpath: str,
    metric_cv: str = "cv_auc_mean",
    metric_cv_std: str = "cv_auc_std",
    metric_test: str = "test_auc",
    show_test: bool = True,
    show_errorbars: bool = True,
) -> None:
    """
    Clean ablation plot: ROC-AUC vs number of selected features (Top-K).
    - One curve per *base* model (LogisticRegression / RandomForest / XGBoost)
    - Evenly spaced x-axis (categorical) so "All" doesn't squash the left side
    - Small legend (CV + Test per model)

    CSV expectation: columns include at least ["model", metric_cv, metric_cv_std, metric_test]
    """
    rows = []

    for p in perf_csv_paths:
        df = pd.read_csv(p)
        fname = os.path.basename(p).lower()

        # infer K from filename "...top20.csv"; otherwise treat as "All"
        m = re.search(r"top(\d+)", fname)
        k_label = f"Top {int(m.group(1))}" if m else "All"

        for _, r in df.iterrows():
            model_raw = str(r["model"])

            # defensive: strip "(Top xx)" if collaborator wrote it into the model name
            base_model = re.sub(r"\s*\(.*top.*\)\s*", "", model_raw, flags=re.IGNORECASE).strip()

            rows.append({
                "model": base_model,
                "k_label": k_label,
                "cv": float(r.get(metric_cv, np.nan)),
                "cv_std": float(r.get(metric_cv_std, np.nan)),
                "test": float(r.get(metric_test, np.nan)),
            })

    plot_df = pd.DataFrame(rows).dropna(subset=["cv"])
    if plot_df.empty:
        raise ValueError("No valid rows found. Check CSV paths and column names.")

    # Order K labels: Top 5/10/20/40/... then All at end
    def k_sort_key(s: str):
        if s.lower() == "all":
            return (10**9)
        mm = re.search(r"top\s*(\d+)", s.lower())
        return int(mm.group(1)) if mm else (10**8)

    k_labels = sorted(plot_df["k_label"].unique().tolist(), key=k_sort_key)

    # x positions are categorical (0,1,2,...) -> evenly spaced
    x = np.arange(len(k_labels))

    set_plot_style()

    model_colors = {
        "logreg": COLOR_PALETTE1[0],
        "rf": COLOR_PALETTE1[1],
        "xgb": COLOR_PALETTE1[4],
        "other": COLOR_PALETTE1[3],
    }

    def _model_key(name: str) -> str:
        n = str(name).lower()
        if "logistic" in n:
            return "logreg"
        if "random" in n or "forest" in n:
            return "rf"
        if "xgb" in n or "xgboost" in n:
            return "xgb"
        return "other"

    fig, ax = plt.subplots(figsize=(10, 6), dpi=DPI)

    for model_name, g in plot_df.groupby("model"):
        g = g.set_index("k_label").reindex(k_labels)
        color = model_colors[_model_key(model_name)]

        y_cv = g["cv"].values
        ax.plot(
            x,
            y_cv,
            marker="o",
            linewidth=2.0,
            color=color,
            label=f"{add_space_to_model_name(model_name)} (CV)",
        )

        if show_errorbars and g["cv_std"].notna().any():
            yerr = g["cv_std"].values
            ax.errorbar(
                x,
                y_cv,
                yerr=yerr,
                fmt="none",
                ecolor=color,
                capsize=3,
                linewidth=1.0,
                alpha=0.9,
            )

        if show_test and g["test"].notna().any():
            y_test = g["test"].values
            ax.plot(
                x,
                y_test,
                marker="s",
                linestyle="--",
                linewidth=1.6,
                color=color,
                alpha=0.9,
                label=f"{add_space_to_model_name(model_name)} (Test)",
            )

    ax.set_xticks(x)
    tick_labels = ["All" if lab.lower() == "all" else lab.replace("Top ", "") for lab in k_labels]
    ax.set_xticklabels(tick_labels)

    ax.set_xlabel("Number of Selected Features (K)", fontsize=FONT_SIZE, fontname=FONT, labelpad=6)
    ax.set_ylabel("ROC-AUC", fontsize=FONT_SIZE, fontname=FONT, labelpad=6)
    ax.set_ylim(0.6, 1.0)

    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE)
    for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        t.set_fontname(FONT)

    ax.set_title("")

    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.set_axisbelow(True)

    leg = ax.legend(frameon=True, fontsize=14, ncol=3)
    leg.get_frame().set_edgecolor("#333333")
    leg.get_frame().set_linewidth(0.8)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_alpha(1.0)

    sns.despine(ax=ax)
    fig.tight_layout()
    safe_savefig(outpath, dpi=DPI)
    plt.close(fig)

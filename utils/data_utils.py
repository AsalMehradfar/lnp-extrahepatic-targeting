from __future__ import annotations
import os, sys, pathlib
sys.path.insert(0, os.path.dirname(pathlib.Path(__file__).parent.absolute()))

from dataclasses import dataclass
from typing import Dict, List, Tuple

import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from sklearn.metrics import roc_auc_score

@dataclass
class DescriptorColumns:
    label: str = "y"
    composition: Tuple[str, ...] = ("Ionizable %", "Helper %", "Sterol %", "PEGylated %", "Additional %")
    polymer_mw: str = "Polymer Mw"


def ensure_outdirs(outdir: str) -> Dict[str, str]:
    figdir = os.path.join(outdir, "figures")
    tabdir = os.path.join(outdir, "tables")
    os.makedirs(figdir, exist_ok=True)
    os.makedirs(tabdir, exist_ok=True)
    return {"outdir": outdir, "figdir": figdir, "tabdir": tabdir}


def map_labels_to_binary(y: pd.Series) -> pd.Series:
    """
    Maps labels to 0/1. Assumes y contains 'Liver' and 'Non-Liver'.
    Liver -> 0, Non-Liver -> 1
    """
    y_mapped = y.map({"Liver": 0, "Non-Liver": 1})
    if y_mapped.isna().any():
        bad = sorted(set(y[y_mapped.isna()].astype(str).tolist()))
        raise ValueError(f"Unexpected labels in y. Found: {bad}")
    return y_mapped.astype(int)


def get_numeric_feature_columns(df: pd.DataFrame, exclude: List[str]) -> List[str]:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in num_cols if c not in exclude]


def safe_savefig(path: str, dpi: int = 250) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def basic_dataset_summary(
    desc_df: pd.DataFrame,
    labeled_df: pd.DataFrame,
    cols: DescriptorColumns,
    smiles_columns: list
) -> pd.DataFrame:
    """
    Produces a small summary table:
      - N total, N per class
      - #numeric descriptor columns
      - #descriptor columns per lipid type
    """

    label = cols.label
    if label not in desc_df.columns:
        raise ValueError(f"Descriptor file missing label column '{label}'.")

    summary = []

    # --- Total counts ---
    n_total = len(desc_df)
    counts = desc_df[label].value_counts().to_dict()

    summary.append({"metric": "N_total", "value": int(n_total)})
    for k, v in counts.items():
        summary.append({"metric": f"N_{k}", "value": int(v)})

    # --- Descriptor dimensionality ---
    exclude = [label] + list(cols.composition) + [cols.polymer_mw]
    descriptor_cols = [
        c for c in desc_df.columns
        if c not in exclude
    ]

    summary.append({
        "metric": "num_numeric_descriptor_columns",
        "value": int(len(descriptor_cols))
    })

    summary.append({
        "metric": "total_feature_columns",
        "value": int(desc_df.shape[1] - 1)
    })

    # --- Count descriptors per lipid type ---
    for col in smiles_columns:
        count = sum(c.startswith(col) for c in descriptor_cols)
        summary.append({
            "metric": f"num_descriptors_{col}",
            "value": int(count)
        })

    return pd.DataFrame(summary)


def count_unique_smiles(smiles_df: pd.DataFrame, label_col: str, smiles_cols: Dict[str, str]) -> pd.DataFrame:
    """
    Counts number of unique SMILES strings overall and per class, per lipid type.
    """
    if label_col not in smiles_df.columns:
        raise ValueError(f"SMILES file missing label column '{label_col}'.")

    out_rows = []
    for col in smiles_cols:
        if col not in smiles_df.columns:
            continue

        s = smiles_df[col].astype(str)
        s = s.replace({"nan": np.nan, "None": np.nan, "": np.nan})

        overall_unique = s.dropna().nunique()

        for cls_name, cls_df in smiles_df.groupby(label_col):
            s_cls = cls_df[col].astype(str).replace({"nan": np.nan, "None": np.nan, "": np.nan})
            out_rows.append({
                "smiles_column": col,
                "group": str(cls_name),
                "unique_smiles": int(s_cls.dropna().nunique()),
            })

        out_rows.append({
            "smiles_column": col,
            "group": "ALL",
            "unique_smiles": int(overall_unique),
        })

    return pd.DataFrame(out_rows)


def plot_formulation_distributions_old(
    desc_df: pd.DataFrame,
    cols: DescriptorColumns,
    outpath: str,
    exclude_vars: list[str] | None = ['Additional %']
) -> None:
    """
    Creates side-by-side boxplots for composition by class.
    You can exclude variables (e.g., ['Additional %']) only for this plot.
    """
    label = cols.label
    exclude_vars = exclude_vars or []

    variables = [c for c in cols.composition if c in desc_df.columns and c not in exclude_vars]

    plot_df = desc_df[[label] + variables].copy()
    for v in variables:
        plot_df[v] = pd.to_numeric(plot_df[v], errors="coerce")

    classes = sorted(plot_df[label].unique().tolist())
    if len(classes) != 2:
        raise ValueError(f"Expected 2 classes, found: {classes}")

    n_vars = len(variables)
    fig_w = max(10, 1.6 * n_vars)
    plt.figure(figsize=(fig_w, 4.8))

    positions, data, xticks, xtick_pos = [], [], [], []
    gap, within, base = 1.0, 0.30, 0.0

    for i, v in enumerate(variables):
        for j, cls in enumerate(classes):
            vals = plot_df.loc[plot_df[label] == cls, v].dropna().values
            data.append(vals)
            positions.append(base + i * gap + j * within)

        xtick_pos.append(base + i * gap + (len(classes) - 1) * within / 2)
        xticks.append(v)

    bp = plt.boxplot(
        data,
        positions=positions,
        widths=0.22,
        showfliers=False,
        patch_artist=True
    )

    # Color-code classes (alternating boxes correspond to classes)
    class_colors = {classes[0]: "white", classes[1]: "lightgray"}
    for idx, box in enumerate(bp["boxes"]):
        cls = classes[idx % 2]
        box.set_facecolor(class_colors[cls])
        box.set_edgecolor("black")
    for median in bp["medians"]:
        median.set_color("orange")

    plt.xticks(xtick_pos, xticks, rotation=30, ha="right")
    plt.ylabel("Value")
    plt.title("Formulation feature distributions by class")

    handles = [
        mpatches.Patch(facecolor=class_colors[classes[0]], edgecolor="black", label=str(classes[0])),
        mpatches.Patch(facecolor=class_colors[classes[1]], edgecolor="black", label=str(classes[1])),
    ]
    plt.legend(handles=handles, loc="upper right", frameon=True)

    safe_savefig(outpath)


def plot_formulation_distributions(
    desc_df: pd.DataFrame,
    cols: DescriptorColumns,
    outpath: str,
    exclude_vars: list[str] | None = ['Additional %'],
    figsize=(6, 5),    
) -> None:

    font = "Arial"

    sns.set_context("paper", font_scale=1.2)

    label = cols.label
    exclude_vars = exclude_vars or []

    variables = [c for c in cols.composition
                 if c in desc_df.columns and c not in exclude_vars]

    plot_df = desc_df[[label] + variables].copy()
    for v in variables:
        plot_df[v] = pd.to_numeric(plot_df[v], errors="coerce")

    classes = sorted(plot_df[label].unique().tolist())
    if len(classes) != 2:
        raise ValueError(f"Expected 2 classes, found: {classes}")

    # ---- Figure size tuned for ACS double column ----
    plt.figure(figsize=figsize)

    positions, data, xticks, xtick_pos = [], [], [], []
    gap, within, base = 1.0, 0.28, 0.0

    for i, v in enumerate(variables):
        for j, cls in enumerate(classes):
            vals = plot_df.loc[plot_df[label] == cls, v].dropna().values
            data.append(vals)
            positions.append(base + i * gap + j * within)

        xtick_pos.append(base + i * gap + (len(classes) - 1) * within / 2)
        tmp = v.replace(" %", "")
        if tmp != 'Sterol':
            tmp += "\nLipid"
        xticks.append(tmp)
    
    
    bp = plt.boxplot(
        data,
        positions=positions,
        widths=0.22,
        showfliers=False,
        patch_artist=True,
        boxprops=dict(linewidth=0.9),
        whiskerprops=dict(linewidth=0.9),
        capprops=dict(linewidth=0.9),
        medianprops=dict(color="black", linewidth=1.2)
    )

    # ---- Professional grayscale palette ----
    # class_colors = {
    #     classes[0]: "#B45555",   # E6D3A7
    #     classes[1]: "#5B78B8"
    # }
    box_alpha = 0.8
    class_colors_hex = {
        classes[0]: "#B45555",
        classes[1]: "#5B78B8",
    }

    class_colors = {k: mcolors.to_rgba(v, alpha=box_alpha) for k, v in class_colors_hex.items()}

    for idx, box in enumerate(bp["boxes"]):
        cls = classes[idx % 2]
        box.set_facecolor(class_colors[cls])
        box.set_edgecolor("#222222")
        # box.set_alpha(0.7)

    # ---- Axis formatting ----
    plt.xticks(xtick_pos, xticks, fontsize=12, fontname=font)
    plt.yticks(fontsize=12, fontname=font)
    plt.ylabel("Composition (%)", fontsize=12, fontname=font, labelpad=8)

    # Remove title (ACS style)
    # plt.title("Formulation feature distributions by class")

    # Subtle gridlines
    plt.gca().yaxis.grid(True, linestyle='-', linewidth=0.5, alpha=0.3)
    plt.gca().set_axisbelow(True)

    # Clean legend
    handles = [
        mpatches.Patch(facecolor=class_colors[classes[0]],
                       edgecolor="#333333",
                       label=str(classes[0])),
        mpatches.Patch(facecolor=class_colors[classes[1]],
                       edgecolor="#333333",
                       label=str(classes[1])),
    ]

    plt.legend(handles=handles,
               frameon=True,
               fontsize=12,
               loc="upper right")

    sns.despine()
    plt.tight_layout()

    # Save as vector for ACS
    plt.savefig(outpath, bbox_inches="tight", dpi=300)
    plt.close()


def summarize_top_feature_distributions(
    X: pd.DataFrame,
    y: pd.Series,
    features: list,
    out_dir: str,
    prefix: str = "top_features",
    max_features: int = 6,
    y_liver_value: int = 1,
    compute_single_feature_auc: bool = True,
) -> pd.DataFrame:

    os.makedirs(out_dir, exist_ok=True)

    # Keep only existing features
    feats = [f for f in features if f in X.columns]
    if len(feats) == 0:
        raise ValueError("None of the requested features exist in X.")

    # Ensure numeric where possible
    Xn = X[feats].apply(pd.to_numeric, errors="coerce").copy()
    yb = y.astype(int).copy()

    # Split masks
    mask_liver = (yb == y_liver_value)
    mask_non = (yb != y_liver_value)

    rows = []
    for i, f in enumerate(feats):
        if i >= max_features:
            break

        v = Xn[f]

        v_l = v[mask_liver].dropna()
        v_n = v[mask_non].dropna()

        # Basic stats
        def q(x, p):
            return float(np.nanpercentile(x, p)) if len(x) > 0 else np.nan

        med_l = q(v_l, 50)
        med_n = q(v_n, 50)
        iqr_l = q(v_l, 75) - q(v_l, 25) if len(v_l) > 0 else np.nan
        iqr_n = q(v_n, 75) - q(v_n, 25) if len(v_n) > 0 else np.nan

        mean_l = float(np.nanmean(v_l)) if len(v_l) > 0 else np.nan
        mean_n = float(np.nanmean(v_n)) if len(v_n) > 0 else np.nan
        std_l  = float(np.nanstd(v_l)) if len(v_l) > 0 else np.nan
        std_n  = float(np.nanstd(v_n)) if len(v_n) > 0 else np.nan

        # Simple effect size (median difference is intuitive for chemists)
        delta_median = med_l - med_n if (not np.isnan(med_l) and not np.isnan(med_n)) else np.nan

        # Optional: single-feature AUC (rough separability metric)
        auc1 = np.nan
        if compute_single_feature_auc:
            m = (~v.isna()) & (~yb.isna())
            if m.sum() >= 10 and len(np.unique(yb[m])) == 2:
                # AUC assumes higher score -> more likely Liver=1.
                # If direction is reversed, flip by (1 - AUC) so that AUC>=0.5 indicates separability.
                try:
                    raw_auc = roc_auc_score(yb[m], v[m])
                    auc1 = float(max(raw_auc, 1.0 - raw_auc))
                except Exception:
                    auc1 = np.nan

        rows.append({
            "feature": f,
            "n_total_non_missing": int((~v.isna()).sum()),
            "median_liver": med_l,
            "median_nonliver": med_n,
            "iqr_liver": iqr_l,
            "iqr_nonliver": iqr_n,
            "mean_liver": mean_l,
            "mean_nonliver": mean_n,
            "std_liver": std_l,
            "std_nonliver": std_n,
            "delta_median_liver_minus_nonliver": delta_median,
            "single_feature_auc_separability": auc1,
        })

    summary_df = pd.DataFrame(rows).round(5)

    # Save CSV (paper table source)
    csv_path = os.path.join(out_dir, f"{prefix}_distribution_summary.csv")
    summary_df.to_csv(csv_path, index=False)

    return summary_df


def plot_publication_ready_distributions(
    X, y, features, out_path,
    y_liver_value=1,
    max_features=6
):
    import numpy as np
    import matplotlib.pyplot as plt

    sns.set_style("white")
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8
    })

    feats = features[:max_features]

    mask_liver = (y == y_liver_value)
    mask_non = (y != y_liver_value)

    n = len(feats)
    cols = 3 if n >= 3 else n
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows), dpi=600)
    axes = np.array(axes).reshape(-1)

    for i, f in enumerate(feats):
        ax = axes[i]

        v_l = X.loc[mask_liver, f].dropna()
        v_n = X.loc[mask_non, f].dropna()

        # KDE curves
        sns.kdeplot(v_n, ax=ax, linewidth=2, label="Non-Liver")
        sns.kdeplot(v_l, ax=ax, linewidth=2, label="Liver")

        # Median lines
        if len(v_n) > 0:
            ax.axvline(np.median(v_n), linestyle="--", linewidth=1)
        if len(v_l) > 0:
            ax.axvline(np.median(v_l), linestyle="--", linewidth=1)

        ax.set_title(f)
        ax.set_ylabel("Density")
        ax.set_xlabel("")

        # Remove top/right spines
        sns.despine(ax=ax)

        if i == 0:
            ax.legend(frameon=False)

    # Hide unused axes
    for j in range(n, rows * cols):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_top_feature_violins(
    X: pd.DataFrame,
    y: pd.Series,
    features: list,
    out_path: str,
    y_map: dict = None,
    order_labels: tuple = ("Liver", "Non-Liver"),
    max_features: int = 10,
):
    """
    Violin plots for top features (raw feature values), split by class.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix with column names.
    y : pd.Series
        Labels aligned with X index (can be strings or 0/1).
    features : list
        Feature names to plot (in desired order).
    out_path : str
        Save path for the figure.
    y_map : dict, optional
        If y is numeric (e.g., {0:"Liver", 1:"Non-Liver"}) or inverse mapping.
        If None, y is assumed already in the target label strings.
    order_labels : tuple
        Class order on plots.
    max_features : int
        Max number of features to include (top N).
    """
    sns.set_style("whitegrid")
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

    feats = features[:max_features]
    df = X[feats].copy()
    df["label"] = y.values

    # Map label if needed
    if y_map is not None:
        df["label"] = df["label"].map(y_map)

    # Long-form
    long_df = df.melt(id_vars=["label"], var_name="feature", value_name="value")
    long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
    long_df = long_df.dropna(subset=["value", "label"])

    # Keep ordering
    long_df["feature"] = pd.Categorical(long_df["feature"], categories=feats, ordered=True)
    long_df["label"] = pd.Categorical(long_df["label"], categories=list(order_labels), ordered=True)

    # Plot
    fig_h = max(4.5, 0.38 * len(feats) + 2.0)
    plt.figure(figsize=(7.2, fig_h), dpi=600)

    ax = sns.violinplot(
        data=long_df,
        y="feature",
        x="value",
        hue="label",
        split=True,
        inner=None,      # we'll add medians ourselves
        cut=0,
        linewidth=0.8,
    )

    # Add medians as small points
    med = long_df.groupby(["feature", "label"])["value"].median().reset_index()
    sns.scatterplot(
        data=med,
        y="feature",
        x="value",
        hue="label",
        # dodge=True,
        ax=ax,
        s=18,
        legend=False
    )

    ax.set_xlabel("Feature value")
    ax.set_ylabel("")
    ax.set_title("Top features: value distributions by class")
    ax.legend(title="", frameon=True, loc="lower right")

    sns.despine(ax=ax, left=False, bottom=False)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

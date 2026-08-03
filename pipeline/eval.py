import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from utils.data_utils import safe_savefig

FONT_SIZE = 16

ACSNANO_PALETTE = [
    "#B45555",  # dusty red
    "#D6B98C",  # warm tan
    "#5B78B8",  # muted blue
    "#E6D3A7",  # sand/beige
    "#5B78B8",  # muted blue
    "#8EA6D6",  # light muted blue
    "#B9CFEA",  # very light blue
    "#D6B98C",  # warm tan
    "#9A9A9A",  # gray
]

def evaluate_model(
    model,
    X_test,
    y_test,
    name="Model",
    X_train=None,
    y_train=None,
    out_csv_path=None,
    cv_splits=5,
    random_state=42,
    positive_label=1
):
    """
    Evaluate a binary classifier with metrics suitable for main paper:
      - Test: ROC-AUC, Accuracy, Precision, Recall(Sensitivity), Specificity, F1
      - Train CV: ROC-AUC mean ± std (StratifiedKFold)

    Saves a CSV row if out_csv_path is provided.
    Returns a dict of metrics + (fpr, tpr, auc) for ROC plotting.
    """

    # ---- Predictions ----
    y_pred = model.predict(X_test)

    # predict_proba is preferred; fallback to decision_function if needed
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
    else:
        raise ValueError("Model must support predict_proba or decision_function for ROC-AUC.")

    # ---- Core test metrics ----
    test_auc = roc_auc_score(y_test, y_score)
    acc = accuracy_score(y_test, y_pred)

    prec = precision_score(y_test, y_pred, pos_label=positive_label, zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label=positive_label, zero_division=0)  # sensitivity
    f1 = f1_score(y_test, y_pred, pos_label=positive_label, zero_division=0)

    # Confusion matrix with explicit label order [0,1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Specificity = TN / (TN + FP)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan

    # ROC curve points (for plotting)
    fpr, tpr, thresholds = roc_curve(y_test, y_score)

    # ---- CV AUC on training (mean ± std) ----
    cv_auc_mean, cv_auc_std = np.nan, np.nan
    if X_train is not None and y_train is not None:
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
        # cross_val_score uses estimator cloning; good practice for paper reporting
        aucs = cross_val_score(model, X_train, y_train, scoring="roc_auc", cv=cv, n_jobs=-1)
        cv_auc_mean = float(np.mean(aucs))
        cv_auc_std = float(np.std(aucs))

    # ---- Print concise report ----
    print(f"\n=== {name} Evaluation ===")
    print(f"Test ROC-AUC: {test_auc:.4f}")
    print(f"Test Accuracy: {acc:.4f}")
    # print(f"Test Precision: {prec:.4f}")
    # print(f"Test Recall (Sensitivity): {rec:.4f}")
    # print(f"Test Specificity: {specificity:.4f}")
    # print(f"Test F1: {f1:.4f}")
    # print("Confusion Matrix [ [TN FP] [FN TP] ]:\n", cm)

    if X_train is not None and y_train is not None:
        print(f"CV ROC-AUC ({cv_splits}-fold): {cv_auc_mean:.4f} ± {cv_auc_std:.4f}")

    # ---- Pack results ----
    results = {
        "model": name,
        "test_auc": round(float(test_auc), 5),
        "test_accuracy": round(float(acc), 5),
        "test_precision": round(float(prec), 5),
        "test_recall_sensitivity": round(float(rec), 5),
        "test_specificity": round(float(specificity), 5),
        "test_f1": round(float(f1), 5),
        # "tn": int(tn),
        # "fp": int(fp),
        # "fn": int(fn),
        # "tp": int(tp),
        "cv_auc_mean": round(float(cv_auc_mean), 5) if not np.isnan(cv_auc_mean) else np.nan,
        "cv_auc_std": round(float(cv_auc_std), 5) if not np.isnan(cv_auc_std) else np.nan,
    }


    # ---- Save CSV (single row; append if exists) ----
    if out_csv_path is not None:
        df_row = pd.DataFrame([results])
        try:
            # append if file exists
            existing = pd.read_csv(out_csv_path)
            combined = pd.concat([existing, df_row], ignore_index=True)
            combined.to_csv(out_csv_path, index=False)
        except FileNotFoundError:
            df_row.to_csv(out_csv_path, index=False)

    return results, (fpr, tpr, test_auc)


import matplotlib.pyplot as plt

# def plot_roc_curves(roc_items, outpath):
#     plt.figure(figsize=(6.2, 5.2), dpi=300)

#     for item in roc_items:
#         plt.plot(
#             item["fpr"],
#             item["tpr"],
#             label=f'{item["name"]} (AUC={item["auc"]:.3f})',
#             drawstyle="steps-post",
#             linewidth=2,
#         )

#     plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
#     plt.xlabel("False Positive Rate")
#     plt.ylabel("True Positive Rate")
#     plt.title("ROC curves on held-out test set")
#     plt.legend(frameon=True, loc="lower right")
#     plt.tight_layout()
#     safe_savefig(outpath)

def plot_roc_curves(
    roc_items,
    outpath,
    *,
    palette: str = "acsnano",
    font: str = "Arial",
    figsize: tuple[float, float] = (6, 5),
    dpi: int = 600,
    step: bool = False,
):
    """
    Publication-style ROC curves (ACS-like).
    roc_items: list of dicts with keys: name, fpr, tpr, auc
    """
    import seaborn as sns

    sns.set_context("paper", font_scale=1.2)
    sns.set_style(
        "ticks",
        rc={
            "font.family": font,
            "axes.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        },
    )

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    if isinstance(palette, list):
        colors = palette
    elif palette == "acsnano":
        colors = ACSNANO_PALETTE
    else:
        colors = sns.color_palette(palette, n_colors=len(roc_items))

    for item, color in zip(roc_items, colors):
        name = item["name"]
        if name == 'LogisticRegression':
            name = 'Logistic Regression'
        elif name == 'RandomForest':
            name = 'Random Forest'
        ax.plot(
            item["fpr"],
            item["tpr"],
            color=color,
            linewidth=2.0,
            alpha=0.9,
            drawstyle="steps-post" if step else "default",
            label=f'{name} (AUC={item["auc"]:.3f})',
        )

    # Diagonal reference
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0, color="#777777", zorder=0, label="Random Classifier (AUC=0.5)")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)

    ax.set_xlabel("False Positive Rate", labelpad=6, fontsize=FONT_SIZE)
    ax.set_ylabel("True Positive Rate", labelpad=6, fontsize=FONT_SIZE)
    # No title (ACS figure captions handle this)

    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE)

    ax.grid(True, linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)

    ax.legend(frameon=True, loc="lower right", fontsize=14)

    sns.despine(ax=ax)
    fig.tight_layout()
    safe_savefig(outpath, dpi=dpi)
    plt.close(fig)
    
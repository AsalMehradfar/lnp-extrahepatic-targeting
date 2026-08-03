import os, sys, pathlib
sys.path.insert(0, os.path.dirname(pathlib.Path(__file__).parent.absolute()))

import pandas as pd
import random
import numpy as np
from sklearn.model_selection import train_test_split
import joblib
from pipeline.shap_imp import shap_feature_importance, normalize_importance
from pipeline.feature_ranking import build_consensus_feature_ranking, filter_to_selected_features, get_top_features_from_consensus
from pipeline.models import *
from pipeline.eval import evaluate_model, plot_roc_curves
from utils.visual_utils import plot_shap_bar_from_importance, plot_shap_beeswarm, plot_calibration_with_hist, plot_performance_vs_feature_count_clean
from utils.data_utils import summarize_top_feature_distributions

SEED = 42

random.seed(SEED)
rng = np.random.default_rng(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)


def prepare_features_and_labels(df):
    """
    Prepares X (features) and y (labels) from the dataframe.
    Filters out rows with missing labels, and maps labels:
      Liver -> 1
      Non-Liver -> 0
    """
    df_clean = df[df["y"].notna()].copy()

    # Map string labels to 0/1 (robust to extra whitespace / case)
    y_raw = df_clean["y"].astype(str).str.strip()
    y = y_raw.map({"Non-Liver": 0, "Liver": 1})

    # Drop rows where mapping failed (unexpected label)
    df_clean = df_clean.loc[y.notna()].copy()
    y = y.loc[y.notna()].astype(int)

    X = df_clean.drop(columns=["y"])
    return X, y

def run_training_pipeline(df, output_dir="results", top_n=20):

    # Create folders
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "importance"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "tables"), exist_ok=True)

    csv_path = os.path.join(output_dir, "tables", "model_performance.csv")
    if os.path.exists(csv_path):
        os.remove(csv_path)

    csv_path_top = os.path.join(output_dir, "tables", f"model_performance_top{top_n}.csv")
    if os.path.exists(csv_path_top):
        os.remove(csv_path_top)

    # Prepare data
    X, y = prepare_features_and_labels(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, random_state=SEED, test_size=0.2
    )
    
    # Model registry
    model_specs = [
        ("LogisticRegression", train_logistic_regression, "logistic_regression"),
        ("RandomForest", train_random_forest, "random_forest"),
        ("XGBoost", train_xgboost, "xgboost"),
    ]

    roc_items_test = []
    trained_models = {}
    imp_norm_map = {}

    # Train/evaluate full-feature models
    for model_name, train_fn, stub in model_specs:

        model = train_fn(X_train, y_train)
        trained_models[model_name] = model
        _, roc_tuple = evaluate_model(model, X_test, y_test, name=model_name, X_train=X_train, y_train=y_train, out_csv_path=csv_path)

        roc_items_test.append({
            "name": model_name,
            "fpr": roc_tuple[0],
            "tpr": roc_tuple[1],
            "auc": roc_tuple[2],
        })
        joblib.dump(model, os.path.join(output_dir, "models", f"{stub}.pkl"))

        imp_df, _ = shap_feature_importance(model, X_test)
        imp_norm = normalize_importance(imp_df)
        imp_norm.to_csv(
            os.path.join(output_dir, "importance", f"shap_importance_{stub}.csv"),
            index=False
        )

        imp_norm_map[model_name] = imp_norm

    # Plot held-out test ROC
    plot_roc_curves(
        roc_items_test,
        outpath=os.path.join(output_dir, "figures", "roc_test_models.png")
    )

    # Build consensus ranking
    consensus_df = build_consensus_feature_ranking(
        imp_norm_map["LogisticRegression"],
        imp_norm_map["RandomForest"],
        imp_norm_map["XGBoost"],
        feature_col="feature",
        importance_col="normalized_importance",
        consensus="median"
    )

    consensus_path = os.path.join(output_dir, "importance", "consensus_feature_ranking.csv")
    consensus_df.to_csv(consensus_path, index=False)

    # Train/evaluate Top-N models
    top_features = get_top_features_from_consensus(consensus_path, top_n=top_n)
    summarize_top_feature_distributions(X=X, 
                                        y=y,
                                        features=top_features,                 # you can pass top 10 or top 20 here
                                        out_dir=os.path.join(output_dir, "tables"),
                                        prefix="top_features",
                                        max_features=20,                        # plots only first 6 to avoid overcrowding
                                        y_liver_value=1,                       # set after you remap to Liver=1
                                        compute_single_feature_auc=True)

    all_cals = []
    for model_name, _, stub in model_specs:                                
        plot_shap_bar_from_importance(imp_norm_map[model_name], outpath=os.path.join(output_dir, "figures", f"shap_bar_{stub}.png"), top_features=top_features)
        plot_shap_beeswarm(trained_models[model_name], X_test, outpath=os.path.join(output_dir, "figures", f"shap_beeswarm_{stub}.png"), top_features=top_features, top_n=20)
        cal = plot_calibration_with_hist(trained_models[model_name], X_test, y_test,
                outpath=os.path.join(output_dir, "figures", f"calibration_{stub}.png"),
                name=model_name,
                n_bins=10,
                strategy="quantile"
            )
        cal_row = {"model": model_name}
        cal_row.update(cal)
        all_cals.append(cal_row)

    df_cals = pd.DataFrame(all_cals)
    df_cals.to_csv(os.path.join(output_dir, "tables", "calibration_metrics.csv"), index=False)

    X_train_top, X_test_top = filter_to_selected_features(X_train, X_test, top_features)

    for model_name, train_fn, stub in model_specs:
        model_top = train_fn(X_train_top, y_train)

        evaluate_model(model_top, X_test_top, y_test, name=f"{model_name} (Top {top_n})", X_train=X_train_top, y_train=y_train, out_csv_path=csv_path_top)

    perf_paths = [
    "results/tables/model_performance_top5.csv",
    "results/tables/model_performance_top10.csv",
    "results/tables/model_performance_top20.csv",
    "results/tables/model_performance_top40.csv",
    "results/tables/model_performance.csv",  # all features
    ]

    # plot_performance_vs_feature_count_clean(
    #     perf_csv_paths=perf_paths,
    #     outpath="results/figures/perf_vs_k.png",
    #     show_test=True,
    #     show_errorbars=True
    # )
    print("\nModels, metrics, SHAP, and plots saved to:", output_dir)


if __name__ == "__main__":
    df = pd.read_csv("data/labeled_data_with_descriptors_filtered.csv")
    df = df.copy(deep=True)

    print("Number of features:", len(df.columns) - 1)  # Exclude target column
    df.reset_index(drop=True, inplace=True)
    # print(df.head())

    print("\nLabel distribution:")
    print(df["y"].value_counts(dropna=False))
    run_training_pipeline(df)

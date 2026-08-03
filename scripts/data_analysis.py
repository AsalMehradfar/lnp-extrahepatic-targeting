from __future__ import annotations
import os, sys, pathlib
sys.path.insert(0, os.path.dirname(pathlib.Path(__file__).parent.absolute()))
os.environ["KMP_WARNINGS"] = "0"

import argparse
import pandas as pd

from utils.data_utils import (
    DescriptorColumns,
    ensure_outdirs,
    count_unique_smiles,
    plot_formulation_distributions,
    basic_dataset_summary,
)

from utils.visual_utils import (
    plot_pca_projection,
    plot_tsne_projection,
    plot_umap_projection,
    plot_unique_smiles_counts,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptors_csv", type=str, default="data/labeled_data_with_descriptors_filtered.csv",
                        help="Path to descriptor dataset CSV (y + composition + Mw + descriptors).")
    parser.add_argument("--smiles_csv", type=str, default="data/labeled_data.csv",
                        help="Optional path to SMILES-only dataset CSV (y + SMILES columns).")
    parser.add_argument("--outdir", type=str, default="results", help="Output directory.")
    parser.add_argument("--label_col", type=str, default="y", help="Label column name (default: y).")
    args = parser.parse_args()

    paths = ensure_outdirs(args.outdir)

    # Load descriptor dataset
    desc_df = pd.read_csv(args.descriptors_csv)
    labeled_df = pd.read_csv(args.smiles_csv)
    cols = DescriptorColumns(label=args.label_col)

    # Step 1: Basic summary
    smiles_cols = ["IL SMILES", "Helper SMILES", "Sterol SMILES", "PEG SMILES", "Add SMILES", "Polymer SMILES"]

    summary_df = basic_dataset_summary(
        desc_df=desc_df,
        labeled_df=labeled_df,
        cols=cols,
        smiles_columns=smiles_cols
    )
    summary_path = os.path.join(paths["tabdir"], "basic_dataset_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"[Saved] {summary_path}")

    uniq_df = count_unique_smiles(labeled_df, label_col=args.label_col, smiles_cols=smiles_cols)
    uniq_path = os.path.join(paths["tabdir"], "unique_smiles_counts.csv")
    uniq_df.to_csv(uniq_path, index=False)
    print(f"[Saved] {uniq_path}")

    # Step 2: Unique SMILES counts plot
    uniq_plot_path = os.path.join(paths["figdir"], "unique_smiles.png")
    plot_unique_smiles_counts(uniq_df, uniq_plot_path, figsize=(6,4))
    print(f"[Saved] {uniq_plot_path}")

    # Step 3: Formulation distributions
    dist_path = os.path.join(paths["figdir"], "formulation_distributions.png")
    plot_formulation_distributions(desc_df, cols, dist_path, figsize=(6,4))
    print(f"[Saved] {dist_path}")

    # # Step 4: PCA 
    # pca_path = os.path.join(paths["figdir"], "pca_projection.png")
    # plot_pca_projection(desc_df, cols, pca_path)
    # print(f"[Saved] {pca_path}")

    # # Step 4: TSNE 
    # tsne_path = os.path.join(paths["figdir"], "tsne_projection.png")
    # plot_tsne_projection(desc_df, cols, tsne_path)
    # print(f"[Saved] {tsne_path}")

    # # Step 4: UMAP
    # umap_path = os.path.join(paths["figdir"], "umap_projection.png")
    # plot_umap_projection(desc_df, cols, umap_path)
    # print(f"[Saved] {umap_path}")

if __name__ == "__main__":
    main()

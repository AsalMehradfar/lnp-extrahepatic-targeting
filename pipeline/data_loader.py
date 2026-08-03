import pandas as pd
import numpy as np
from rdkit import Chem

def validate_sum_and_save(df, selected_columns, output_csv="invalid_rows.csv"):
    """
    Checks if the sum of selected columns in each row is exactly 100.0
    (after accounting for NaNs). Saves any failing rows (bad sum or NaN present) to a CSV.

    Args:
        df (pd.DataFrame): Input dataframe
        selected_columns (list): List of column names to sum
        output_csv (str): Path to save the failing rows
    """
    # Calculate row-wise sum (ignoring NaNs)
    row_sums = df[selected_columns].sum(axis=1)

    # Identify rows where:
    # 1. The sum is not close to 100.0 due to either bad values or float issues
    # 2. There are any NaNs in the selected columns
    invalid_mask = ((row_sums < 99.89) | (row_sums > 100.11)) | df[selected_columns].isna().any(axis=1)

    # Extract failing rows
    invalid_rows = df[invalid_mask]
    invalid_rows["Sum"] = row_sums[invalid_mask]

    # Save to CSV
    if len(invalid_rows) > 0:
        invalid_rows.to_csv(output_csv, index=False)
        print(f"✅ Saved {len(invalid_rows)} invalid rows to '{output_csv}'")

    return invalid_rows


def validate_multiple_smiles_columns(df, smiles_columns, output_csv="invalid_smiles.csv"):
    """
    Checks a list of SMILES columns and identifies rows where any SMILES string is invalid.
    Adds a new column 'invalid_smiles_columns' listing which columns had invalid SMILES.

    Args:
        df (pd.DataFrame): Input DataFrame.
        smiles_columns (list of str): List of column names containing SMILES strings.
        output_csv (str): File to save invalid rows.
    """
    invalid_rows = []

    for idx, row in df.iterrows():
        invalid_cols = []
        for col in smiles_columns:
            smiles = row.get(col)
            if pd.notna(smiles):
                mol = Chem.MolFromSmiles(smiles)
                if not mol:
                    invalid_cols.append(col)
        if invalid_cols:
            invalid_rows.append((idx, invalid_cols))

    # Extract and annotate invalid rows
    invalid_df = df.loc[[idx for idx, _ in invalid_rows]].copy()
    invalid_df["invalid_smiles_columns"] = [cols for _, cols in invalid_rows]

    # Save to CSV
    if len(invalid_df) > 0:
        invalid_df.to_csv(output_csv, index=False)
        print(f"❗ Found {len(invalid_df)} rows with invalid SMILES. Saved to '{output_csv}'.")

    return invalid_df


def load_and_label_data(filepath):
    df = pd.read_excel(filepath, sheet_name=0, na_values="-")

    # Rename and select columns
    df = df.rename(columns={
        "Unique Formulation ID": "form_id",
        "Non-Liver (y/n)": "non_liver",
        "ionizable SMILES": "IL SMILES",
        "helper smiles": "Helper SMILES",
        "sterol smiles": "Sterol SMILES",
        "pegylated smiles": "PEG SMILES",
        "Additional lipid smiles": "Add SMILES",
        "Additional lipid %": "Additional %",
        "polymer repeating unit": "Polymer SMILES",
        "polymer Mw": "Polymer Mw"
    })

    # Select relevant columns
    percent_start = df.columns.get_loc("Ionizable %")
    percent_end = df.columns.get_loc("Additional %") + 1
    smiles_start = df.columns.get_loc("IL SMILES")
    smiles_end = df.columns.get_loc("Add SMILES") + 1

    selected_cols = (["form_id", "non_liver", "Liver", "Spleen", "Lung", "Kidney", "Heart", "Pancreas", "Brain", "Lymph Node", "Intestine", "Placenta", "Ovaries"] +
                     df.columns[percent_start:percent_end].tolist() +
                     df.columns[smiles_start:smiles_end].tolist() +
                     ["Polymer SMILES", "Polymer Mw"])

    df = df[selected_cols]

    # Add target label
    def label_row(row):
        if row["Liver"] == 1 and 1 not in row[["Spleen", "Lung", "Kidney", "Heart", "Pancreas", "Brain", "Lymph Node", "Intestine", "Placenta", "Ovaries"]].values:
            return "Liver"
        elif 1 in row[["Spleen", "Lung", "Kidney", "Heart", "Pancreas", "Brain", "Lymph Node", "Intestine", "Placenta", "Ovaries"]].values:
            return "Non-Liver"
        else:
            return np.nan

    df.insert(1, "y", df.apply(label_row, axis=1))

    # ❗ Remove rows with NaN target label
    df = df[df["y"].notna()].copy()

    df = df.drop(columns=["Spleen", "Lung", "Kidney", "Heart", "Pancreas", "Brain", "Lymph Node", "Intestine", "Placenta", "Ovaries"])
    df = df.drop(columns=["non_liver", "Liver"])

    columns_to_scale = ['Ionizable %', 'Helper %', 'Sterol %', 'PEGylated %', 'Additional %']
    validate_sum_and_save(df, columns_to_scale, output_csv="invalid_rows.csv")

    # Clean SMILES strings
    df["IL SMILES"] = df["IL SMILES"].str.replace(r'\s+', ' ', regex=True).str.strip()
    df["Helper SMILES"] = df["Helper SMILES"].str.replace(r'\s+', ' ', regex=True).str.strip()
    df["Sterol SMILES"] = df["Sterol SMILES"].str.replace(r'\s+', ' ', regex=True).str.strip()
    df["PEG SMILES"] = df["PEG SMILES"].str.replace(r'\s+', ' ', regex=True).str.strip()
    df["Add SMILES"] = df["Add SMILES"].str.replace(r'\s+', ' ', regex=True).str.strip()
    validate_multiple_smiles_columns(df, smiles_columns=["IL SMILES", "Helper SMILES", "Sterol SMILES", "PEG SMILES", "Add SMILES"], output_csv="invalid_smiles.csv")

    print("Number of features:", len(df.columns) - 1)  # Exclude target column
    constant_cols = df.columns[df.nunique(dropna=True) <= 1]
    df = df.drop(columns=constant_cols)
    print("Dropping constant columns:", list(constant_cols))

    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    df.to_csv("data/labeled_data.csv", index=False)

    return df


def load_and_label_data_csv(filepath):
    df = pd.read_csv(filepath, na_values="-")

    drop_cols = (["form_id", "Unnamed: 0"] + ["IL SMILES", "Helper SMILES", "Sterol SMILES", "PEG SMILES", "Add SMILES", "Polymer SMILES"])

    df = df.drop(columns=drop_cols)

    print("Number of features:", len(df.columns) - 1)  # Exclude target column
    constant_cols = df.columns[df.nunique(dropna=True) <= 1]
    df = df.drop(columns=constant_cols)
    print("Dropping constant columns:", len(list(constant_cols)))
    print("Number of features after dropping constants:", len(df.columns) - 1)  # Exclude target column

    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    df.to_csv("data/labeled_data_with_descriptors_filtered.csv", index=False)

    return df
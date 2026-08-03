<h1 align="center">Decoding Extrahepatic Targeting of Lipid Nanoparticles with Interpretable Machine Learning</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License"/></a>
  <a href="https://github.com/AsalMehradfar/lnp-extrahepatic-targeting/stargazers"><img src="https://img.shields.io/github/stars/AsalMehradfar/lnp-extrahepatic-targeting?style=social" alt="GitHub Stars"/></a>
</p>

<p align="justify">
This repository provides the official implementation accompanying our study on predicting the extrahepatic targeting of lipid nanoparticles (LNPs) using interpretable machine learning. In addition to the complete training and evaluation pipeline, the repository includes the curated datasets used in this work, including standardized molecular structures, finalized targeting labels, and the extracted molecular descriptor representations, enabling full reproducibility of the reported results.
</p>

<p align="justify">
The proposed pipeline integrates RDKit-derived molecular descriptors from multiple LNP components with formulation composition variables to construct a unified 808-dimensional feature representation. Logistic regression, random forest, and XGBoost models are systematically evaluated to identify consensus molecular determinants associated with extrahepatic targeting. Model interpretation is further supported through consensus feature ranking and SHAP analysis, providing chemically interpretable insights into LNP biodistribution.
</p>

## 📖 Table of Contents

* [Environment Setup](#%EF%B8%8F-environment-setup)
* [Usage](#-usage)
* [Citation](#-citation)
* [Where to Ask for Help](#-where-to-ask-for-help)

---

## ⚙️ Environment Setup

We recommend using [Conda](https://docs.conda.io/en/latest/) to manage dependencies.

#### 📦 Install via `environment.yml`

Clone the repository and create the environment:

```bash
# Clone the repository
git clone https://github.com/AsalMehradfar/lnp-extrahepatic-targeting.git
cd lnp-extrahepatic-targeting

# Create the environment
conda env create -f environment.yml

# Activate the environment
conda activate lnptargeting
```

#### 🔄 Optional: Update Environment

```bash
conda env update -f environment.yml --prune
```

---

## 🚀 Usage

This repository contains the curated datasets and complete implementation required to reproduce all experiments presented in the accompanying paper. No additional data preparation is required.

### 1. Data Analysis

To reproduce the dataset analyses, distributions, and descriptive statistics presented in the paper, run:

```bash
python scripts/data_analysis.py
```

This script generates the data analysis results and visualization figures reported in the manuscript.

---

### 2. Model Training and Evaluation

To reproduce the machine learning experiments, including model training, performance evaluation, consensus molecular determinant identification, SHAP analysis, and the corresponding figures reported in the paper, run:

```bash
python scripts/train_models.py
```

This script reproduces the complete machine learning pipeline using the curated datasets included in this repository.

---

## 🎯 Citation

If you use this repository in your research, please cite our paper:

**arXiv:** *To be added*

```bibtex
% To be added after publication.
```

---

## ❓ Where to Ask for Help

<p align="justify">
If you have any questions, feel free to open a <a href="https://github.com/AsalMehradfar/lnp-extrahepatic-targeting/discussions">Discussion</a> and ask your question. You can also email <a href="mailto:mehradfa@usc.edu">mehradfa@usc.edu</a> (Asal Mehradfar).
</p>

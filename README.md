# Network Traffic Anomaly Detection

A machine learning project for detecting anomalous network packets using tabular packet-level features, built with a modular `scikit-learn` pipeline and a multi-model comparison workflow.

## Overview

- **Goal:** Classify network flows as **normal (`BENIGN` -> `0`)** or **anomalous (`Attack` -> `1`)** and compare multiple ML algorithms (linear, tree-based, boosting, margin/kernel, distance-based, and unsupervised anomaly detection).
- **Dataset:** **Improved CICIDS2017** (`dataset/CICIDS2017_improved/`) — **~1.1 GB** across 5 daily CSV files (`2,099,976` total rows × `91` columns).
  - Source: [Improved CICIDS2017 and CSECICIDS2018 on Kaggle](https://www.kaggle.com/datasets/ernie55ernie/improved-cicids2017-and-csecicids2018/code) *(this project uses the `CICIDS2017_improved` subset)*.
- **Project Roadmap:** See [`plan.md`](plan.md) for the detailed step-by-step plan and ML pipeline design.

## Project Structure

```text
Network Traffic Anomaly Detection/
├── dataset/
│   └── CICIDS2017_improved/
│       ├── monday.csv                # 371,624 rows (100% BENIGN)
│       ├── tuesday.csv               # 322,078 rows (BENIGN, FTP/SSH-Patator)
│       ├── wednesday.csv             # 496,641 rows (BENIGN, DoS, Heartbleed)
│       ├── thursday.csv              # 362,076 rows (BENIGN, Infiltration, Web Attacks)
│       └── friday.csv                # 547,557 rows (BENIGN, Portscan, DDoS, Botnet)
├── notebooks/
│   ├── eda.ipynb                     # Exploratory data analysis & data quality checks
│   └── experiments.ipynb             # Prototyping & visual model comparisons
├── src/
│   ├── __init__.py
│   ├── config.py                     # Paths, random seed, leakage columns, sample size
│   ├── data_loader.py                # Load/sample CICIDS2017 CSVs, binary label map, split
│   ├── preprocessing.py              # Inf->NaN cleaner, ColumnTransformer + Pipeline builder
│   ├── train_compare.py              # Cross-validate multiple models & save comparison
│   ├── tune.py                       # Hyperparameter & threshold tuning for top models
│   ├── evaluate.py                   # Confusion matrices, ROC/PR curves, feature importance
│   └── predict.py                    # Load saved pipeline & score new flow data
├── models/
│   └── best_anomaly_pipeline.joblib  # Saved end-to-end preprocessing + model pipeline
├── reports/
│   ├── model_comparison.csv          # Metrics table across all tested algorithms
│   └── figures/                      # Saved plots (class balance, ROC/PR curves, confusion matrices)
├── .gitignore
├── plan.md                           # Detailed project & learning plan
├── README.md
└── requirements.txt
```

## Getting Started

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Explore the notebooks

Launch Jupyter and open `notebooks/eda.ipynb`:

```bash
jupyter notebook
```

## Planned Models & Evaluation

We will compare multiple algorithm families using **Stratified 5-Fold Cross-Validation** on an 80/20 stratified train/test split (starting with a stratified sample for fast model comparison):

- **Supervised:** Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting / XGBoost, LinearSVC / RBF-SVM, K-Nearest Neighbors
- **Unsupervised (comparison):** Isolation Forest

Because network attack traffic is imbalanced, models are evaluated primarily on **Precision, Recall, F1-score (for anomaly class `1`), PR-AUC, ROC-AUC, and Confusion Matrices** rather than raw accuracy.

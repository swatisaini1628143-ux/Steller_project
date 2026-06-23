# Stellar Classification with Machine Learning

A multi-class supervised machine learning classifier that distinguishes **Stars**, **Galaxies**, and **Quasars (QSO)** using photometric and spectroscopic data from the SDSS DR18 catalogue.

## Project Overview

The Sloan Digital Sky Survey has catalogued over 17 million astronomical objects. Manual spectral classification of these objects is impractical at scale. This project trains an automated ML pipeline to classify celestial objects based on measurable physical quantities — ugriz photometric bands, redshift, and sky coordinates.

## Dataset

**Source:** [SDSS DR18 Stellar Classification Dataset (Kaggle)](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17)

- 100,000 rows, 18 columns
- 3 target classes: `GALAXY` (59,445), `STAR` (21,594), `QSO` (18,961)
- No missing values

## Setup Instructions

1. Clone/download this repository.
2. Download `star_classification.csv` from the Kaggle link above and place it in the project root folder.
3. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost
   ```
4. Open and run `Steller_Project.ipynb` in Jupyter Notebook (Kernel → Restart & Run All).

## Methodology

1. **Exploratory Data Analysis** — class distribution, missing value check, correlation heatmap, feature distributions by class (ugriz bands and redshift).
2. **Data Cleaning** — dropped non-physical identifier columns (`obj_ID`, `run_ID`, `rerun_ID`, `cam_col`, `field_ID`, `spec_obj_ID`, `fiber_ID`, `MJD`, `plate`) that carry no predictive signal.
3. **Train/Test Split** — 80/20 stratified split to preserve class balance.
4. **Dimensionality Reduction** — PCA on photometric features (u, g, r, i, z, redshift) for visualization, explaining ~90% combined variance in the first 2 components.
5. **Model Training** — Random Forest Classifier, tuned via `GridSearchCV` (3-fold CV) over `n_estimators` and `max_depth`. An XGBoost model was also trained for comparison.
6. **Evaluation** — accuracy, confusion matrix, per-class precision/recall/F1, feature importance, and multi-class ROC-AUC curves (One-vs-Rest).

## Results

| Metric | Score |
|---|---|
| Overall Accuracy | **97.95%** |
| Macro F1 Score | **0.98** |
| GALAXY Recall | 0.99 |
| QSO Recall | 0.93 |
| STAR Recall | 1.00 |
| XGBoost Accuracy (comparison) | 97.8% |

All target metrics (Accuracy >= 93%, Recall >= 0.90 per class, Macro F1 >= 0.92) were met.

### Top 5 Discriminating Features

| Rank | Feature | Importance |
|---|---|---|
| 1 | redshift | 0.634 |
| 2 | z (band) | 0.084 |
| 3 | g (band) | 0.071 |
| 4 | i (band) | 0.070 |
| 5 | u (band) | 0.068 |

**Interpretation:** Redshift dominates as the single most discriminating feature — this aligns with physical expectation, since quasars are systematically observed at much higher redshifts than galaxies and stars, while stars (being within our own galaxy) have near-zero redshift. The photometric color bands (z, g, i, u) provide secondary discriminating power by capturing differences in spectral energy distribution between object types.

The model shows slightly lower recall for QSO (0.93) compared to GALAXY and STAR, reflecting some genuine overlap in photometric properties between quasars and galaxies at certain redshift ranges.

## Tech Stack

- Python, Pandas, NumPy
- Scikit-learn (RandomForestClassifier, GridSearchCV, PCA, StandardScaler)
- XGBoost
- Matplotlib, Seaborn

## Repository Structure

```
.
├── Steller_Project.ipynb     # Main analysis notebook
├── star_classification.csv   # Dataset (download separately, see Setup)
└── README.md
```

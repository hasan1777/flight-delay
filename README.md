# ✈️ Flight Delay Prediction & Risk Analysis
Benha University – Faculty of Computers & AI – Data Science group project.

NYC flights 2013 (JFK / LGA / EWR). The system predicts, **at departure time**:
1. **Regression** – arrival delay in minutes (`arr_delay`).
2. **Classification** – is the flight delayed ≥ 15 min (`is_delayed`) + probability.
3. **Clustering** – the flight's cluster (K-Means++, k = 6) with a readable profile.

Everything is shown in a Streamlit app that loads the saved pipelines from `models/` (**no retraining**).

## 1. Quick start (run the app)
Requires **Python 3.12** (the pinned numpy/pandas need 3.12+).
```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py             # opens http://localhost:8501
```
Trained models (`models/*.joblib`) and result tables (`results/`) are already included, so nothing has to be trained first.

## 2. Docker
```bash
docker build -t flight-delay .
docker run -p 8501:8501 flight-delay      # open http://localhost:8501
```

## 3. Data
`pip install nycflights13` (already in `requirements.txt`; original source: US Bureau of Transportation Statistics, 2013).
`common.py` merges flights + weather + planes, drops the 9,430 cancelled flights (327,346 rows remain, ≈ 24.5 % delayed)
and gives everybody the same split `dev, test = get_split()` (80/20, seed 42). The raw data is **not** stored in the repo.
Leakage columns (`arr_time`, `air_time`, `arr_delay`, …) are listed in `LEAK_COLS` and never used as features.

## 4. Re-running the analysis (optional)
```bash
pip install -r requirements-dev.txt
jupyter notebook
```
Run from the repo root, in this order (all notebooks import `common.py` from the root):

| Step | File | What it does | Approx. time |
|---|---|---|---|
| 1 | `01_preprocessing.ipynb` | Audit, E01 missing values, E02 outliers, imbalance, final pipeline (`models/preprocessor.joblib`) | ~1 min |
| 2 | `02_eda.ipynb` | 10 questions, 8 plot types, insights → `figures/`, `insights.md` | few min |
| 3 | `03_features_scaling_pca.ipynb` | Feature engineering, E03 scaling, E04 features, E05 PCA | few min |
| 4 | `04_regression.ipynb` | Linear / Tree / AdaBoost regressors, E06, E07 → `models/reg_*.joblib` | **> 5 min** |
| 5 | `05_classification.ipynb` | Logistic / Tree / AdaBoost classifiers, E06, E07, threshold → `models/clf_*.joblib` | **long** |
| 6 | `06_kmeans.ipynb` | k selection, E08 (random vs K-Means++), profiles → `models/kmeans.joblib`, `results/FINAL_K.txt` | few min |
| 7 | `07_hierarchical_xai.ipynb` | Hierarchical clustering, E09, SHAP (uses k from `results/FINAL_K.txt`) | seconds |
| 8 | `python scripts/make_app_results.py` | Builds the 3 small CSVs the app reads (`regression_results`, `classification_results`, `threshold_scores`) | ~40 s |

`python scripts/build_report.py` rebuilds `report/Technical_Report.pdf` (draft with the real numbers; fill the TO DO items: names, screenshots, GitHub link; needs `pip install reportlab pillow`).

`08_09_app_validation.ipynb` documents the app, validation and tests (it only builds placeholder models if `models/` is empty).
Detailed experiment tables of every member are in `results/experiments/`.

## 5. Input validation (`validation.py`)
`df_clean, warnings, errors = validate_and_prepare(df)` runs before every prediction (form or CSV):
missing columns are added as NaN + warning, columns are re-ordered, missing values are imputed with a message, unseen categories give a warning,
invalid values (distance ≤ 0, hour ∉ 0-23, month ∉ 1-12, text in numeric columns) give an error with column + row, extreme values give a warning,
empty / non-CSV / wrong-encoding files give a clear message. No stack trace is ever shown. Test files: `data/sample_inputs/`; results: `Test_Cases.md`.
Unit tests: `pytest tests -q`.

## 6. App pages
Overview · Data Exploration · Predict (Manual) · Batch Prediction (CSV in, CSV out) · Model Comparison · Clustering View · Dynamic Threshold · Explain (SHAP).

## 7. Folder structure
```
common.py  preprocess.py  features.py  eda_plots.py  threshold_helper.py  validation.py
01_…08_09 notebooks + 07_hierarchical_xai.ipynb
app/               Streamlit app (app.py, pages/, utils.py)
models/            saved sklearn Pipelines (*.joblib)
results/           tables used by the app + results/experiments/ (all detailed experiment tables)
figures/           EDA, clustering and SHAP figures
data/sample_inputs/  test CSVs      tests/  scripts/  report/Technical_Report.pdf
requirements.txt  requirements-dev.txt  Dockerfile  Test_Cases.md
```

## 8. Known limitations
- Predictions at departure time rely heavily on `dep_delay` (known at takeoff). Without it the models are much weaker (see `results/experiments/classification_experiments.csv`, rows "without dep_delay").
- Data is only NYC 2013, so results do not transfer to other airports/years.
- Clusters are weakly separated (silhouette ≈ 0.12); they are descriptive profiles, not sharp groups.
- Hierarchical clustering has no `predict`, so it is shown (dendrogram + profiles) but not used for new records. Single/average/complete linkage chain the data, so Ward is used.

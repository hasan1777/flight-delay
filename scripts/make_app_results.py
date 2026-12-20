"""scripts/make_app_results.py
Builds the 3 small files the Streamlit app reads from results/, from the members' detailed result files:
  results/regression_results.csv      <- results/experiments/regression_experiments.csv  ("Final comparison", 5-fold CV metrics)
  results/classification_results.csv  <- results/experiments/classification_experiments.csv (tuned, with dep_delay, threshold 0.5, TEST)
  results/threshold_scores.csv        <- out-of-fold probabilities (5-fold CV on a dev sample) of the saved best classifier.
                                         This is a validation set; the test set is NOT used here.
Run from the repo root:  python scripts/make_app_results.py
"""
import os, sys
sys.path.insert(0, os.getcwd())
import joblib, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from common import FEATURES, SEED, get_split, get_sample

R = "results"
reg = pd.read_csv(f"{R}/experiments/regression_experiments.csv")
reg = reg[reg["experiment"] == "Final comparison"]
reg_map = {"Linear Regression": "reg_linear", "Decision Tree": "reg_tree", "AdaBoost": "reg_adaboost"}
out = pd.DataFrame({"model": reg["model"].map(reg_map), "MAE": reg["cv_MAE_mean"], "RMSE": reg["cv_RMSE_mean"],
                    "R2": reg["cv_R2_mean"], "evaluated_on": "5-fold CV (dev)"}).round(4)
out.to_csv(f"{R}/regression_results.csv", index=False)

clf = pd.read_csv(f"{R}/experiments/classification_experiments.csv")
clf = clf[(clf["version"] == "tuned") & (clf["features"] == "with dep_delay") & (clf["threshold"] == 0.5)]
clf_map = {"LogReg": "clf_logreg", "Tree": "clf_tree", "AdaBoost": "clf_adaboost"}
out = pd.DataFrame({"model": clf["model"].map(clf_map), "Accuracy": clf["accuracy"], "Precision": clf["precision"],
                    "Recall": clf["recall"], "F1": clf["f1"], "Specificity": clf["specificity"],
                    "ROC_AUC": clf["roc_auc"], "evaluated_on": "test (final)"}).round(4)
out.to_csv(f"{R}/classification_results.csv", index=False)

dev, _ = get_split()
S = get_sample(dev, 30000)
model = clone(joblib.load("models/clf_adaboost.joblib"))
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
proba = cross_val_predict(model, S[FEATURES], S["is_delayed"], cv=cv, method="predict_proba")[:, 1]
pd.DataFrame({"y_true": S["is_delayed"].values, "proba": proba}).to_csv(f"{R}/threshold_scores.csv", index=False)
print("done:", os.listdir(R))

"""threshold_helper.py - دوال الـ Dynamic Threshold (للعضو 7: Streamlit slider).
الاستخدام:
    import joblib; from threshold_helper import evaluate_at_threshold, threshold_table
    model = joblib.load("models/clf_adaboost.joblib")
    res = evaluate_at_threshold(model, X, y, t=0.3)
"""
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix


def evaluate_proba(y, proba, t=0.5):
    y = np.asarray(y); pred = (np.asarray(proba) >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    div = lambda a, b: float(a / b) if b else 0.0
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    return {"threshold": float(t), "precision": precision, "recall": recall,
            "f1": div(2 * precision * recall, precision + recall),
            "specificity": div(tn, tn + fp), "accuracy": div(tp + tn, len(y)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "confusion_matrix": np.array([[tn, fp], [fn, tp]])}


def evaluate_at_threshold(model, X, y, t=0.5):
    """model: Pipeline فيه predict_proba | X: DataFrame | y: التارجت الحقيقي | t: الـ threshold."""
    return evaluate_proba(y, model.predict_proba(X)[:, 1], t)


def threshold_table_from_proba(y, proba, thresholds=None):
    thresholds = np.round(np.arange(0.1, 0.91, 0.1), 2) if thresholds is None else thresholds
    rows = [{k: v for k, v in evaluate_proba(y, proba, t).items() if k != "confusion_matrix"} for t in thresholds]
    return pd.DataFrame(rows)


def threshold_table(model, X, y, thresholds=None):
    return threshold_table_from_proba(y, model.predict_proba(X)[:, 1], thresholds)

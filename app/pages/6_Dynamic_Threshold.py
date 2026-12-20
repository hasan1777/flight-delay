import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import utils
from utils import DEFAULT_THRESHOLD, placeholder_banner, read_results, selected

st.set_page_config(page_title="Dynamic Threshold", page_icon="🎚️", layout="wide")
st.title("🎚️ Dynamic Threshold")
placeholder_banner()
st.caption("Move the slider: a flight is predicted *Delayed* when P(delay) ≥ threshold. "
           "Scores come from `results/threshold_scores.csv` (columns `y_true`, `proba`) – a hold-out set, not the test set.")

sc = read_results("threshold_scores.csv")
if sc is None:
    st.warning("`results/threshold_scores.csv` not found.")
    st.stop()

y, p = sc["y_true"].to_numpy(), sc["proba"].to_numpy()
thr = st.slider("Threshold", 0.05, 0.95, float(st.session_state.get("clf_threshold", DEFAULT_THRESHOLD)), 0.01)
st.session_state["clf_threshold"] = thr  # بتتستخدم في صفحات التوقع

pred = p >= thr
tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
prec = tp / (tp + fp) if tp + fp else 0.0
rec = tp / (tp + fn) if tp + fn else 0.0
f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

k = st.columns(4)
k[0].metric("Precision", f"{prec:.3f}")
k[1].metric("Recall", f"{rec:.3f}")
k[2].metric("F1", f"{f1:.3f}")
k[3].metric("Accuracy", f"{(tp + tn) / len(y):.3f}")

a, b = st.columns(2)
cm = np.array([[tn, fp], [fn, tp]])
fig = px.imshow(cm, text_auto=True, x=["Pred On time", "Pred Delayed"], y=["Actual On time", "Actual Delayed"],
                color_continuous_scale="Blues", title="Confusion matrix")
a.plotly_chart(fig, width="stretch")

grid = np.linspace(0.05, 0.95, 91)
P, R = [], []
for t in grid:
    pr = p >= t
    tp_ = ((pr == 1) & (y == 1)).sum()
    P.append(tp_ / max(pr.sum(), 1))
    R.append(tp_ / max((y == 1).sum(), 1))
f = go.Figure()
f.add_scatter(x=grid, y=P, name="Precision")
f.add_scatter(x=grid, y=R, name="Recall")
f.add_vline(x=thr, line_dash="dash")
f.update_layout(title="Precision / Recall vs threshold", xaxis_title="threshold")
b.plotly_chart(f, width="stretch")
st.info("Lower threshold → catches more delays (higher recall) but more false alarms (lower precision).")

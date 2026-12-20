import streamlit as st

import utils
from utils import (SAMPLE_DIR, get_threshold, placeholder_banner, predict_all, read_csv_safely, selected, show_messages,
                   validate_and_prepare)

st.set_page_config(page_title="Batch Prediction", page_icon="📦", layout="wide")
st.title("📦 Batch Prediction")
placeholder_banner()
reg_name, clf_name, thr = selected("reg"), selected("clf"), get_threshold()
st.caption(f"Models: **{reg_name}** · **{clf_name}** · threshold **{thr:.2f}**")

samples = sorted(p.name for p in SAMPLE_DIR.glob("*.csv")) if SAMPLE_DIR.exists() else []
c1, c2 = st.columns([2, 1])
up = c1.file_uploader("Upload a CSV of flights", type=None)
demo = c2.selectbox("…or try a sample file", ["—"] + samples)
if (SAMPLE_DIR / "valid.csv").exists():
    c2.download_button("Download CSV template (valid.csv)", (SAMPLE_DIR / "valid.csv").read_bytes(),
                       file_name="flights_template.csv", mime="text/csv")

source = up if up is not None else (SAMPLE_DIR / demo if demo != "—" else None)
if source is None:
    st.info("Upload a CSV with the feature columns (any column order; missing columns are filled automatically).")
    st.stop()

raw, read_errs = read_csv_safely(source)
if read_errs:
    show_messages([], read_errs)
    st.stop()

st.write(f"Read **{len(raw):,}** rows × **{raw.shape[1]}** columns.")
df_clean, warns, errs = validate_and_prepare(raw)
if not show_messages(warns, errs):
    st.stop()

res = predict_all(df_clean, reg_name, clf_name, thr)
if res is None:
    st.stop()
out = df_clean.join(res)
k1, k2, k3 = st.columns(3)
k1.metric("Flights", f"{len(out):,}")
k2.metric("Predicted delayed", f"{(out['predicted_class'] == 'Delayed').mean():.1%}")
k3.metric("Mean predicted delay", f"{out['predicted_arr_delay_min'].mean():.1f} min")
front = ["predicted_arr_delay_min", "delay_probability", "predicted_class", "cluster"]
st.dataframe(out[front + [c for c in out.columns if c not in front]], width="stretch")
st.download_button("⬇️ Download CSV", out.to_csv(index=False).encode("utf-8"), file_name="predictions.csv", mime="text/csv",
                   type="primary")

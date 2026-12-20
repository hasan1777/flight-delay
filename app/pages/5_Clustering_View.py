import pandas as pd
import plotly.express as px
import streamlit as st

import utils
from utils import CLUSTER_MODEL, FEATURES, RESULTS_DIR, dev_sample, placeholder_banner, read_results, safe_model

st.set_page_config(page_title="Clustering View", page_icon="🧩", layout="wide")
st.title("🧩 Clustering View")
placeholder_banner()

prof = read_results("cluster_profiles.csv")
st.subheader("Cluster profiles")
if prof is None:
    st.warning("`results/cluster_profiles.csv` not found.")
else:
    st.dataframe(prof, width="stretch")

st.subheader("Scatter")
km = safe_model(CLUSTER_MODEL)
if km is not None:
    s = dev_sample(60000).sample(4000, random_state=7).reset_index(drop=True)
    s["cluster"] = km.predict(s[FEATURES]).astype(str)
    cols = ["distance", "dep_delay", "sched_dep_time", "month", "temp", "wind_speed", "seats", "plane_age"]
    a, b = st.columns(2)
    x = a.selectbox("x", cols, index=0)
    y = b.selectbox("y", cols, index=1)
    st.plotly_chart(px.scatter(s, x=x, y=y, color="cluster", opacity=0.55, title="4,000 dev flights coloured by cluster"),
                    width="stretch")
    g = s.groupby("cluster")["is_delayed"].mean().reset_index()
    st.plotly_chart(px.bar(g, x="cluster", y="is_delayed", title="Delay rate per cluster (analysed after clustering)"),
                    width="stretch")

st.subheader("Dendrogram (hierarchical clustering)")
img = next((p for p in [RESULTS_DIR / "dendrogram.png", RESULTS_DIR / "dendrogram.jpg"] if p.exists()), None)
if img:
    st.image(str(img), width="stretch")
else:
    st.info("Add the dendrogram image from member 7 as `results/dendrogram.png`.")

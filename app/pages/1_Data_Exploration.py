import plotly.express as px
import streamlit as st

import utils
from utils import FEATURES, NUM_FEATURES, dev_sample, placeholder_banner

st.set_page_config(page_title="Data Exploration", page_icon="📊", layout="wide")
st.title("📊 Data Exploration")
st.caption("Computed on a 60,000-flight sample of the **dev** split only (the test split is never touched).")
placeholder_banner()

df = dev_sample(60000)

c1, c2, c3 = st.columns(3)
c1.metric("Rows (sample)", f"{len(df):,}")
c2.metric("Delay rate (arr_delay ≥ 15)", f"{df['is_delayed'].mean():.1%}")
c3.metric("Mean arr_delay (min)", f"{df['arr_delay'].mean():.1f}")

tab1, tab2, tab3 = st.tabs(["Statistics", "Delay patterns", "Missing values"])

with tab1:
    st.subheader("Numeric features")
    st.dataframe(df[NUM_FEATURES].describe().T.round(2), width="stretch")
    st.subheader("Target: arr_delay")
    lo, hi = st.slider("Display range (min)", -100, 600, (-60, 180))
    fig = px.histogram(df[(df["arr_delay"] >= lo) & (df["arr_delay"] <= hi)], x="arr_delay", nbins=80,
                       title="Distribution of arr_delay (minutes)")
    fig.add_vline(x=15, line_dash="dash", annotation_text="delayed ≥ 15")
    st.plotly_chart(fig, width="stretch")

with tab2:
    by = st.selectbox("Delay rate by", ["carrier", "origin", "hour", "month", "plane_type"])
    g = df.groupby(by, dropna=False)["is_delayed"].agg(["mean", "size"]).reset_index()
    g[by] = g[by].astype(str)
    fig = px.bar(g, x=by, y="mean", hover_data=["size"], labels={"mean": "delay rate"}, title=f"Delay rate by {by}")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
    x = st.selectbox("Scatter: dep_delay vs", ["distance", "hour", "temp", "wind_speed", "visib"])
    st.plotly_chart(px.scatter(df.sample(4000, random_state=1), x=x, y="arr_delay", opacity=0.35,
                               title=f"arr_delay vs {x} (4,000 flights)"), width="stretch")

with tab3:
    miss = df[FEATURES].isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0].rename("missing share").reset_index().rename(columns={"index": "feature"})
    st.caption("Real missing values (weather / plane info) – handled by the imputer inside the pipeline.")
    fig = px.bar(miss, x="feature", y="missing share")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

"""eda_plots.py - دوال رسومات الـ EDA (العضو 2).
كل دالة بتاخد df (ناتج load_supervised() أو dev) وبترجع plotly fig.
العضو 8 يستخدمها في Streamlit:   st.plotly_chart(plot_delay_by_month(dev))
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from common import SEED, THRESHOLD_MIN, NUM_FEATURES, FEATURES

TEMPLATE = "plotly_white"
RED, BLUE, GREEN = "#C44E52", "#4C72B0", "#55A868"


def _sample(df, n):
    """عيّنة ثابتة (نفس الـ SEED) للرسومات التقيلة (scatter/box) عشان الملف مايبقاش ضخم."""
    return df.sample(n=min(n, len(df)), random_state=SEED)


# ---------- Q1: أكتر الشهور تأخيرًا (area) ----------
def plot_delay_by_month(df):
    g = df.groupby("month").agg(delay_rate=("is_delayed", "mean"),
                                avg_arr_delay=("arr_delay", "mean")).reset_index()
    g["delay_rate"] *= 100
    fig = px.area(g, x="month", y="delay_rate", markers=True, template=TEMPLATE,
                  title="Q1 - Delay rate by month (2013)",
                  labels={"month": "Month (1-12)", "delay_rate": "Delayed flights (%)"},
                  hover_data={"avg_arr_delay": ":.1f"})
    fig.update_xaxes(dtick=1)
    fig.add_hline(y=df["is_delayed"].mean() * 100, line_dash="dash", line_color="gray",
                  annotation_text="overall average")
    return fig


# ---------- Q2: أسوأ ساعة في اليوم (line) ----------
def plot_delay_by_hour(df):
    g = df.groupby("hour").agg(delay_rate=("is_delayed", "mean"),
                               avg_arr_delay=("arr_delay", "mean"), flights=("is_delayed", "size")).reset_index()
    g = g[g["flights"] >= 100]
    g["delay_rate"] *= 100
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=g["hour"], y=g["delay_rate"], mode="lines+markers",
                             name="Delayed flights (%)", line_color=RED), secondary_y=False)
    fig.add_trace(go.Scatter(x=g["hour"], y=g["avg_arr_delay"], mode="lines+markers",
                             name="Avg arrival delay (min)", line_color=BLUE, line_dash="dot"),
                  secondary_y=True)
    fig.update_layout(template=TEMPLATE, title="Q2 - Delay by scheduled departure hour")
    fig.update_xaxes(title_text="Scheduled departure hour (0-23)", dtick=1)
    fig.update_yaxes(title_text="Delayed flights (%)", secondary_y=False)
    fig.update_yaxes(title_text="Avg arrival delay (minutes)", secondary_y=True)
    return fig


# ---------- Q3: أكتر شركة طيران تأخيرًا (bar) ----------
def plot_delay_by_carrier(df):
    g = df.groupby("carrier").agg(delay_rate=("is_delayed", "mean"),
                                  flights=("is_delayed", "size")).reset_index()
    g["delay_rate"] *= 100
    g = g.sort_values("delay_rate", ascending=False)
    fig = px.bar(g, x="carrier", y="delay_rate", text="delay_rate", template=TEMPLATE,
                 color="delay_rate", color_continuous_scale="Reds", hover_data=["flights"],
                 title="Q3 - Delay rate by airline (carrier)",
                 labels={"carrier": "Airline code", "delay_rate": "Delayed flights (%)"})
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(coloraxis_showscale=False)
    return fig


# ---------- Q4: أسوأ مطار إقلاع (box) ----------
def plot_delay_by_origin(df, n=30000):
    s = _sample(df, n)
    fig = px.box(s, x="origin", y="arr_delay", color="origin", template=TEMPLATE, points=False,
                 title="Q4 - Arrival delay distribution by origin airport",
                 labels={"origin": "Origin airport", "arr_delay": "Arrival delay (minutes)"})
    fig.update_yaxes(range=[-80, 150])  # zoom - الـ outliers موجودة بس برا الإطار
    rates = df.groupby("origin")["is_delayed"].mean() * 100
    for ap, r in rates.items():
        fig.add_annotation(x=ap, y=140, text=f"{r:.1f}% delayed", showarrow=False)
    fig.update_layout(showlegend=False)
    return fig


# ---------- Q5: المسافة والتأخير (scatter) ----------
def plot_distance_vs_delay(df, n=8000):
    s = _sample(df, n)
    fig = px.scatter(s, x="distance", y="arr_delay", opacity=0.25, template=TEMPLATE,
                     title="Q5 - Distance vs arrival delay (sample of 8,000 flights)",
                     labels={"distance": "Distance (miles)", "arr_delay": "Arrival delay (minutes)"})
    # خط متوسط لكل شريحة مسافة عشان الاتجاه يبان
    b = pd.cut(df["distance"], bins=[0, 300, 600, 900, 1200, 1500, 2000, 2600, 5000])
    m = df.groupby(b, observed=True).agg(x=("distance", "mean"), y=("arr_delay", "mean"))
    fig.add_trace(go.Scatter(x=m["x"], y=m["y"], mode="lines+markers", name="Mean per distance band",
                             line=dict(color=RED, width=3)))
    fig.update_yaxes(range=[-80, 250])
    return fig


# ---------- Q6: تأخير الإقلاع -> تأخير الوصول (scatter) ----------
def plot_dep_vs_arr(df, n=8000):
    s = _sample(df, n)
    fig = px.scatter(s, x="dep_delay", y="arr_delay", color=s["is_delayed"].map({0: "On time", 1: "Delayed"}),
                     opacity=0.35, template=TEMPLATE, color_discrete_map={"On time": GREEN, "Delayed": RED},
                     title="Q6 - Departure delay vs arrival delay (sample of 8,000 flights)",
                     labels={"dep_delay": "Departure delay (minutes)", "arr_delay": "Arrival delay (minutes)",
                             "color": "Status"})
    fig.add_trace(go.Scatter(x=[-30, 300], y=[-30, 300], mode="lines", name="y = x",
                             line=dict(color="black", dash="dash")))
    fig.update_xaxes(range=[-30, 300]); fig.update_yaxes(range=[-80, 300])
    return fig


# ---------- Q7: الطقس (box) ----------
def weather_groups(df):
    """تقسيم الطقس لفئات مفهومة (بتستخدم في الرسمة وفي حساب الإجابة)."""
    out = pd.DataFrame(index=df.index)
    out["visibility"] = pd.cut(df["visib"], [-0.1, 1, 5, 9.99, 10],
                               labels=["<=1 mi", "1-5 mi", "5-10 mi", "10 mi (clear)"])
    out["precipitation"] = pd.cut(df["precip"], [-0.01, 0, 0.1, 10],
                                  labels=["no rain", "light (<=0.1 in)", "heavy (>0.1 in)"])
    out["wind"] = pd.cut(df["wind_speed"], [-0.1, 10, 20, 50],
                         labels=["calm (<=10 mph)", "10-20 mph", ">20 mph"])
    return out


def plot_weather_effect(df, n=20000):
    s = _sample(df, n)
    wg = weather_groups(s)
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True,
                        subplot_titles=["Visibility (miles)", "Precipitation (inches)", "Wind speed (mph)"])
    for i, col in enumerate(["visibility", "precipitation", "wind"], start=1):
        for cat in wg[col].cat.categories:
            y = s.loc[wg[col] == cat, "arr_delay"]
            fig.add_trace(go.Box(y=y, name=str(cat), boxpoints=False, showlegend=False,
                                 marker_color=BLUE), row=1, col=i)
    fig.update_yaxes(range=[-70, 150], title_text="Arrival delay (minutes)", row=1, col=1)
    fig.update_layout(template=TEMPLATE, title="Q7 - Does weather affect arrival delay?")
    return fig


# ---------- Q8: عمر الطيارة (bar) ----------
def plot_plane_age(df):
    b = pd.cut(df["plane_age"], [-1, 5, 10, 15, 20, 60], labels=["0-5", "6-10", "11-15", "16-20", "20+"])
    g = df.groupby(b, observed=True).agg(delay_rate=("is_delayed", "mean"),
                                         flights=("is_delayed", "size")).reset_index()
    g["delay_rate"] *= 100
    fig = px.bar(g, x="plane_age", y="delay_rate", text="delay_rate", hover_data=["flights"],
                 template=TEMPLATE, title="Q8 - Delay rate by plane age (planes with known age)",
                 labels={"plane_age": "Plane age (years)", "delay_rate": "Delayed flights (%)"})
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", marker_color=BLUE)
    return fig


# ---------- Q9: توزيع التأخير (histogram + pie) ----------
def plot_delay_histogram(df, n=30000):
    s = _sample(df, n)
    fig = px.histogram(s, x=s["arr_delay"].clip(-80, 240), nbins=80, template=TEMPLATE,
                       title="Q9a - Distribution of arrival delay (clipped to -80..240 for display)",
                       labels={"x": "Arrival delay (minutes)", "count": "Number of flights"})
    fig.add_vline(x=THRESHOLD_MIN, line_dash="dash", line_color=RED, annotation_text="15-min threshold")
    fig.update_yaxes(title_text="Number of flights (sample of 30,000)")
    return fig


def plot_delay_pie(df):
    c = df["is_delayed"].map({0: "On time (< 15 min)", 1: "Delayed (>= 15 min)"}).value_counts()
    fig = px.pie(values=c.values, names=c.index, hole=0.35, template=TEMPLATE,
                 color=c.index, color_discrete_map={"On time (< 15 min)": GREEN, "Delayed (>= 15 min)": RED},
                 title="Q9b - Share of delayed vs on-time flights")
    fig.update_traces(textinfo="percent+label")
    return fig


# ---------- Q10: أكتر 15 وجهة تأخيرًا (bubble) ----------
def plot_top_destinations(df, top=15, min_flights=500):
    g = df.groupby("dest").agg(delay_rate=("is_delayed", "mean"), flights=("is_delayed", "size"),
                               avg_arr_delay=("arr_delay", "mean"), distance=("distance", "mean")).reset_index()
    g = g[g["flights"] >= min_flights].nlargest(top, "delay_rate")
    g["delay_rate"] *= 100
    fig = px.scatter(g, x="distance", y="delay_rate", size="flights", color="avg_arr_delay", text="dest",
                     size_max=50, template=TEMPLATE, color_continuous_scale="Reds",
                     title=f"Q10 - Top {top} destinations by delay rate (bubble size = number of flights)",
                     labels={"distance": "Distance from NYC (miles)", "delay_rate": "Delayed flights (%)",
                             "avg_arr_delay": "Avg delay (min)", "flights": "Flights"})
    fig.update_traces(textposition="top center")
    return fig


# ---------- Correlation heatmap ----------
def plot_correlation_heatmap(df):
    cols = NUM_FEATURES + ["is_delayed"]
    corr = df[cols].corr().round(2)
    fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    aspect="auto", template=TEMPLATE,
                    title="Correlation heatmap - numeric features (+ is_delayed)")
    fig.update_traces(textfont_size=8)
    fig.update_layout(height=750)
    return fig


# ---------- قبل/بعد الـ preprocessing ----------
def clip_bounds(series, q=(0.01, 0.99)):
    return series.quantile(q[0]), series.quantile(q[1])


def plot_before_after_clip(df, col="dep_delay", n=30000):
    s = _sample(df, n)[col].dropna()
    lo, hi = clip_bounds(df[col])
    fig = make_subplots(rows=1, cols=2, subplot_titles=[f"Before: raw {col}",
                                                        f"After: clipped to [{lo:.0f}, {hi:.0f}] (1%-99%)"])
    fig.add_trace(go.Histogram(x=s, nbinsx=80, marker_color=RED, showlegend=False), row=1, col=1)
    fig.add_trace(go.Histogram(x=s.clip(lo, hi), nbinsx=80, marker_color=GREEN, showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text=f"{col} (minutes)")
    fig.update_yaxes(title_text="Number of flights (sample)", col=1)
    fig.update_layout(template=TEMPLATE, title=f"Before / after outlier clipping - {col}")
    return fig


def plot_missing_before_after(df, df_after):
    before = df[FEATURES].isna().mean() * 100
    before = before[before > 0].sort_values(ascending=False)
    after = df_after[before.index].isna().mean() * 100
    t = pd.DataFrame({"feature": before.index, "Before imputation": before.values,
                      "After imputation": after.values}).melt("feature", var_name="stage", value_name="missing")
    fig = px.bar(t, x="feature", y="missing", color="stage", barmode="group", template=TEMPLATE,
                 color_discrete_map={"Before imputation": RED, "After imputation": GREEN},
                 title="Missing values before / after imputation",
                 labels={"feature": "Feature", "missing": "Missing values (%)", "stage": ""})
    return fig


# فهرس لكل الدوال (يسهّل على العضو 8 عمل tab واحد بـ selectbox)
ALL_PLOTS = {
    "Q1 Month (area)": plot_delay_by_month,
    "Q2 Hour (line)": plot_delay_by_hour,
    "Q3 Carrier (bar)": plot_delay_by_carrier,
    "Q4 Origin (box)": plot_delay_by_origin,
    "Q5 Distance (scatter)": plot_distance_vs_delay,
    "Q6 Dep vs Arr (scatter)": plot_dep_vs_arr,
    "Q7 Weather (box)": plot_weather_effect,
    "Q8 Plane age (bar)": plot_plane_age,
    "Q9a Delay histogram": plot_delay_histogram,
    "Q9b Delayed share (pie)": plot_delay_pie,
    "Q10 Destinations (bubble)": plot_top_destinations,
    "Correlation heatmap": plot_correlation_heatmap,
    "Before/after clip": plot_before_after_clip,
}

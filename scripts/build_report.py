"""Builds report/Technical_Report.pdf from the real result files. Run from repo root: python scripts/build_report.py
(needs: pip install reportlab pandas)"""
import os, json
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image, KeepTogether)

R = "results"; E = f"{R}/experiments"; F = "figures"
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceBefore=6, spaceAfter=6, textColor=colors.HexColor("#1F3A5F"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=3, textColor=colors.HexColor("#1F3A5F"))
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.5, leading=13)
SM = ParagraphStyle("SM", parent=B, fontSize=8, leading=10, textColor=colors.HexColor("#444444"))
CELL = ParagraphStyle("CELL", parent=B, fontSize=7.5, leading=9)
CTR = ParagraphStyle("CTR", parent=B, alignment=1)
story = []
P = lambda t, s=B: story.append(Paragraph(t, s))
SP = lambda h=6: story.append(Spacer(1, h))

def table(df, widths=None, fs=7.5):
    data = [[Paragraph(f"<b>{c}</b>", CELL) for c in df.columns]] + [[Paragraph(str(v), CELL) for v in row] for row in df.values.tolist()]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDE6F3")), ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    story.append(t); SP(4)

def img(path, w=15.5 * cm, caption=None):
    if not os.path.exists(path): P(f"[missing figure: {path}]", SM); return
    iw, ih = PILImage.open(path).size
    items = [Image(path, width=w, height=w * ih / iw)]
    if caption: items.append(Paragraph(caption, SM))
    story.append(KeepTogether(items)); SP(4)

# ------------------------------------------------------------------ cover
SP(30)
for t, sz in [("Benha University", 22), ("Faculty of Computers & Artificial Intelligence", 15), ("Scientific Computing Department - Fourth Year", 12), ("Course: Data Science", 12)]:
    story.append(Paragraph(f"<b>{t}</b>", ParagraphStyle("c", parent=CTR, fontSize=sz, leading=sz + 6)))
SP(30)
story.append(Paragraph("<b>Flight Delay Prediction &amp; Risk Analysis</b>", ParagraphStyle("t", parent=CTR, fontSize=24, leading=30, textColor=colors.HexColor("#1F3A5F"))))
story.append(Paragraph("An end-to-end machine learning system: from raw data to deployment", ParagraphStyle("s", parent=CTR, fontSize=12, leading=16)))
SP(26)
rows = [["Student Name", "Section", "Student Code", "Grade"]] + [["", "", "", ""] for _ in range(9)]
t = Table(rows, colWidths=[7 * cm, 2.6 * cm, 3.6 * cm, 2.4 * cm], rowHeights=[0.8 * cm] + [0.8 * cm] * 9)
t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDE6F3")), ("GRID", (0, 0), (-1, -1), 0.6, colors.black), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]))
story.append(t); SP(6)
P("Team table: fill in the names, sections and student codes of all members. Leave the Grade column empty (graded during the discussion).", SM)
story.append(PageBreak())

# ------------------------------------------------------------------ 1 problem & data
P("1. Problem definition and data", H1)
P("<b>Problem.</b> Passengers and airport operators want to know, before a flight takes off, how late it will arrive. The system predicts <b>at departure time</b>: "
  "(1) the arrival delay in minutes (regression, target <font face='Courier'>arr_delay</font>), (2) whether the flight arrives <b>15 minutes or more</b> late (classification, "
  "target <font face='Courier'>is_delayed</font>, with probability), and (3) the flight's behavioural cluster (clustering, target excluded from the inputs).")
P("<b>Intended users.</b> Travellers, airline operations staff and airport planners; a non-programmer uses the Streamlit application (Section 8).")
P("<b>Dataset.</b> <i>nycflights13</i>: all flights departing JFK, LGA and EWR in 2013 (source: US Bureau of Transportation Statistics; installed with <font face='Courier'>pip install nycflights13</font>, "
  "public data, no confidential content). The flights table has 336,776 rows and 19 columns; we merged the weather table (on origin + hour) and the planes table (on tail number), giving 32 columns before cleaning. "
  "Cancelled/diverted flights (9,430 rows, no <font face='Courier'>arr_delay</font>) are removed for supervised learning, leaving <b>327,346 flights (24.5% delayed)</b>. "
  "Split: 80% development (261,876) / 20% independent test (65,470), seed 42, stratified on the delay flag.")
P("<b>Prediction time and leakage.</b> All features must be known at take-off: schedule, route, carrier, weather at departure, aircraft information and the actual departure delay "
  "(<font face='Courier'>dep_delay</font>). <font face='Courier'>arr_time</font>, <font face='Courier'>air_time</font>, <font face='Courier'>arr_delay</font>, <font face='Courier'>tailnum</font>, <font face='Courier'>year</font> and <font face='Courier'>time_hour</font> are excluded (<font face='Courier'>LEAK_COLS</font>).")
P("<b>Limitations of the data.</b> One year and one city only; <font face='Courier'>dep_delay</font> carries most of the signal (Section 5).")

# ------------------------------------------------------------------ 2 preprocessing
P("2. Data audit and preprocessing", H1)
a = pd.read_csv(f"{R}/audit_table.csv")
am = a[a["missing_%_raw"] > 0][["column", "missing_%_raw", "possible_cause"]].rename(columns={"missing_%_raw": "missing %", "possible_cause": "possible cause"})
P("<b>Missing values.</b> Columns with missing data in the merged raw table (duplicates found: 0; <font face='Courier'>year</font> is constant and not used):")
table(am, widths=[3 * cm, 2 * cm, 12 * cm])
rt = pd.read_csv(f"{R}/results_table.csv")
P("<b>E01 / E02 / imbalance (5-fold stratified CV on a 60,000-row sample, same folds everywhere).</b>")
table(rt.rename(columns={"F1 (mean±std)": "F1 (mean±std)"}), widths=[1.6 * cm, 3.8 * cm, 5.4 * cm, 2.8 * cm, 1.2 * cm, 1.5 * cm, 1.4 * cm])
P("<b>Reading.</b> E01: keeping NaN natively (HistGradientBoosting), median imputation and median + missing-indicator are within one standard deviation of each other (F1 about 0.768), so the simplest robust choice is used. "
  "E02: extreme departure delays are real and informative (a 3-hour delay is valid), so no row is deleted; winsorizing at 1%-99% is a small, within-noise gain and is kept as an option. "
  "Class weighting (balanced) raises recall (0.676 to 0.778) but lowers precision and F1, so the threshold is tuned instead (Section 5). "
  "All transformers are fitted on the training data only inside a scikit-learn <font face='Courier'>Pipeline</font>/<font face='Courier'>ColumnTransformer</font> (<font face='Courier'>preprocess.py</font>) and reused at inference.")

# ------------------------------------------------------------------ 3 EDA
P("3. Exploratory data analysis", H1)
P("Ten analytical questions were answered with the eight required plot types (line, area, histogram, bar, pie, box, scatter, bubble; Plotly; static PNG exports shown here). Full text: <font face='Courier'>insights.md</font>, interactive versions in <font face='Courier'>figures/*.html</font>.")
ins = [("Time of day", "Delays build up during the day: 14.2% late in the morning (5-9h) vs 34.6% in the evening (17-21h)."),
       ("Season", "Worst months: December (33.6%), July (32.0%), June (31.4%); best: September (13.8%)."),
       ("Departure delay", "The strongest signal: r = 0.91 between departure and arrival delay; 80% of flights leaving 15+ min late also arrive late, vs 8.7% for on-time departures."),
       ("Weather", "Visibility of 1 mile or less: 47.9% delayed vs 22.2% in clear conditions; heavy rain: 55.5% vs 22.8%."),
       ("Carrier and airport", "Carrier alone changes the delay rate by about 16 points among large carriers (FL 34.8% vs DL 18.8%); EWR is the worst origin (26.3%), LGA the best (23.1%)."),
       ("Distance / aircraft age", "Weak effects (r = -0.06 and -0.02): long flights recover time in the air; plane age is not a driver.")]
table(pd.DataFrame(ins, columns=["Insight", "Evidence"]), widths=[3.2 * cm, 14.2 * cm])
img(f"{F}/q2_hour_line.png", 13 * cm, "Figure 1 - Delay rate by scheduled hour (line).")
img(f"{F}/q7_weather_box.png", 13 * cm, "Figure 2 - Weather vs arrival delay (box).")
img(f"{F}/before_after_clip_dep_delay.png", 14 * cm, "Figure 3 - dep_delay before/after winsorizing (preprocessing effect).")
img(f"{F}/corr_heatmap.png", 11 * cm, "Figure 4 - Correlation heatmap of numeric features.")

# ------------------------------------------------------------------ 4 features / scaling / PCA
P("4. Features, scaling and dimensionality reduction (E03-E05)", H1)
P("Engineered features (<font face='Courier'>features.py</font>): scheduled hour, day of week, weekend, holiday season, part of day, route (origin_dest), scheduled duration, bad-weather flag, speed proxy. "
  "Feature selection compared SelectKBest (F-test), mutual information and random-forest importance. Results (Logistic Regression and Linear Regression, 5-fold CV):")
E04 = pd.DataFrame([["(a) Original", "0.7594 ± 0.0060", "0.9022", "17.43 ± 0.16", "0.8427"],
                    ["(b) Original + engineered", "0.7606 ± 0.0057", "0.9051", "17.17 ± 0.17", "0.8473"],
                    ["(c1) + SelectKBest F-test k=40", "0.7591 ± 0.0036", "0.9034", "17.41 ± 0.17", "0.8431"],
                    ["(c2) + Mutual information k=40", "0.7557 ± 0.0041", "0.8997", "17.64 ± 0.12", "0.8389"],
                    ["(c3) + RF importance", "0.7603 ± 0.0040", "0.9053", "17.28 ± 0.16", "0.8454"]],
                   columns=["E04 setting", "Clf F1", "Clf AUC", "Reg RMSE (min)", "Reg R2"])
table(E04, widths=[5.6 * cm, 3 * cm, 2.2 * cm, 3.4 * cm, 2.4 * cm])
E03 = pd.DataFrame([["Logistic Regression", "none", "0.7567 ± 0.0057", "0.9022"], ["Logistic Regression", "standard", "0.7606 ± 0.0057", "0.9051"],
                    ["Logistic Regression", "min-max", "0.7163 ± 0.0029", "0.9001"], ["Decision Tree", "none / standard / min-max", "0.7388 / 0.7386 / 0.7387", "0.870"]],
                   columns=["E03 model", "Scaling", "F1", "AUC"])
table(E03, widths=[4.5 * cm, 5 * cm, 4.5 * cm, 3 * cm])
E05 = pd.DataFrame([["Logistic Regression", "without", 299, "0.7606", "0.9051"], ["Logistic Regression", "with (95% variance)", 40, "0.7592", "0.9037"],
                    ["Decision Tree", "without", 299, "0.7386", "0.8698"], ["Decision Tree", "with (95% variance)", 40, "0.7074", "0.8430"]],
                   columns=["E05 model", "PCA", "Features", "F1", "AUC"])
table(E05, widths=[4.5 * cm, 4.2 * cm, 2.4 * cm, 2.6 * cm, 2.6 * cm])
P("<b>Reading.</b> Engineered features give a small but consistent gain (regression RMSE 17.43 to 17.17 min). Scaling matters for logistic regression (standardization best; min-max hurts F1) and not for trees, "
  "which split on thresholds. PCA keeps 95% of the variance with 40 of 299 columns and costs almost nothing for logistic regression but clearly hurts the decision tree, so PCA is not used in the final models.")

# ------------------------------------------------------------------ 5 supervised models
P("5. Supervised models and evaluation (E06, E07)", H1)
P("Protocol: development data only for model selection (5-fold CV, RandomizedSearchCV on a 60,000-row sample); the independent test set is used once, for the final models. Same folds for every model; seed 42.")
rr = pd.read_csv(f"{E}/regression_experiments.csv"); fc = rr[rr.experiment == "Final comparison"]
reg = pd.DataFrame({"Model": fc["model"], "Variant": fc["variant"], "CV MAE": fc["cv_MAE_mean"].round(2), "CV RMSE": fc["cv_RMSE_mean"].round(2), "CV R2": fc["cv_R2_mean"].round(3),
                    "Train time (s)": fc["training_time_s"].round(1), "Size (KB)": (fc["model_size_bytes"] / 1024).round(1)})
P("<b>Regression (target: arrival delay, minutes).</b> Selection by cross-validation:")
table(reg, widths=[3.6 * cm, 2 * cm, 2 * cm, 2 * cm, 2 * cm, 2.6 * cm, 2.4 * cm])
w = fc[fc.selected_final == True].iloc[0]
P(f"<b>Winner: Linear Regression</b> (selected on validation). Held-out test: MAE {w['test_MAE']:.2f}, RMSE {w['test_RMSE']:.2f}, R2 {w['test_R2']:.3f} min. "
  "E06 (default vs tuned): tuning raises the decision tree from RMSE 23.70 (R2 0.709) to 18.13 (R2 0.830, depth 12, pruning) and AdaBoost from RMSE 26.70 to 18.51. "
  "E07 (single tree vs AdaBoost): the tuned tree (RMSE 18.13) is slightly better than tuned AdaBoost (18.51), and both are behind the linear model (17.43). "
  "Without <font face='Courier'>dep_delay</font> the best model falls to R2 0.098 (RMSE 41.75), which shows how dominant that feature is.")
cl = pd.read_csv(f"{E}/classification_experiments.csv")
cl2 = cl[(cl.features == "with dep_delay") & (cl.version.isin(["default", "tuned"]))]
ct = pd.DataFrame({"Model": cl2["model"], "Version": cl2["version"], "Accuracy": cl2["accuracy"].round(3), "Precision": cl2["precision"].round(3), "Recall": cl2["recall"].round(3),
                   "F1": cl2["f1"].round(3), "Specificity": cl2["specificity"].round(3), "ROC-AUC": cl2["roc_auc"].round(3), "Train (s)": cl2["train_time_s"].round(1)})
P("<b>Classification (target: delayed = arrival delay 15 min or more).</b> Final test evaluation, threshold 0.5 (binary task; metrics for the delayed class):")
table(ct, widths=[2.3 * cm, 1.8 * cm, 1.8 * cm, 1.9 * cm, 1.7 * cm, 1.4 * cm, 2.1 * cm, 1.8 * cm, 1.6 * cm])
P("<b>Reading.</b> Tuned AdaBoost is the best (AUC 0.918, F1 0.766) but needs about 125 s to train versus about 3 s for logistic regression (AUC 0.907, F1 0.762): the extra accuracy is small. "
  "The default decision tree overfits (train/validation gap; F1 0.698) and pruning fixes it (F1 0.760). E07: tuned AdaBoost beats a single tree by about +0.01 AUC. "
  "<b>Decision threshold:</b> thresholds were chosen on out-of-fold validation probabilities (not on the test); the F1-optimal thresholds (0.38-0.48) trade a little precision for higher recall (AdaBoost: F1 0.772 at 0.48). "
  "<b>Without dep_delay</b> the F1 falls to 0.22-0.39 and AUC to 0.70-0.74.")

# ------------------------------------------------------------------ 6 clustering
P("6. Clustering (E08, E09)", H1)
P("Features (target excluded): distance, scheduled departure, month, departure delay, temperature, wind, visibility, plane age, seats, carrier, origin; standardized. 30,000-row development sample for K-Means; a 3,000-row subset for hierarchical clustering (O(n<super>2</super>) memory).")
ks = pd.read_csv(f"{E}/k_selection.csv")
P("<b>Choosing k</b> (elbow + silhouette + Davies-Bouldin + Calinski-Harabasz; k was not forced to equal the number of classes): k = 6 gives the best silhouette (0.124) and a good Davies-Bouldin (1.96).")
table(ks.round(3), widths=[1.2 * cm, 3 * cm, 2.6 * cm, 3 * cm, 3.4 * cm, 2 * cm])
img(f"{F}/kmeans/elbow.png", 9 * cm, "Figure 5 - Elbow curve."); img(f"{F}/kmeans/pca_clusters.png", 11 * cm, "Figure 6 - Clusters projected on 2 PCA components.")
e8 = pd.read_csv(f"{E}/E08_random_vs_kmeanspp.csv")
P("<b>E08 - random vs K-Means++ initialization (10 runs, same k and data).</b>")
table(e8, widths=[2.4 * cm, 4 * cm, 2.4 * cm, 2.4 * cm, 3.4 * cm, 3 * cm])
P("<b>Reading.</b> On this data both initializations reach almost the same inertia (215,100 vs 214,747; the difference is far below one standard deviation); K-Means++ did <b>not</b> improve the result or the number of iterations here, "
  "so the benefit of K-Means++ is mostly insurance against bad random starts rather than a measurable gain on this dataset.")
lk = pd.read_csv(f"{E}/linkage_comparison.csv").round(3)
P("<b>Hierarchical clustering (agglomerative, k = 6).</b> Linkage comparison:")
table(lk, widths=[2 * cm, 2 * cm, 2.4 * cm, 2.6 * cm, 2.4 * cm, 2.4 * cm, 2.2 * cm, 1.6 * cm])
P("Single, average and complete linkage chain the data (one cluster holds 83-99.8% of the points), so their high silhouette is misleading; only Ward gives usable, balanced clusters.")
img(f"{F}/hierarchical_dendrogram_ward.png", 14 * cm, "Figure 7 - Ward dendrogram (truncated).")
e9 = pd.read_csv(f"{E}/e09_kmeans_vs_hierarchical.csv").round(3)
P("<b>E09 - K-Means++ vs hierarchical (Ward), same 3,000 rows, same features, same k:</b>")
table(e9, widths=[4 * cm, 2.6 * cm, 3 * cm, 3.4 * cm, 3 * cm])
P("K-Means++ is better on all three metrics and about 3 times faster, and it can assign new records, which the hierarchical model cannot. Silhouette values near 0.1 show that clusters are weakly separated: they are descriptive profiles, not sharp groups.")
cp = pd.read_csv(f"{R}/cluster_profiles.csv")
P("<b>Cluster profiles (K-Means++, k = 6):</b>")
table(cp[["cluster", "name", "share", "distance", "dep_delay", "delay_rate"]].round(3), widths=[1.4 * cm, 8 * cm, 1.8 * cm, 2 * cm, 2 * cm, 2.2 * cm])

# ------------------------------------------------------------------ 7 bonus
P("7. Bonus challenges (three distinct challenges)", H1)
P("<b>(1) Dynamic decision threshold.</b> The app page 'Dynamic Threshold' recomputes precision, recall, specificity and the confusion matrix for any threshold from out-of-fold validation probabilities (<font face='Courier'>threshold_helper.py</font>, <font face='Courier'>results/threshold_scores.csv</font>). Limitation: probabilities come from a 30,000-row sample.")
P("<b>(2) Explainable AI (SHAP).</b> TreeExplainer on a decision-tree classifier pipeline: global importance (summary/bar) and a local waterfall for one flight (<font face='Courier'>07_hierarchical_xai.ipynb</font>); the app page 'Explain' shows the explanation of a chosen record. Limitation: explains a decision tree, not the AdaBoost model.")
img(f"{F}/shap_global_bar.png", 11 * cm, "Figure 8 - SHAP global feature importance.")
P("<b>(3) Docker containerization.</b> <font face='Courier'>Dockerfile</font> (python:3.12-slim) with <font face='Courier'>docker build -t flight-delay .</font> and <font face='Courier'>docker run -p 8501:8501 flight-delay</font>; Streamlit is served on port 8501. Limitation: the image contains the saved models, so models are updated by rebuilding.")

# ------------------------------------------------------------------ 8 application
P("8. Application, validation and testing", H1)
P("Streamlit app (<font face='Courier'>streamlit run app/app.py</font>) with pages: Overview, Data Exploration, Predict (manual entry: regression value, delay label + probability, cluster), Batch Prediction (CSV upload, CSV download), Model Comparison (selection of the model per task), "
  "Clustering View, Dynamic Threshold and Explain. Saved pipelines are loaded with joblib; no retraining at start-up. Workflow: new data, input validation (<font face='Courier'>validation.py</font>), saved preprocessing pipeline, model, prediction, results.")
tc = pd.read_csv("Test_Cases.csv")
P("<b>Validation / live-test cases</b> (sample inputs in <font face='Courier'>data/sample_inputs/</font>; also 18 automated tests in <font face='Courier'>tests/</font>):")
cols = [c for c in tc.columns if c.lower() in ("file", "expected", "result")] or list(tc.columns)[:3]
table(tc[cols], widths=[3.6 * cm, 10.8 * cm, 2.4 * cm])
P("<b>Application screenshots:</b> insert here screenshots of each page (Overview, Predict, Batch with download, Model Comparison, Clustering, Threshold, Explain). [TO DO: take the screenshots while running the app]", B)
SP(60)

# ------------------------------------------------------------------ 9 limitations + roles + code
P("9. Limitations", H1)
for t in ["One year (2013) and three airports: results may not transfer to other years or airports.",
          "Most of the predictive power comes from the actual departure delay; without it classification F1 drops to about 0.22-0.39.",
          "The classification threshold and the cluster profiles are descriptive and were tuned on development data only.",
          "Clusters are weakly separated (silhouette about 0.12); hierarchical clustering cannot score new records.",
          "SHAP explains a decision tree, and the threshold page uses out-of-fold probabilities from a 30,000-row sample."]:
    P("- " + t)
P("10. Team roles", H1)
roles = pd.DataFrame([["1", "Data audit, E01, E02, preprocessing pipeline"], ["2", "Exploratory data analysis, insights, plots"], ["3", "Feature engineering, E03, E04, E05"], ["4", "Regression models, E06, E07 (regression)"],
                      ["5", "Classification models, E06, E07, dynamic threshold (bonus)"], ["6", "K-Means, choice of k, E08, cluster profiles"], ["7", "Hierarchical clustering, E09, SHAP (bonus)"],
                      ["8", "Streamlit application"], ["9", "Input validation, tests, Docker (bonus), README"]], columns=["Member", "Part"])
table(roles, widths=[2 * cm, 15 * cm]); P("[TO DO: write each member's name next to the number.]", SM)
P("11. Source-code reference", H1)
P("Repository: [TO DO: GitHub link]. Files: <font face='Courier'>common.py</font> (data, split), <font face='Courier'>preprocess.py</font>, <font face='Courier'>features.py</font>, notebooks <font face='Courier'>01</font> to <font face='Courier'>08_09</font>, "
  "<font face='Courier'>app/</font>, <font face='Courier'>models/</font>, <font face='Courier'>results/</font>, <font face='Courier'>tests/</font>, <font face='Courier'>Dockerfile</font>, <font face='Courier'>README.md</font>. Random seed 42; Python 3.12; pinned versions in <font face='Courier'>requirements.txt</font>.")

def footer(c, d):
    c.setFont("Helvetica", 8); c.setFillColor(colors.grey); c.drawCentredString(A4[0] / 2, 1.0 * cm, f"Flight Delay Prediction & Risk Analysis - page {d.page}")
os.makedirs("report", exist_ok=True)
SimpleDocTemplate("report/Technical_Report.pdf", pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                  title="Flight Delay Prediction & Risk Analysis").build(story, onFirstPage=footer, onLaterPages=footer)
print("report/Technical_Report.pdf")

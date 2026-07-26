"""
Bankruptcy Prediction App
--------------------------
Predicts whether a company is at risk of bankruptcy using the real
UCI/Kaggle "Taiwanese Bankruptcy Prediction" feature schema (95
financial ratios). The 15 most important ratios (by trained model
feature importance) are exposed as interactive sliders; the rest are
held at their dataset-average value and can be reviewed/edited in the
"Advanced" expander.

Run:  streamlit run app.py
"""

import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Bankruptcy Prediction App",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Load artifacts
# --------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model/bankruptcy_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    with open("model/feature_columns.json") as f:
        feature_cols = json.load(f)
    with open("model/metrics.json") as f:
        metrics = json.load(f)
    with open("model/feature_stats.json") as f:
        feature_stats = json.load(f)
    return model, scaler, feature_cols, metrics, feature_stats


@st.cache_data
def load_data():
    return pd.read_csv("data/bankruptcy_data.csv")


model, scaler, feature_cols, metrics, feature_stats = load_artifacts()
df = load_data()

TOP_FEATURES = metrics.get("top_features", feature_cols[:15])
OTHER_FEATURES = [c for c in feature_cols if c not in TOP_FEATURES]
IS_REAL_DATA = metrics.get("bankrupt_rate", 0) < 0.05 and len(feature_cols) >= 90

# --------------------------------------------------------------------------
# Custom CSS
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-header { font-size: 2.3rem; font-weight: 800; color: #1f2937; margin-bottom: 0; }
    .sub-header { font-size: 1.05rem; color: #6b7280; margin-top: 0; margin-bottom: 1.5rem; }
    .risk-safe {
        background: linear-gradient(135deg,#e6f9f0,#d1f2df);
        border: 1px solid #34d399; border-radius: 14px; padding: 1.5rem; text-align:center;
    }
    .risk-danger {
        background: linear-gradient(135deg,#fdecec,#fbd5d5);
        border: 1px solid #f87171; border-radius: 14px; padding: 1.5rem; text-align:center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown('<p class="main-header">💼 Bankruptcy Prediction App</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Estimate a company\'s bankruptcy risk from its financial ratios '
    'using a trained machine-learning model, based on the real Taiwan Economic Journal '
    'bankruptcy dataset schema (95 financial ratios, 1999–2009).</p>',
    unsafe_allow_html=True,
)

if not IS_REAL_DATA:
    st.info(
        "ℹ️ Running on a **schema-authentic demo dataset** (real 95 feature names, real "
        "class imbalance) — not the literal downloaded rows. See the **About** tab for how "
        "to plug in the real dataset in under a minute.",
        icon="ℹ️",
    )

# --------------------------------------------------------------------------
# Sidebar inputs
# --------------------------------------------------------------------------
st.sidebar.header("🏢 Company Financial Profile")
st.sidebar.caption(f"Top 15 of {len(feature_cols)} financial ratios — the strongest predictors.")

preset = st.sidebar.selectbox(
    "Quick preset",
    ["Custom", "Typical healthy company", "Typical distressed company", "Random sample from data"],
)

if preset == "Typical healthy company":
    defaults = df[df["Bankrupt"] == 0][feature_cols].mean()
elif preset == "Typical distressed company":
    defaults = df[df["Bankrupt"] == 1][feature_cols].mean()
elif preset == "Random sample from data":
    if st.sidebar.button("🎲 Draw new random sample"):
        st.session_state["rand_idx"] = np.random.randint(0, len(df))
    idx = st.session_state.get("rand_idx", 0)
    defaults = df.iloc[idx][feature_cols]
else:
    defaults = df[feature_cols].mean()

input_values = {}

with st.sidebar.expander("⭐ Top 15 predictive ratios", expanded=True):
    for col in TOP_FEATURES:
        s = feature_stats[col]
        lo, hi = float(s["min"]), float(s["max"])
        step = round(max((hi - lo) / 100, 0.0001), 4)
        input_values[col] = st.slider(
            col, lo, hi,
            float(np.clip(defaults[col], lo, hi)),
            step=step, key=col,
        )

with st.sidebar.expander(f"⚙️ Advanced — remaining {len(OTHER_FEATURES)} ratios", expanded=False):
    st.caption("Held at the dataset average unless you edit them here.")
    edit_others = st.checkbox("Edit these too", value=False)
    for col in OTHER_FEATURES:
        if edit_others:
            s = feature_stats[col]
            lo, hi = float(s["min"]), float(s["max"])
            input_values[col] = st.slider(col, lo, hi, float(np.clip(defaults[col], lo, hi)), key=col)
        else:
            input_values[col] = float(defaults[col])

predict_btn = st.sidebar.button("🔮 Predict Bankruptcy Risk", use_container_width=True, type="primary")

# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
tab_predict, tab_insights, tab_model, tab_about = st.tabs(
    ["🔮 Prediction", "📈 Data Insights", "🧠 Model Performance", "ℹ️ About"]
)

# ============================== PREDICTION TAB ==============================
with tab_predict:
    col_left, col_right = st.columns([1.1, 1])

    input_df = pd.DataFrame([input_values])[feature_cols]
    scaled_input = scaler.transform(input_df)
    proba = model.predict_proba(scaled_input)[0, 1]
    pred = int(proba >= 0.5)

    with col_left:
        st.subheader("Result")
        if pred == 1:
            st.markdown(
                f"""<div class="risk-danger"><h2 style="color:#b91c1c;">⚠️ High Bankruptcy Risk</h2>
                <h1 style="color:#b91c1c;">{proba*100:.1f}%</h1>
                <p>estimated probability of bankruptcy</p></div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""<div class="risk-safe"><h2 style="color:#047857;">✅ Low Bankruptcy Risk</h2>
                <h1 style="color:#047857;">{proba*100:.1f}%</h1>
                <p>estimated probability of bankruptcy</p></div>""",
                unsafe_allow_html=True,
            )

        st.write("")
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number", value=proba * 100, number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#111827"},
                    "steps": [
                        {"range": [0, 30], "color": "#d1f2df"},
                        {"range": [30, 60], "color": "#fef3c7"},
                        {"range": [60, 100], "color": "#fbd5d5"},
                    ],
                },
                title={"text": "Risk Gauge"},
            )
        )
        gauge.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=10))
        st.plotly_chart(gauge, use_container_width=True)

    with col_right:
        st.subheader("What's driving this prediction?")
        importances = metrics["feature_importance"]
        imp_df = pd.DataFrame(
            {"Feature": list(importances.keys()), "Importance": list(importances.values())}
        ).sort_values("Importance", ascending=True).tail(10)
        fig = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                      color="Importance", color_continuous_scale="Reds")
        fig.update_layout(height=420, showlegend=False, coloraxis_showscale=False,
                            margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Top 10 of {len(feature_cols)} features by global importance in the trained model.")

    st.divider()
    st.subheader("Input Summary (top 15 ratios)")
    st.dataframe(
        input_df[TOP_FEATURES].T.rename(columns={0: "Value"}),
        use_container_width=True,
    )

# ============================== DATA INSIGHTS TAB ==============================
with tab_insights:
    st.subheader("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Companies", f"{len(df):,}")
    c2.metric("Bankrupt", f"{int(df['Bankrupt'].sum()):,}")
    c3.metric("Healthy", f"{int((df['Bankrupt']==0).sum()):,}")
    c4.metric("Bankruptcy Rate", f"{df['Bankrupt'].mean()*100:.2f}%")

    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        fig_pie = px.pie(
            df, names=df["Bankrupt"].map({0: "Healthy", 1: "Bankrupt"}),
            title="Class Distribution", color_discrete_sequence=["#34d399", "#f87171"],
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    with col2:
        feature_choice = st.selectbox("Explore a feature's distribution", feature_cols)
        fig_hist = px.histogram(
            df, x=feature_choice, color=df["Bankrupt"].map({0: "Healthy", 1: "Bankrupt"}),
            barmode="overlay", nbins=40, color_discrete_sequence=["#34d399", "#f87171"],
            title=f"{feature_choice} by Class",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    st.write("")
    st.subheader("Correlation Heatmap (top 15 predictive ratios)")
    corr = df[TOP_FEATURES + ["Bankrupt"]].corr()
    fig_corr = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
                           labels=dict(color="Correlation"))
    fig_corr.update_layout(height=550)
    st.plotly_chart(fig_corr, use_container_width=True)

    st.subheader("Raw Data Sample")
    st.dataframe(df.sample(10, random_state=1), use_container_width=True)

# ============================== MODEL PERFORMANCE TAB ==============================
with tab_model:
    st.subheader("Model Evaluation (held-out test set)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
    m2.metric("Precision", f"{metrics['precision']*100:.2f}%")
    m3.metric("Recall", f"{metrics['recall']*100:.2f}%")
    m4.metric("F1 Score", f"{metrics['f1_score']*100:.2f}%")
    m5.metric("ROC AUC", f"{metrics['roc_auc']:.3f}")

    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        cm = np.array(metrics["confusion_matrix"])
        fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                             labels=dict(x="Predicted", y="Actual", color="Count"),
                             x=["Healthy", "Bankrupt"], y=["Healthy", "Bankrupt"],
                             title="Confusion Matrix")
        st.plotly_chart(fig_cm, use_container_width=True)
    with col2:
        roc = metrics["roc_curve"]
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines",
                                       name=f"RandomForest (AUC={metrics['roc_auc']:.3f})",
                                       line=dict(color="#111827", width=3)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                       name="Random guess", line=dict(dash="dash", color="#9ca3af")))
        fig_roc.update_layout(title="ROC Curve", xaxis_title="False Positive Rate",
                                yaxis_title="True Positive Rate", height=400)
        st.plotly_chart(fig_roc, use_container_width=True)

    st.write("")
    st.subheader("Model Comparison")
    comp_df = pd.DataFrame({
        "Model": ["Random Forest", "Logistic Regression"],
        "Accuracy": [metrics["accuracy"], metrics["logreg_accuracy"]],
        "ROC AUC": [metrics["roc_auc"], metrics["logreg_roc_auc"]],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.write("")
    st.subheader("Top 20 Feature Importances")
    imp_items = list(metrics["feature_importance"].items())[:20]
    imp_df_full = pd.DataFrame(imp_items, columns=["Feature", "Importance"])
    fig_full = px.bar(imp_df_full, x="Importance", y="Feature", orientation="h",
                        color="Importance", color_continuous_scale="Viridis")
    fig_full.update_layout(height=550, showlegend=False, coloraxis_showscale=False,
                             yaxis=dict(categoryorder="total ascending"))
    st.plotly_chart(fig_full, use_container_width=True)

    st.caption(
        f"Trained on {metrics['n_train']:,} companies, tested on {metrics['n_test']:,}, "
        f"across all {metrics['n_features']} features. Base bankruptcy rate: {metrics['bankrupt_rate']*100:.2f}%."
    )

# ============================== ABOUT TAB ==============================
with tab_about:
    st.subheader("About this project")
    st.markdown(
        """
        This app predicts a company's **bankruptcy risk** using the same 95 financial-ratio
        schema as the real **Taiwanese Bankruptcy Prediction** dataset (Taiwan Economic
        Journal, 1999–2009, 6,819 companies, ~3.23% bankrupt — donated to UCI Machine
        Learning Repository, also mirrored on Kaggle).

        **How it works**
        1. Adjust the top-15 financial ratio sliders in the sidebar (or pick a preset).
        2. Optionally fine-tune any of the other 80 ratios in the "Advanced" expander.
        3. Click **Predict Bankruptcy Risk** — a trained **Random Forest** outputs a
           bankruptcy probability and the key drivers behind it.
        """
    )

    st.write("")
    st.subheader("⚠️ Using the real dataset (recommended)")
    st.markdown(
        """
        This project ships with a **schema-authentic demo dataset**: the real 95 column
        names and the real 3.23% class imbalance, but the row values are synthetically
        generated (the real 6,819-row file is ~7–11 MB and wasn't available to fetch while
        building this project). To switch to the **real data**, it only takes two steps:

        1. **Download it** (either mirror works — same dataset):
           - UCI (official): https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction
           - Kaggle: https://www.kaggle.com/datasets/fedesoriano/company-bankruptcy-prediction
        2. **Convert and retrain:**
           ```bash
           python prepare_real_data.py path/to/downloaded_data.csv
           python train_model.py
           ```
           That's it — `app.py` doesn't need any changes; it reads whatever is in
           `data/bankruptcy_data.csv` and `model/`.
        """
    )

    st.write("")
    st.subheader("Tech stack & project structure")
    st.markdown(
        """
        - `scikit-learn` — Random Forest + Logistic Regression
        - `pandas` / `numpy` — data handling
        - `Streamlit` + `Plotly` — the interactive app

        ```
        bankruptcy-prediction-app/
        ├── app.py                 # Streamlit app (this app)
        ├── train_model.py         # Trains and saves the model
        ├── generate_data.py       # Schema-authentic demo data generator
        ├── prepare_real_data.py   # Converts the real downloaded CSV
        ├── data/bankruptcy_data.csv
        ├── model/                 # bankruptcy_model.pkl, scaler.pkl, metrics.json, ...
        ├── requirements.txt
        └── README.md
        ```
        """
    )

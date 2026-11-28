from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent      # the main project folder
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

st.set_page_config(page_title="Mortgage Decision Support", layout="wide")

@st.cache_resource      # load the models only once
def load_models():
    raw = joblib.load(MODELS / "model_raw.joblib")
    fair = joblib.load(MODELS / "model_corrected.joblib")
    features = joblib.load(MODELS / "features.joblib")
    return raw, fair, features

@st.cache_data          # load the result tables only once
def load_results():
    return (pd.read_csv(RESULTS / "rq1.csv"),
            pd.read_csv(RESULTS / "rq2.csv"),
            pd.read_csv(RESULTS / "rq2_gap.csv"),
            pd.read_csv(RESULTS / "rq3.csv"))

@st.cache_resource      # build the SHAP explainer only once
def load_explainer(_model):
    return shap.TreeExplainer(_model)

raw_model, fair_model, FEATURES = load_models()
explainer = load_explainer(raw_model)

NICE_NAMES = {"loan_amount": "Loan amount", "income": "Income",
              "debt_to_income_ratio": "Debt-to-income", "loan_to_value_ratio": "Loan-to-value"}


LOAN_TYPES = {"Conventional": 1, "FHA": 2, "VA": 3, "USDA": 4}

st.title("Mortgage Approval Decision Support")
st.caption("Estimates how likely an application would be approved, based on 2019 Minnesota HMDA data. "
           "It supports, but does not replace, human judgment.")

tab_predict, tab_health = st.tabs(["Predict", "Model health"])

# ---------------- Predict tab ----------------
with tab_predict:
    with st.form("applicant"):
        c1, c2 = st.columns(2)
        loan_amount = c1.number_input("Loan amount ($)", 25_000, 3_000_000, 250_000, step=5_000)
        income = c1.number_input("Annual income ($)", 10_000, 2_000_000, 80_000, step=1_000)
        loan_type = c1.selectbox("Loan type", list(LOAN_TYPES))
        dti = c2.slider("Debt-to-income ratio (%)", 15, 65, 36)
        ltv = c2.slider("Loan-to-value ratio (%)", 10, 150, 90)
        submitted = st.form_submit_button("Get scores")

    if submitted:
        row = {"loan_amount": loan_amount,
               "income": income / 1000,              # the model learned income in thousands
               "debt_to_income_ratio": dti,
               "loan_to_value_ratio": ltv,
               f"loan_type_{LOAN_TYPES[loan_type]}": 1}
        X = pd.DataFrame([row]).reindex(columns=FEATURES, fill_value=0)

        p_raw = raw_model.predict_proba(X)[0, 1]
        p_fair = fair_model._pmf_predict(X)[0, 1]

        def label(p):
            return "✅ Likely approved" if p >= 0.5 else "⚠️ Likely denied"

        r1, r2 = st.columns(2)
        r1.metric("Raw model", f"{p_raw:.0%}")
        r1.write(label(p_raw))
        r2.metric("Bias-corrected model", f"{p_fair:.0%}")
        r2.write(label(p_fair))

        st.caption("Above 50% means the model predicts approval. The raw score is not an exact chance, "
                   "because the model gives extra weight to the rare denied cases. "
                   "The corrected score is the share of its models that vote 'approve'.")
                # --- SHAP: why did the raw model give this score? ---
        st.subheader("Why this raw score?")
        contrib = pd.Series(explainer(X).values[0], index=FEATURES)

        # the 4 loan-type columns are one input for the user, so add them together
        loan_cols = [f for f in FEATURES if f.startswith("loan_type_")]
        contrib["Loan type"] = contrib[loan_cols].sum()
        contrib = contrib.drop(loan_cols).rename(index=NICE_NAMES)
        contrib = contrib[contrib.abs().sort_values().index]      # biggest push at the top

        fig, ax = plt.subplots(figsize=(6, 0.5 * len(contrib) + 1))
        ax.barh(contrib.index, contrib.values,
                color=["#2e7d32" if v > 0 else "#c62828" for v in contrib.values])
        ax.axvline(0, color="grey", linewidth=0.8)
        ax.set_xlabel("← toward denial      toward approval →")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Each bar shows how much this input pushed this applicant's raw score up (green) "
                   "or down (red), compared with an average 2019 applicant (SHAP values, in log-odds). "
                   "Race is not an input, so it never appears here.")
        
        with st.expander("What the model received"):
            st.dataframe(X)

# ---------------- Model health tab ----------------
with tab_health:
    rq1, rq2, rq2_gap, rq3 = load_results()

    year = st.selectbox("Test period", [2019, 2023, 2024, 2025])
    st.caption("Both models were trained on 2019 and never retrained. "
               "2019 = the 20% test set; later years = all applications from that year. "
               "Changes are shown compared with 2019.")

    # --- RQ1: performance ---
    st.subheader("1. Performance (raw model)")
    cols = st.columns(4)
    for col, metric in zip(cols, ["AUC", "Recall", "Balanced accuracy", "F1"]):
        now = rq1[(rq1["year"] == year) & (rq1["metric"] == metric)].iloc[0]
        base = rq1[(rq1["year"] == 2019) & (rq1["metric"] == metric)].iloc[0]
        change = None if year == 2019 else f"{now['value'] - base['value']:+.3f} vs 2019"
        col.metric(metric, f"{now['value']:.3f}", change)
        col.caption(f"95% range: {now['ci_low']:.3f} – {now['ci_high']:.3f}")

    # --- RQ2: fairness of the raw model ---
    st.subheader("2. Fairness (raw model)")
    gap = rq2_gap[rq2_gap["year"] == year].iloc[0]
    base_gap = rq2_gap[rq2_gap["year"] == 2019].iloc[0]
    change = None if year == 2019 else f"{gap['gap'] - base_gap['gap']:+.3f} vs 2019"
    st.metric("Equal opportunity gap (smaller = fairer)", f"{gap['gap']:.3f}", change,
              delta_color="inverse")      # for the gap, going up is bad, so it shows in red
    st.caption(f"Highest TPR: {gap['highest']} · Lowest TPR: {gap['lowest']} · "
               f"95% range: {gap['ci_low']:.3f} – {gap['ci_high']:.3f}")

    groups = rq2[(rq2["year"] == year) & (rq2["group"] != "Other")]
    st.dataframe(groups[["group", "n", "tpr"]]
                 .rename(columns={"group": "Group", "n": "Applicants", "tpr": "True positive rate"}),
                 hide_index=True)

    # --- RQ3: raw vs corrected ---
    st.subheader("3. Raw vs bias-corrected model")
    t = rq3[rq3["year"] == year].set_index("model")
    c1, c2 = st.columns(2)
    c1.metric("Gap: raw model", f"{t.loc['Raw', 'gap']:.3f}")
    c2.metric("Gap: corrected model", f"{t.loc['Corrected', 'gap']:.3f}",
              f"{t.loc['Corrected', 'gap'] - t.loc['Raw', 'gap']:+.3f} vs raw",
              delta_color="inverse")
    st.dataframe(t[["gap", "auc", "f1", "balanced_accuracy"]]
                 .rename(columns={"gap": "Gap", "auc": "AUC", "f1": "F1",
                                  "balanced_accuracy": "Balanced accuracy"}))

    # --- Saved charts ---
    with st.expander("Charts (all years)"):
        charts = [("rq1_chart.png", "Performance over time (RQ1)"),
                  ("rq2_tpr_by_group.png", "True positive rate by group (RQ2)"),
                  ("rq2_gap.png", "Equal opportunity gap (RQ2)"),
                  ("rq3_gap.png", "Gap: raw vs corrected (RQ3)"),
                  ("shap_2019.png", "What drives the raw model: 2019"),
                  ("shap_2024.png", "What drives the raw model: 2024")]
        for file, title in charts:
            if (RESULTS / file).exists():
                st.markdown(f"**{title}**")
                st.image(str(RESULTS / file))
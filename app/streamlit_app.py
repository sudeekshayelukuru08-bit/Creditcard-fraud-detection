import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

# --------------------------------------------------
# Project Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from predict import predict_transactions


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Fraud Intelligence | Transaction Risk",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# Light Theme Styling
# --------------------------------------------------

st.markdown(
    """
    <style>
    :root {
        --ink: #172B4D;
        --muted: #6B7A90;
        --blue: #3768E5;
        --blue-soft: #EDF3FF;
        --border: #E4EAF3;
        --surface: #FFFFFF;
        --page: #F5F7FB;
        --red: #D94B55;
        --green: #23866A;
    }

    .stApp {
        background: var(--page);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(245, 247, 251, 0.92);
    }

    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: var(--ink);
    }

    .block-container {
        padding-top: 2.0rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    h1, h2, h3 {
        color: var(--ink) !important;
        letter-spacing: -0.025em;
    }

    p, label, .stCaption {
        color: var(--muted);
    }

    .hero {
        background: linear-gradient(115deg, #FFFFFF 0%, #F0F5FF 100%);
        border: 1px solid #E1E9F8;
        border-radius: 22px;
        padding: 28px 32px;
        margin-bottom: 24px;
        box-shadow: 0 5px 20px rgba(35, 64, 115, 0.045);
    }

    .hero-eyebrow {
        color: #3768E5;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .hero-title {
        color: #172B4D;
        font-size: 2.15rem;
        font-weight: 750;
        line-height: 1.15;
        margin-bottom: 10px;
    }

    .hero-subtitle {
        color: #6B7A90;
        font-size: 1rem;
        line-height: 1.6;
        max-width: 800px;
    }

    .status-pill {
        display: inline-block;
        padding: 7px 12px;
        border-radius: 999px;
        background: #E8F6EF;
        color: #23866A;
        border: 1px solid #CDEBDD;
        font-size: 0.78rem;
        font-weight: 700;
        margin-top: 15px;
    }

    .section-kicker {
        color: #3768E5;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-bottom: 4px;
    }

    .section-title {
        color: #172B4D;
        font-size: 1.35rem;
        font-weight: 700;
        margin-bottom: 4px;
    }

    .section-description {
        color: #6B7A90;
        font-size: 0.92rem;
        margin-bottom: 18px;
    }

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E4EAF3;
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 4px 16px rgba(35, 64, 115, 0.035);
    }

    div[data-testid="stMetricLabel"] {
        color: #6B7A90;
        font-size: 0.85rem;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: #172B4D;
        font-size: 1.75rem;
        font-weight: 750;
    }

    div[data-testid="stMetricDelta"] {
        font-size: 0.78rem;
    }

    div[data-testid="stFileUploader"] {
        background: #FFFFFF;
        border: 1px dashed #B9C8E0;
        border-radius: 14px;
        padding: 12px;
    }

    div.stButton > button[kind="primary"] {
        background: #2becfb;
        border: 1px solid #3768E5;
        border-radius: 10px;
        color: #FFFFFF;
        font-weight: 650;
        padding: 0.65rem 1.2rem;
        transition: all 0.15s ease-in-out;
    }

    div.stButton > button[kind="primary"]:hover {
        background: #2becfb;
        border-color: #2becfb;
    }

    div[data-testid="stAlert"] {
        border-radius: 12px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #E4EAF3;
        border-radius: 12px;
        overflow: hidden;
    }

    .info-card {
        background: #FFFFFF;
        border: 1px solid #E4EAF3;
        border-radius: 15px;
        padding: 18px 20px;
        margin-bottom: 12px;
    }

    .info-card-title {
        color: #172B4D;
        font-size: 0.95rem;
        font-weight: 700;
        margin-bottom: 6px;
    }

    .info-card-text {
        color: #6B7A90;
        font-size: 0.84rem;
        line-height: 1.5;
    }

    .footer {
        color: #8794A8;
        text-align: center;
        font-size: 0.82rem;
        padding-top: 22px;
    }

    hr {
        border-color: #E4EAF3 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Sidebar - Navigation and Detection Settings
# --------------------------------------------------

with st.sidebar:
    st.markdown("## 🛡️ Fraud Intelligence")
    st.caption("Transaction risk analysis workspace")
    st.divider()

    page = st.radio(
        "Workspace",
        ["Fraud Detection", "Model Performance"],
        index=0,
        help="Switch between transaction scoring and the saved model's benchmark evaluation.",
    )

    st.divider()
    st.markdown("### Detection Settings")
    threshold = st.slider(
        "Fraud Detection Threshold",
        min_value=0.01,
        max_value=0.99,
        value=0.20,
        step=0.01,
        help=("Transactions with a fraud probability greater than or equal "
              "to this value will be flagged."),
    )
    st.info(
        "A lower threshold can catch more fraud, but may also create "
        "more false alerts. Choose a threshold that suits your review needs."
    )

    st.divider()
    st.markdown("### Model Details")
    st.markdown(
        "**Algorithm:** XGBoost\n\n"
        "**Input features:** 31\n\n"
        "**Benchmark threshold:** 0.20\n\n"
        "**Mode:** Batch CSV analysis"
    )
    st.divider()
    st.caption("Research dataset model · Not connected to live banking systems")


if page == "Fraud Detection":
    
    st.markdown('<div class="section-kicker">' \
    '01 · Transaction scoring</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Fraud Detection</div>', unsafe_allow_html=True)
    st.caption("Upload a transaction CSV, run predictions, inspect alerts and risk patterns, and download the scored results.")

    # --------------------------------------------------
    # Header
    # --------------------------------------------------

    st.markdown(
        """
        <div class="hero">
            <div class="hero-eyebrow">Transaction monitoring · Machine learning</div>
            <div class="hero-title">Fraud Intelligence</div>
            <div class="hero-subtitle">
                Analyze transaction data, identify suspicious activity, and review
                fraud risk scores through a clear, data-driven monitoring workspace.
            </div>
            <div class="status-pill">● Model loaded · Ready for analysis</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


    # --------------------------------------------------
    # Upload and Analyze
    # --------------------------------------------------

    st.markdown('<div class="section-kicker">01 · Data input</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Analyze transactions</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-description">Upload a CSV with the model features to generate transaction-level risk predictions.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        upload_col, info_col = st.columns([1.7, 1], gap="large")

        with upload_col:
            uploaded_file = st.file_uploader(
                "Upload transaction CSV",
                type=["csv"],
                help="Required features: Time, V1–V28, Amount, and Hour.",
            )

            if uploaded_file is not None:
                st.caption(f"Selected file: {uploaded_file.name}")

        with info_col:
            st.markdown(
                """
                <div class="info-card">
                    <div class="info-card-title">What you'll get</div>
                    <div class="info-card-text">
                        Fraud probability for every transaction, risk classification,
                        alert summary, interactive analytics, and a downloadable
                        results file.
                    </div>
                </div>
                <div class="info-card">
                    <div class="info-card-title">Data reminder</div>
                    <div class="info-card-text">
                        This model expects anonymized PCA features. It does not accept
                        raw card numbers or connect to live payment systems.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        analyze_clicked = st.button(
            "Analyze transactions",
            type="primary",
            disabled=uploaded_file is None,
            use_container_width=False,
        )


    # --------------------------------------------------
    # Process uploaded data
    # --------------------------------------------------

    if uploaded_file is not None and analyze_clicked:
        try:
            transaction_data = pd.read_csv(uploaded_file)

            if transaction_data.empty:
                st.error("The uploaded CSV contains no transaction rows.")
                st.stop()


            with st.spinner("Scoring transactions and preparing risk analytics..."):
                results = predict_transactions(
                    transaction_data,
                    threshold=threshold,
                )

            # Risk labels are display bands, separate from the adjustable
            # fraud decision threshold.
            results["Risk_Level"] = pd.cut(
                results["Fraud_Probability"],
                bins=[-0.001, 0.05, 0.20, 1.0],
                labels=["Low Risk", "Medium Risk", "High Risk"],
                include_lowest=True,
            )

            st.session_state["fraud_results"] = results
            st.session_state["fraud_threshold"] = threshold
            st.session_state["fraud_filename"] = uploaded_file.name

        except Exception as e:
            st.error(f"Analysis failed: {e}")


    # --------------------------------------------------
    # Display results saved in session
    # --------------------------------------------------

    if "fraud_results" in st.session_state:
        results = st.session_state["fraud_results"]
        active_threshold = st.session_state.get("fraud_threshold", threshold)
        source_filename = st.session_state.get("fraud_filename", "Uploaded CSV")

        st.divider()
        st.markdown('<div class="section-kicker">03 · Analysis overview</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Transaction risk summary</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-description">Results for <b>{source_filename}</b> · Decision threshold: <b>{active_threshold:.2f}</b></div>',
            unsafe_allow_html=True,
        )

        total_count = len(results)
        fraud_count = int(results["Prediction"].sum())
        legitimate_count = total_count - fraud_count
        fraud_percentage = fraud_count / total_count * 100 if total_count else 0
        average_score = results["Fraud_Probability"].mean() * 100 if total_count else 0

        kpi1, kpi2, kpi3, kpi4 = st.columns(4)

        kpi1.metric("Transactions analyzed", f"{total_count:,}")
        kpi2.metric("Fraud alerts", f"{fraud_count:,}", delta="Requires review" if fraud_count else "No alerts")
        kpi3.metric("Legitimate predictions", f"{legitimate_count:,}")
        kpi4.metric("Alert rate", f"{fraud_percentage:.2f}%")

        st.caption(f"Average predicted fraud probability across this batch: {average_score:.2f}%")

        if fraud_count:
            st.warning(
                f"{fraud_count:,} transaction(s) met or exceeded the selected threshold. "
                "Review flagged transactions before making any operational decision."
            )
        else:
            st.success("No transactions met the selected fraud alert threshold.")

        # --------------------------------------------------
        # Analytics
        # --------------------------------------------------

        st.divider()
        st.markdown('<div class="section-kicker">04 · Risk analytics</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Explore the prediction patterns</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-description">Understand the balance of alerts, score distribution, and model-assigned risk bands.</div>',
            unsafe_allow_html=True,
        )

        chart_col1, chart_col2 = st.columns([0.9, 1.3], gap="large")

        with chart_col1:
            decision_counts = results["Decision"].value_counts().reset_index()
            decision_counts.columns = ["Decision", "Count"]

            fig_class = px.pie(
                decision_counts,
                names="Decision",
                values="Count",
                hole=0.68,
                color="Decision",
                color_discrete_map={
                    "Fraud Alert": "#D94B55",
                    "Legitimate": "#3768E5",
                },
            )
            fig_class.update_traces(
                textposition="outside",
                textinfo="label+percent",
                marker=dict(line=dict(color="#FFFFFF", width=3)),
            )
            fig_class.update_layout(
                title=dict(text="Alert composition", x=0.03, xanchor="left"),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#172B4D"),
                margin=dict(l=20, r=20, t=60, b=20),
                legend=dict(orientation="h", y=-0.12),
            )
            st.plotly_chart(fig_class, use_container_width=True)

        with chart_col2:
            fig_probability = px.histogram(
                results,
                x="Fraud_Probability",
                color="Decision",
                nbins=35,
                barmode="overlay",
                opacity=0.78,
                color_discrete_map={
                    "Fraud Alert": "#D94B55",
                    "Legitimate": "#3768E5",
                },
                labels={
                    "Fraud_Probability": "Predicted fraud probability",
                    "count": "Transactions",
                    "Decision": "Prediction",
                },
            )
            fig_probability.add_vline(
                x=active_threshold,
                line_dash="dash",
                line_color="#172B4D",
                annotation_text=f"Threshold {active_threshold:.2f}",
                annotation_position="top right",
            )
            fig_probability.update_layout(
                title=dict(text="Fraud score distribution", x=0.03, xanchor="left"),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#172B4D"),
                margin=dict(l=20, r=20, t=60, b=20),
                legend=dict(orientation="h", y=-0.22),
            )
            fig_probability.update_xaxes(gridcolor="#E8EDF5", zerolinecolor="#E8EDF5")
            fig_probability.update_yaxes(gridcolor="#E8EDF5", zerolinecolor="#E8EDF5")
            st.plotly_chart(fig_probability, use_container_width=True)

        risk_col1, risk_col2 = st.columns([1.2, 0.8], gap="large")

        with risk_col1:
            risk_counts = (
                results["Risk_Level"]
                .value_counts(sort=False)
                .reindex(["Low Risk", "Medium Risk", "High Risk"], fill_value=0)
                .reset_index()
            )
            risk_counts.columns = ["Risk Level", "Transactions"]

            fig_risk = px.bar(
                risk_counts,
                x="Risk Level",
                y="Transactions",
                color="Risk Level",
                text="Transactions",
                color_discrete_map={
                    "Low Risk": "#3768E5",
                    "Medium Risk": "#E5A12B",
                    "High Risk": "#D94B55",
                },
            )
            fig_risk.update_traces(textposition="outside", marker_line_width=0)
            fig_risk.update_layout(
                title=dict(text="Risk band distribution", x=0.03, xanchor="left"),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#172B4D"),
                showlegend=False,
                margin=dict(l=20, r=20, t=60, b=20),
            )
            fig_risk.update_yaxes(gridcolor="#E8EDF5", zerolinecolor="#E8EDF5")
            st.plotly_chart(fig_risk, use_container_width=True)

        with risk_col2:
            high_risk_count = int((results["Risk_Level"] == "High Risk").sum())
            medium_risk_count = int((results["Risk_Level"] == "Medium Risk").sum())
            low_risk_count = int((results["Risk_Level"] == "Low Risk").sum())

            st.markdown(
                f"""
                <div class="info-card">
                    <div class="info-card-title">Risk bands</div>
                    <div class="info-card-text">Fixed score bands used for dashboard visualization.</div>
                    <br>
                    <b style="color:#D94B55;">● High risk</b> &nbsp; {high_risk_count:,}<br>
                    <b style="color:#E5A12B;">● Medium risk</b> &nbsp; {medium_risk_count:,}<br>
                    <b style="color:#3768E5;">● Low risk</b> &nbsp; {low_risk_count:,}
                    <br><br>
                    <div class="info-card-text">
                        Risk bands are display categories. Fraud alerts are determined
                        separately by the selected threshold.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # --------------------------------------------------
        # Fraud Investigation
        # --------------------------------------------------

        st.divider()
        st.markdown('<div class="section-kicker">04 · Investigation workspace</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Flagged transactions</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-description">Prioritized by predicted fraud probability to support review.</div>',
            unsafe_allow_html=True,
        )

        fraud_results = results[results["Prediction"] == 1].sort_values(
            by="Fraud_Probability",
            ascending=False,
        )

        if not fraud_results.empty:
            investigation_col1, investigation_col2 = st.columns([1.4, 0.6], gap="large")

            with investigation_col1:
                st.dataframe(
                    fraud_results,
                    use_container_width=True,
                    height=360,
                )

            with investigation_col2:
                top_fraud = fraud_results.head(10).copy()
                top_fraud["Transaction"] = top_fraud.index.astype(str)

                fig_top_fraud = px.bar(
                    top_fraud.sort_values("Fraud_Probability"),
                    x="Fraud_Probability",
                    y="Transaction",
                    orientation="h",
                    color="Fraud_Probability",
                    color_continuous_scale=["#F5B6BA", "#D94B55"],
                    labels={
                        "Fraud_Probability": "Fraud score",
                        "Transaction": "Transaction row",
                    },
                )
                fig_top_fraud.update_layout(
                    title=dict(text="Highest fraud scores", x=0.03, xanchor="left"),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#172B4D"),
                    coloraxis_showscale=False,
                    margin=dict(l=15, r=15, t=60, b=20),
                )
                fig_top_fraud.update_xaxes(gridcolor="#E8EDF5")
                st.plotly_chart(fig_top_fraud, use_container_width=True)

        else:
            st.info("There are no flagged transactions to investigate at this threshold.")

        # --------------------------------------------------
        # Full Results and Download
        # --------------------------------------------------

        st.divider()
        st.markdown('<div class="section-kicker">05 · Export</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Prediction results</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-description">Review the complete scored dataset or export it for further analysis.</div>',
            unsafe_allow_html=True,
        )

        with st.expander("View all scored transactions", expanded=False):
            st.dataframe(results, use_container_width=True, height=380)

        csv_results = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download prediction report (CSV)",
            data=csv_results,
            file_name="fraud_predictions.csv",
            mime="text/csv",
            type="primary",
        )


else:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-eyebrow">Model evaluation · Fixed reference results</div>
            <div class="hero-title">Model Performance</div>
            <div class="hero-subtitle">
                Fixed benchmark evaluation of the saved XGBoost model on the project's original test split.
                These reference metrics remain unchanged when new transaction files are uploaded.
            </div>
            <div class="status-pill">● Benchmark threshold · 0.20</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-kicker">A · Main model benchmark</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Original test-set evaluation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-description">Fixed metrics from the original held-out test split at the selected project operating threshold of 0.20. These do not change when you upload a new file or adjust the dashboard threshold.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        perf1, perf2, perf3, perf4, perf5 = st.columns(5)
        perf1.metric("Precision", "93.6%")
        perf2.metric("Recall", "76.8%")
        perf3.metric("F1-score", "84.4%")
        perf4.metric("ROC-AUC", "0.9768")
        perf5.metric("Average Precision", "0.8288")

        perf_left, perf_right = st.columns([1, 1.4], gap="large")
        with perf_left:
            st.markdown("**Benchmark confusion matrix · threshold 0.20**")
            benchmark_cm = pd.DataFrame(
                [[56646, 5], [22, 73]],
                index=["Actual legitimate", "Actual fraud"],
                columns=["Predicted legitimate", "Predicted fraud"],
            )
            st.dataframe(benchmark_cm, use_container_width=True)
        with perf_right:
            st.markdown("**Benchmark summary**")
            st.markdown(
                "- **73 of 95** fraud transactions were detected.\n"
                "- **22** known fraud transactions were missed.\n"
                "- **5** legitimate transactions were incorrectly flagged.\n"
                "- The benchmark uses a fixed **0.20 threshold**."
            )

    st.warning(
        "Evaluation note: the original test split was consulted during earlier model and threshold experiments, "
        "so it is not a fully untouched final benchmark. Results are from this anonymized research dataset "
        "and should not be interpreted as live banking performance."
    )



# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown(
    """
    <div class="footer">
        Fraud Intelligence · Credit Card Fraud Detection ML Project<br>
        Built with Python, XGBoost, Pandas, Plotly, and Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)

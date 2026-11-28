"""Streamlit dashboard for the synthetic transaction audit portfolio project."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from src.pipeline import run_pipeline

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
st.set_page_config(page_title="Transaction Risk Intelligence",page_icon="🏦",layout="wide")
st.markdown("""
<style>
.stApp{background:#f5f7fb}.block-container{max-width:1450px;padding-top:1.5rem}
[data-testid="stSidebar"]{background:#fff}
.hero{padding:2rem 2.2rem;border-radius:22px;color:#fff;background:linear-gradient(118deg,#14243d,#23456b 62%,#246f78);margin-bottom:1.2rem}
.hero h1{color:#fff;font-size:2.8rem;line-height:1.1}.hero p{color:#dce8f4;max-width:850px}
[data-testid="stMetric"]{background:#fff;border:1px solid #e5eaf1;border-radius:14px;padding:14px}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{background:#fff;border:1px solid #e5eaf1;border-radius:12px;padding:8px}
</style>""",unsafe_allow_html=True)

required=["test_scored_transactions.csv.gz","model_comparison.csv","triage_strategy_comparison.csv","permutation_importance.csv","feature_drift.csv","subgroup_screening.csv","run_summary.json","fraud_by_channel.csv","monthly_fraud_trend.csv"]
if not all((OUT/name).exists() for name in required):
    with st.spinner("Preparing the reproducible synthetic transaction analysis. This first run may take a few minutes..."):
        run_pipeline(n_rows=80000,seed=42)
@st.cache_data
def load_outputs():
    scored=pd.read_csv(OUT/"test_scored_transactions.csv.gz",parse_dates=["transaction_time"])
    comparison=pd.read_csv(OUT/"model_comparison.csv")
    triage=pd.read_csv(OUT/"triage_strategy_comparison.csv")
    importance=pd.read_csv(OUT/"permutation_importance.csv")
    drift=pd.read_csv(OUT/"feature_drift.csv")
    subgroup=pd.read_csv(OUT/"subgroup_screening.csv")
    summary=json.loads((OUT/"run_summary.json").read_text())
    channel=pd.read_csv(OUT/"fraud_by_channel.csv")
    monthly=pd.read_csv(OUT/"monthly_fraud_trend.csv")
    return scored,comparison,triage,importance,drift,subgroup,summary,channel,monthly
scored,comparison,triage,importance,drift,subgroup,summary,channel,monthly=load_outputs()
selected=summary["selected_model_by_validation_pr_auc"]
row=comparison[comparison.model==selected].iloc[0]
with st.sidebar:
    st.markdown("### 🏦 RISK INTELLIGENCE")
    st.caption("Transaction audit and fraud-risk lab")
    threshold=st.slider("Exploratory model threshold",.01,.99,float(row["test_threshold"]),.01)
    st.caption("Exploratory threshold only; validated threshold remains recorded.")
    st.markdown("[GitHub repository ↗](https://github.com/trevorsixey-svg/banking-audit-fraud-detection)")
scored["exploratory_model_flag"]=(scored["fraud_probability"]>=threshold).astype(int)
scored["exploratory_review_flag"]=((scored.exploratory_model_flag==1)|(scored.rule_flag==1)).astype(int)
scored["exploratory_priority"]=np.select([scored.fraud_probability>=.20,scored.exploratory_model_flag==1,scored.rule_flag==1],["High","Elevated","Rule review"],default="Routine")
review=scored[scored.exploratory_review_flag==1].sort_values("fraud_probability",ascending=False)
st.markdown(f"""<section class="hero"><div>APPLIED MACHINE LEARNING · FINANCIAL CRIME ANALYTICS</div><h1>Banking Transaction<br>Audit &amp; Fraud-Risk Intelligence</h1><p>A reproducible transaction-monitoring laboratory combining rare-event classification, transparent audit rules, cost-aware alerting, model diagnostics and human-review prioritisation.</p></section>""",unsafe_allow_html=True)
st.caption("Synthetic card-transaction data · Rare-event classification · Chronological holdout evaluation")
m=st.columns(4)
m[0].metric("Test transactions",f"{len(scored):,}")
m[1].metric("Synthetic positive rate",f"{scored.is_fraud.mean():.2%}")
m[2].metric("Selected model",selected)
m[3].metric("Test PR-AUC",f"{row.test_pr_auc:.3f}")
st.warning("All records and labels are synthetic. A model score or rule hit is a prioritisation signal, not proof of fraud. Do not use this demonstration to block cards, deny services or make adverse decisions.")
tabs=st.tabs(["Overview","Model lab","Review queue","Audit rules","Monitoring & subgroup audit","Methodology & downloads"])
with tabs[0]:
    a,b=st.columns(2)
    a.plotly_chart(px.bar(channel,x="channel",y="fraud_rate",color="channel",title="Synthetic positive-label rate by channel"),use_container_width=True)
    b.plotly_chart(px.line(monthly,x="transaction_month",y="fraud_rate",markers=True,title="Monthly synthetic positive-label rate"),use_container_width=True)
    st.dataframe(triage.round(3),use_container_width=True,hide_index=True)
with tabs[1]:
    st.dataframe(comparison.round(4),use_container_width=True,hide_index=True)
    a,b=st.columns(2)
    a.plotly_chart(px.bar(comparison,x="model",y="test_pr_auc",color="model",title="Test precision-recall performance"),use_container_width=True)
    b.plotly_chart(px.bar(comparison,x="model",y="test_roc_auc",color="model",title="Test ROC-AUC"),use_container_width=True)
    st.plotly_chart(px.bar(importance.head(15).sort_values("importance_mean"),x="importance_mean",y="feature",orientation="h",error_x="importance_std",title="Validation-set permutation importance"),use_container_width=True)
    st.caption("Permutation importance is a predictive diagnostic, not a causal explanation.")
with tabs[2]:
    c=st.columns(3); c[0].metric("Transactions in review queue",f"{len(review):,}"); c[1].metric("Model alerts",f"{int(scored.exploratory_model_flag.sum()):,}"); c[2].metric("Rule alerts",f"{int(scored.rule_flag.sum()):,}")
    priorities=st.multiselect("Priority",["High","Elevated","Rule review","Routine"],default=["High","Elevated","Rule review"])
    shown=review[review.exploratory_priority.isin(priorities)]
    cols=["transaction_id","transaction_time","amount","channel","merchant_category","fraud_probability","rule_reason_codes","exploratory_priority"]
    st.dataframe(shown[cols].head(500),use_container_width=True,hide_index=True)
    st.download_button("Download filtered review queue",shown[cols].to_csv(index=False).encode(),"transaction_review_queue.csv","text/csv")
with tabs[3]:
    rules=pd.DataFrame([("R001","High-value transaction","Amount >= 2,000"),("R002","Overnight high-value transaction","Amount >= 700 and time 23:00-04:00"),("R003","Cross-border card-not-present","International and card not present"),("R004","High one-hour velocity","At least six transactions in one hour"),("R005","Multiple recent failed attempts","At least two failed attempts in 24 hours"),("R006","New device with elevated merchant risk","Device age <= 3 days and merchant risk >= 0.65"),("R007","Long-distance international","Distance >= 800 km and international")],columns=["Rule ID","Description","Illustrative trigger"])
    st.dataframe(rules,use_container_width=True,hide_index=True)
    st.warning("Rules are transparent prioritisation aids, not fraud determinations.")
with tabs[4]:
    st.dataframe(drift.round(4),use_container_width=True,hide_index=True)
    dimension=st.selectbox("Subgroup dimension",sorted(subgroup.dimension.unique()))
    subset=subgroup[subgroup.dimension==dimension]
    st.dataframe(subset.round(4),use_container_width=True,hide_index=True)
    st.warning("Subgroup metrics are descriptive screening diagnostics, not fairness certification.")
with tabs[5]:
    st.json(summary)
    report=(OUT/"analysis_report.md").read_text()
    st.markdown(report)
    st.download_button("Download analysis report",report,"analysis_report.md","text/markdown")
    for filename in ["model_comparison.csv","triage_strategy_comparison.csv","permutation_importance.csv","feature_drift.csv","subgroup_screening.csv"]:
        st.download_button(f"Download {filename}",(OUT/filename).read_bytes(),filename,"text/csv")
st.markdown("---")
st.caption("Banking Transaction Audit & Fraud-Risk Intelligence · Portfolio demonstration v1.0.0 · Synthetic data only · Human review required")

"""Streamlit command centre for the synthetic banking transaction-risk project."""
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
st.set_page_config(page_title="Banking Risk Intelligence",page_icon="🏦",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
:root{--ink:#17243a;--muted:#64748b;--line:#e4eaf1;--navy:#14243d;--blue:#315b91;--teal:#16877f;--amber:#d69e36;--canvas:#f3f6fa}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--canvas)!important;color:var(--ink)!important}
.block-container{max-width:1500px;padding-top:1.35rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line)}
[data-testid="stSidebar"] .block-container{padding-top:1.4rem}
[data-testid="stMarkdownContainer"],[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] h1,[data-testid="stMarkdownContainer"] h2,[data-testid="stMarkdownContainer"] h3,[data-testid="stWidgetLabel"],[data-testid="stMetricLabel"],[data-testid="stMetricValue"],label{color:var(--ink)!important}
.hero{padding:2.1rem 2.3rem;border-radius:22px;color:#fff;background:linear-gradient(118deg,#14243d 0%,#23456b 58%,#147b78 100%);margin-bottom:1.1rem;box-shadow:0 14px 34px rgba(25,48,78,.12);position:relative;overflow:hidden}
.hero:after{content:"";position:absolute;width:270px;height:270px;right:-85px;top:-155px;border:1px solid rgba(255,255,255,.18);border-radius:50%;box-shadow:0 0 0 30px rgba(255,255,255,.04),0 0 0 65px rgba(255,255,255,.025)}
.hero .eyebrow{font-size:.72rem;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:#cfe5f1}
.hero h1{font-size:clamp(2rem,4vw,3rem);line-height:1.08;letter-spacing:-.04em;color:#fff!important;margin:.65rem 0}
.hero p{color:#e1edf5!important;max-width:850px;line-height:1.65;margin:0}
.section-kicker{font-size:.69rem;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:var(--teal);margin:.3rem 0 .2rem}
.section-title{font-size:1.42rem;font-weight:760;letter-spacing:-.025em;color:var(--ink);margin:0}
.section-copy{color:var(--muted);font-size:.9rem;margin:.2rem 0 1rem}
[data-testid="stMetric"]{background:#fff!important;border:1px solid var(--line);border-radius:15px;padding:15px 17px;box-shadow:0 4px 14px rgba(25,48,78,.035)}
[data-testid="stMetricLabel"] p{color:var(--muted)!important;font-size:.78rem;font-weight:650}
[data-testid="stMetricValue"]{color:var(--ink)!important;font-weight:760}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{background:#fff;border:1px solid var(--line);border-radius:14px;padding:8px}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:7px;border-bottom:1px solid var(--line)}
[data-testid="stTabs"] button[role="tab"]{padding:.72rem .9rem;font-weight:650;color:#41536a}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:var(--blue)}
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:650}
div[data-testid="stExpander"]{background:#fff;border:1px solid var(--line);border-radius:12px}
.footer{border-top:1px solid var(--line);margin-top:2rem;padding-top:1rem;color:#718096;font-size:.78rem}
@media(max-width:700px){.block-container{padding-top:.8rem}.hero{padding:1.4rem;border-radius:16px}.hero h1{font-size:2rem}}

@media(max-width:900px){.block-container{padding-left:1rem;padding-right:1rem}.hero{padding:1.55rem}}
@media(max-width:600px){.block-container{padding-top:.8rem}.hero h1{font-size:1.9rem}.section-title{font-size:1.2rem}[data-testid="stMetric"]{padding:11px}}
[data-testid="stMetric"],[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{transition:box-shadow .18s ease,border-color .18s ease}
[data-testid="stMetric"]:hover,[data-testid="stPlotlyChart"]:hover{box-shadow:0 10px 26px rgba(20,36,61,.08);border-color:#cbd8e6}
.stButton>button,.stDownloadButton>button{min-height:2.55rem;transition:all .16s ease}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-1px);box-shadow:0 7px 18px rgba(20,36,61,.13)}
button:focus-visible,input:focus-visible{outline:3px solid rgba(22,135,127,.35)!important;outline-offset:2px}
</style>
""",unsafe_allow_html=True)

def section(kicker,title,copy):
    st.markdown(f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div><div class="section-copy">{copy}</div>',unsafe_allow_html=True)

def style_chart(fig,height=350):
    fig.update_layout(template="plotly_white",height=height,margin=dict(l=12,r=12,t=55,b=12),
        paper_bgcolor="rgba(255,255,255,0)",plot_bgcolor="rgba(255,255,255,0)",
        font=dict(family="Arial, sans-serif",color="#53647a",size=12),
        title=dict(font=dict(size=14,color="#1d2c43"),x=.02,xanchor="left"))
    fig.update_xaxes(showgrid=False,linecolor="#e6ebf2")
    fig.update_yaxes(gridcolor="#edf1f6",zeroline=False)
    return fig

required=["test_scored_transactions.csv.gz","model_comparison.csv","triage_strategy_comparison.csv","permutation_importance.csv","feature_drift.csv","subgroup_screening.csv","run_summary.json","fraud_by_channel.csv","monthly_fraud_trend.csv"]
if not all((OUT/name).exists() for name in required):
    with st.spinner("Preparing the reproducible synthetic transaction analysis. The first run may take a few minutes..."):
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
    st.markdown("## 🏦 RISK INTELLIGENCE")
    st.caption("Transaction audit and fraud-risk laboratory")
    st.divider()
    threshold=st.slider("Exploratory model threshold",.01,.99,float(row["test_threshold"]),.01)
    st.caption("Exploratory threshold only. The validation-selected threshold remains recorded in the evaluation results.")
    st.divider()
    st.markdown("[GitHub repository ↗](https://github.com/trevorsixey-svg/banking-audit-fraud-detection)")

scored["exploratory_model_flag"]=(scored["fraud_probability"]>=threshold).astype(int)
scored["exploratory_review_flag"]=((scored.exploratory_model_flag==1)|(scored.rule_flag==1)).astype(int)
scored["exploratory_priority"]=np.select([scored.fraud_probability>=.20,scored.exploratory_model_flag==1,scored.rule_flag==1],["High","Elevated","Rule review"],default="Routine")
review=scored[scored.exploratory_review_flag==1].sort_values("fraud_probability",ascending=False)

st.markdown("""<section class="hero"><div class="eyebrow">FINANCIAL CRIME ANALYTICS · APPLIED MACHINE LEARNING</div><h1>Banking Transaction<br>Audit &amp; Fraud-Risk Intelligence</h1><p>A transaction-monitoring workbench combining rare-event modelling, transparent audit rules, cost-aware alerting, model diagnostics and investigator review prioritisation.</p></section>""",unsafe_allow_html=True)
section("Portfolio snapshot","Transaction risk overview","Synthetic card-transaction data · Chronological holdout evaluation · Human-review workflow")
m=st.columns(4)
m[0].metric("Test transactions",f"{len(scored):,}")
m[1].metric("Synthetic positive rate",f"{scored.is_fraud.mean():.2%}")
m[2].metric("Selected model",selected)
m[3].metric("Test PR-AUC",f"{row.test_pr_auc:.3f}")
st.warning("All records and labels are synthetic. A model score or rule hit is a prioritisation signal, not proof of fraud. Do not use this demonstration to block cards, deny services or make adverse decisions.")

with st.sidebar:
    st.markdown("### WORKSPACE NAVIGATION")
    page=st.radio("Navigate",["Command centre","Model performance","Investigation queue","Audit rules","Risk monitoring","Research & exports"],label_visibility="collapsed")
    st.divider()
    st.caption("DEMO ENVIRONMENT")
    st.markdown("**Synthetic transaction dataset**")
    st.caption(f"{len(scored):,} held-out transactions · Seed 42")
    st.progress(float(min(max(threshold,0.01),0.99)),text=f"Exploratory threshold · {threshold:.0%}")

if page=="Command centre":
    section("01 / Command centre","Transaction intelligence overview","A consolidated view of transaction patterns, alert strategy and model-led investigation signals.")
    a,b=st.columns([1.15,.85])
    with a:
        st.plotly_chart(style_chart(px.bar(channel,x="channel",y="fraud_rate",color="channel",title="Positive-label rate by channel",color_discrete_sequence=["#315b91","#16877f","#d69e36","#7b6ca8"])),use_container_width=True)
    with b:
        st.plotly_chart(style_chart(px.bar(triage,x="strategy",y=["precision","recall","f1"],barmode="group",title="Precision, recall and F1 by triage strategy",color_discrete_sequence=["#315b91","#16877f","#d69e36"])),use_container_width=True)
    section("Decision support","Review strategy comparison","Compare model-only, rules-only and combined review approaches using the pipeline's recorded evaluation outputs.")
    st.dataframe(triage.round(3),use_container_width=True,hide_index=True)
elif page=="Model performance":
    section("02 / Model laboratory","Predictive performance and diagnostics","Compare rare-event ranking quality and validation-set feature contribution.")
    st.dataframe(comparison.round(4),use_container_width=True,hide_index=True)
    a,b=st.columns(2)
    a.plotly_chart(style_chart(px.bar(comparison,x="model",y="test_pr_auc",color="model",title="Test precision–recall performance",color_discrete_sequence=["#315b91","#16877f","#d69e36"])),use_container_width=True)
    b.plotly_chart(style_chart(px.bar(comparison,x="model",y="test_roc_auc",color="model",title="Test ROC-AUC",color_discrete_sequence=["#315b91","#16877f","#d69e36"])),use_container_width=True)
    imp=px.bar(importance.head(15).sort_values("importance_mean"),x="importance_mean",y="feature",orientation="h",error_x="importance_std",title="Validation-set permutation importance",color_discrete_sequence=["#315b91"])
    st.plotly_chart(style_chart(imp,460),use_container_width=True)
    st.caption("Permutation importance is a predictive diagnostic, not a causal explanation.")
elif page=="Investigation queue":
    section("03 / Investigator workspace","Prioritised transaction review","Filter model and rule alerts to inspect synthetic transactions for manual investigation.")
    c=st.columns(3)
    c[0].metric("Transactions in review queue",f"{len(review):,}")
    c[1].metric("Model alerts",f"{int(scored.exploratory_model_flag.sum()):,}")
    c[2].metric("Rule alerts",f"{int(scored.rule_flag.sum()):,}")
    priorities=st.multiselect("Priority",["High","Elevated","Rule review","Routine"],default=["High","Elevated","Rule review"])
    shown=review[review.exploratory_priority.isin(priorities)]
    cols=["transaction_id","transaction_time","amount","channel","merchant_category","fraud_probability","rule_reason_codes","exploratory_priority"]
    st.dataframe(shown[cols].head(500),use_container_width=True,hide_index=True)
    st.download_button("Export filtered investigation queue",shown[cols].to_csv(index=False).encode(),"transaction_review_queue.csv","text/csv")
elif page=="Audit rules":
    section("04 / Explainability","Transparent audit rulebook","Inspect the deterministic signals that complement the statistical model.")
    rules=pd.DataFrame([("R001","High-value transaction","Amount >= 2,000"),("R002","Overnight high-value transaction","Amount >= 700 and time 23:00-04:00"),("R003","Cross-border card-not-present","International and card not present"),("R004","High one-hour velocity","At least six transactions in one hour"),("R005","Multiple recent failed attempts","At least two failed attempts in 24 hours"),("R006","New device with elevated merchant risk","Device age <= 3 days and merchant risk >= 0.65"),("R007","Long-distance international","Distance >= 800 km and international")],columns=["Rule ID","Description","Illustrative trigger"])
    st.dataframe(rules,use_container_width=True,hide_index=True)
    st.info("Rules are transparent prioritisation aids, not fraud determinations.")
elif page=="Risk monitoring":
    section("05 / Risk observability","Feature drift and subgroup screening","Review distribution shifts and descriptive model performance across selected groups.")
    st.plotly_chart(style_chart(px.bar(drift,x="feature",y="population_stability_index",color="screening_level",title="Feature drift screening (PSI)",color_discrete_sequence=["#16877f","#d69e36","#c44e52"]),400),use_container_width=True)
    st.dataframe(drift.round(4),use_container_width=True,hide_index=True)
    dimension=st.selectbox("Subgroup dimension",sorted(subgroup.dimension.unique()))
    subset=subgroup[subgroup.dimension==dimension]
    st.dataframe(subset.round(4),use_container_width=True,hide_index=True)
    st.warning("Subgroup metrics are descriptive screening diagnostics, not fairness certification.")
else:
    section("06 / Research library","Methodology, evidence and exports","Inspect reproducibility assumptions and download generated analytical artefacts.")
    with st.expander("Run summary and experimental assumptions"):
        st.json(summary)
    report=(OUT/"analysis_report.md").read_text()
    st.markdown(report)
    st.download_button("Download analysis report",report,"analysis_report.md","text/markdown")
    for filename in ["model_comparison.csv","triage_strategy_comparison.csv","permutation_importance.csv","feature_drift.csv","subgroup_screening.csv"]:
        st.download_button(f"Download {filename}",(OUT/filename).read_bytes(),filename,"text/csv")
st.markdown('<div class="footer"><strong>Banking Transaction Audit &amp; Fraud-Risk Intelligence</strong> · Portfolio demonstration v1.1.0<br>Synthetic data only · Human review required</div>',unsafe_allow_html=True)

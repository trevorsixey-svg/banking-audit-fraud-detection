"""Streamlit command centre for the synthetic banking transaction-risk project."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st
from src.pipeline import run_pipeline
from src.rules import RULES

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"

# Branded Plotly template used by all analytical charts.
_modern_template = copy.deepcopy(pio.templates["plotly_white"])
_modern_template.layout.update(
    paper_bgcolor="rgba(255,255,255,0)",
    plot_bgcolor="rgba(255,255,255,0)",
    font={"family": "DM Sans, Inter, sans-serif", "size": 12, "color": "#526176"},
    colorway=["#D8AC58", "#1E3A5F", "#27A9C0", "#D8AC58", "#9278D6", "#5E9F84"],
    title={
        "font": {"family": "Manrope, DM Sans, sans-serif", "size": 16, "color": "#17243A"},
        "x": 0.025,
        "xanchor": "left",
    },
    xaxis={
        "showgrid": True,
        "gridcolor": "#E8EEF5",
        "zeroline": False,
        "linecolor": "#DCE5EE",
        "ticks": "outside",
        "tickfont": {"color": "#718096", "size": 11},
    },
    yaxis={
        "showgrid": True,
        "gridcolor": "#E8EEF5",
        "zeroline": False,
        "linecolor": "#DCE5EE",
        "ticks": "outside",
        "tickfont": {"color": "#718096", "size": 11},
    },
    legend={"bgcolor": "rgba(255,255,255,0)", "font": {"size": 11, "color": "#526176"}},
    hoverlabel={
        "bgcolor": "#14243A",
        "bordercolor": "#D8AC58",
        "font": {"color": "#F8FAFC", "family": "DM Sans, sans-serif", "size": 12},
    },
    margin={"l": 48, "r": 24, "t": 62, "b": 46},
)
pio.templates["portfolio_modern"] = _modern_template
pio.templates.default = "portfolio_modern"

st.set_page_config(page_title="Banking Risk Intelligence",page_icon="🏦",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url("https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700&display=swap");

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

/* Premium product-shell design system */
:root{
  --brand-accent:#D8AC58;
  --brand-accent-rgb:216,172,88;
  --brand-dark:#101C2D;
  --brand-mid:#203D54;
  --brand-deep:#126B62;
}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{
  background:
    radial-gradient(ellipse at 92% 0%,rgba(216,172,88,.075),transparent 31%),
    linear-gradient(180deg,#f8faff 0%,#f2f5fa 100%)!important;
}
[data-testid="stHeader"]{background:rgba(248,250,255,.78)!important;backdrop-filter:blur(14px)}
.block-container{max-width:1580px!important;padding-top:1.15rem!important;padding-bottom:3.2rem!important}
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#101C2D 0%,#203D54 58%,#126B62 100%)!important;
  border-right:1px solid rgba(255,255,255,.08)!important;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{background:transparent!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:#d9e4f2!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong{color:#fff!important}
[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.12)!important}
.product-brand{
  display:flex;align-items:center;gap:12px;padding:13px 12px;margin:0 0 15px;
  border:1px solid rgba(255,255,255,.13);border-radius:16px;
  background:linear-gradient(135deg,rgba(255,255,255,.11),rgba(255,255,255,.035));
  box-shadow:0 12px 28px rgba(0,0,0,.12)
}
.product-mark{
  display:grid;place-items:center;flex:0 0 42px;height:42px;border-radius:13px;
  color:#fff;font-size:22px;font-weight:800;
  background:linear-gradient(145deg,var(--brand-accent),var(--brand-deep));
  box-shadow:0 7px 18px rgba(216,172,88,.25)
}
.product-copy{display:flex;flex:1;min-width:0;flex-direction:column;gap:3px}
.product-copy strong{font-size:.78rem;letter-spacing:.09em;line-height:1.2;color:#fff}
.product-copy span{font-size:.62rem;letter-spacing:.12em;text-transform:uppercase;color:#aebed1}
.product-index{font-size:.7rem;font-weight:800;color:#cbd8e8;border-left:1px solid rgba(255,255,255,.14);padding-left:10px}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]{gap:6px}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label{
  width:100%;padding:9px 11px;border:1px solid transparent;border-radius:11px;
  background:rgba(255,255,255,.035);transition:all .16s ease
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:hover{
  background:rgba(255,255,255,.09);border-color:rgba(255,255,255,.1)
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:has(input:checked){
  background:linear-gradient(100deg,rgba(216,172,88,.28),rgba(255,255,255,.075));
  border-color:rgba(216,172,88,.48);box-shadow:inset 3px 0 0 var(--brand-accent)
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p{font-size:.84rem;font-weight:620;color:#dce8f5!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p{color:#fff!important}
[data-testid="stSidebar"] [data-baseweb="select"]>div{
  background:rgba(255,255,255,.09)!important;border-color:rgba(255,255,255,.18)!important;color:#fff!important
}
[data-testid="stSidebar"] [data-baseweb="select"] input{color:#fff!important}
[data-testid="stSidebar"] .stButton>button{
  border:1px solid rgba(255,255,255,.18)!important;border-radius:11px!important;
  background:rgba(255,255,255,.085)!important;color:#f7fbff!important;font-weight:680;
  transition:all .16s ease
}
[data-testid="stSidebar"] .stButton>button:hover{
  background:rgba(216,172,88,.22)!important;border-color:rgba(216,172,88,.48)!important;
  transform:translateY(-1px)
}
.hero{
  position:relative;isolation:isolate;overflow:hidden;
  border:1px solid rgba(255,255,255,.12)!important;border-radius:25px!important;
  padding:2.35rem 2.55rem!important;
  background:
    radial-gradient(circle at 83% 22%,rgba(216,172,88,.34),transparent 27%),
    linear-gradient(118deg,#101C2D 0%,#203D54 58%,#126B62 100%)!important;
  box-shadow:0 22px 55px rgba(17,31,53,.18)!important;
}
.hero:before{
  content:"";position:absolute;inset:0;z-index:-1;pointer-events:none;opacity:.18;
  background-image:linear-gradient(rgba(255,255,255,.22) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.22) 1px,transparent 1px);
  background-size:34px 34px;mask-image:linear-gradient(90deg,transparent 5%,#000 100%)
}
.hero:after{
  content:"";position:absolute;z-index:-1;width:310px;height:310px;right:-95px;top:-180px;
  border:1px solid rgba(255,255,255,.23);border-radius:50%;
  box-shadow:0 0 0 32px rgba(255,255,255,.045),0 0 0 70px rgba(255,255,255,.025)
}
.hero h1{font-size:clamp(2.25rem,4.5vw,3.55rem)!important;letter-spacing:-.055em!important;line-height:1.02!important;color:#fff!important}
.hero p{font-size:.98rem!important;max-width:900px!important;color:#e5eef8!important}
.hero .eyebrow{font-size:.68rem!important;letter-spacing:.19em!important;color:#c8dcf3!important}
.section-title{font-size:1.5rem!important;letter-spacing:-.04em!important;font-weight:790!important}
.section-copy{font-size:.92rem!important;line-height:1.55!important;color:#697b91!important}
.section-kicker{letter-spacing:.17em!important;font-size:.67rem!important;color:var(--brand-accent)!important}
[data-testid="stMetric"]{
  position:relative;overflow:hidden;background:linear-gradient(180deg,#fff 0%,#fbfcff 100%)!important;
  border:1px solid #e1e8f1!important;border-radius:17px!important;padding:17px 18px!important;
  box-shadow:0 8px 22px rgba(22,42,70,.055)!important;transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease
}
[data-testid="stMetric"]:before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:linear-gradient(180deg,var(--brand-accent),var(--brand-deep))}
[data-testid="stMetric"]:hover{transform:translateY(-2px);box-shadow:0 15px 30px rgba(22,42,70,.1)!important;border-color:#cbd8e8!important}
[data-testid="stMetricLabel"] p{font-size:.76rem!important;font-weight:680!important;color:#708096!important}
[data-testid="stMetricValue"]{font-size:1.65rem!important;font-weight:790!important;letter-spacing:-.04em;color:#15263d!important}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{
  background:#fff!important;border:1px solid #e2e9f1!important;border-radius:17px!important;
  padding:9px!important;box-shadow:0 7px 20px rgba(22,42,70,.04)!important
}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:7px;border-bottom:1px solid #e3eaf2}
[data-testid="stTabs"] button[role="tab"]{border-radius:10px 10px 0 0;font-weight:680;padding:.75rem 1rem}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:var(--brand-accent)!important;border-bottom-color:var(--brand-accent)!important}
div[data-testid="stExpander"]{background:#fff;border:1px solid #e2e9f1;border-radius:13px;overflow:hidden}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,[data-testid="stTextArea"] textarea{
  border-radius:10px!important;border-color:#dbe4ee!important;background:#fff!important
}
[data-baseweb="select"]>div{border-radius:10px!important;border-color:#dbe4ee!important}
.stButton>button,.stDownloadButton>button{
  min-height:2.65rem;border-radius:11px!important;font-weight:720!important;
  transition:transform .16s ease,box-shadow .16s ease,filter .16s ease
}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(110deg,var(--brand-accent),var(--brand-deep))!important;
  color:#fff!important;border:0!important;box-shadow:0 7px 18px rgba(216,172,88,.2)!important
}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{
  filter:brightness(1.06);transform:translateY(-1px);box-shadow:0 11px 24px rgba(216,172,88,.26)!important
}
.stDownloadButton>button{background:#fff!important;border:1px solid #d9e3ee!important;color:#304761!important}
.stDownloadButton>button:hover{border-color:var(--brand-accent)!important;transform:translateY(-1px)}
[data-testid="stAlert"]{border-radius:13px!important}
[data-testid="stProgressBar"]>div>div{background:linear-gradient(90deg,var(--brand-accent),var(--brand-deep))!important}
.footer{border-top:1px solid #e0e7f0;margin-top:2.2rem;padding-top:1.15rem;color:#75849a;font-size:.78rem}
button:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid rgba(216,172,88,.34)!important;outline-offset:2px}
@media(max-width:900px){.block-container{padding-left:1rem!important;padding-right:1rem!important}.hero{padding:1.65rem!important}}
@media(max-width:600px){.block-container{padding-top:.75rem!important}.hero{border-radius:17px!important;padding:1.35rem!important}.hero h1{font-size:2rem!important}.section-title{font-size:1.2rem!important}[data-testid="stMetric"]{padding:11px!important}}


/* Modern product refinement: typography, surfaces, motion and responsive spacing */
html,body,[class*="css"]{font-family:"DM Sans","Inter",system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif!important}
h1,h2,h3,h4,[data-testid="stMetricValue"]{font-family:"Manrope","DM Sans",sans-serif!important}
[data-testid="stMain"]{background-image:radial-gradient(ellipse at 5% 18%,rgba(216,172,88,.045),transparent 28%)}
.product-topbar{
  position:relative;display:flex;align-items:center;justify-content:space-between;gap:14px;
  overflow:hidden;padding:11px 15px;margin:0 0 15px;border:1px solid rgba(218,228,240,.92);
  border-radius:16px;background:rgba(255,255,255,.78);
  box-shadow:0 8px 24px rgba(18,38,63,.045);backdrop-filter:blur(18px)
}
.product-topbar:after{content:"";position:absolute;right:-45px;top:-85px;width:180px;height:180px;border-radius:50%;background:radial-gradient(circle,rgba(216,172,88,.12),transparent 68%);pointer-events:none}
.product-topbar__left{display:flex;align-items:center;gap:11px;min-width:0}
.product-topbar__mark{display:grid;place-items:center;width:34px;height:34px;flex:0 0 34px;border-radius:11px;color:#fff;font-size:18px;font-weight:800;background:linear-gradient(145deg,#D8AC58,#D8AC5899);box-shadow:0 5px 14px rgba(216,172,88,.22)}
.product-topbar__identity{display:flex;flex-direction:column;gap:2px;min-width:0}
.product-topbar__identity strong{font-size:.72rem;letter-spacing:.1em;color:#182b43;line-height:1.2}
.product-topbar__identity small{font-size:.62rem;letter-spacing:.105em;text-transform:uppercase;color:#8290a3;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.product-topbar__right{display:flex;align-items:center;gap:10px;z-index:1}
.product-topbar__tag{display:inline-flex;align-items:center;gap:7px;border:1px solid rgba(216,172,88,.2);border-radius:999px;padding:6px 10px;background:rgba(216,172,88,.07);font-size:.61rem;font-weight:800;letter-spacing:.1em;color:#3d526b;white-space:nowrap}
.product-topbar__dot{width:6px;height:6px;border-radius:50%;background:#D8AC58;box-shadow:0 0 0 4px rgba(216,172,88,.12)}
.product-topbar__index{font-size:.62rem;font-weight:800;letter-spacing:.1em;color:#8a97a8;white-space:nowrap}
.hero{transition:box-shadow .22s ease,transform .22s ease}
.hero:hover{box-shadow:0 25px 62px rgba(17,31,53,.21)!important}
.hero h1{font-family:"Manrope","DM Sans",sans-serif!important}
.hero .chips span,.hero .hero-chip{backdrop-filter:blur(10px);transition:background .16s ease,border-color .16s ease,transform .16s ease}
.hero .chips span:hover,.hero .hero-chip:hover{background:rgba(255,255,255,.16);border-color:rgba(255,255,255,.36);transform:translateY(-1px)}
.section-title{font-family:"Manrope","DM Sans",sans-serif!important}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:17px!important;border-color:#e1e8f1!important;background:rgba(255,255,255,.7)!important}
[data-testid="stForm"]{padding:16px 17px!important;border:1px solid #e2e9f1!important;border-radius:17px!important;background:rgba(255,255,255,.76)!important;box-shadow:0 7px 22px rgba(22,42,70,.035)!important}
[data-testid="stPlotlyChart"]{transition:transform .18s ease,box-shadow .18s ease}
[data-testid="stPlotlyChart"]:hover{transform:translateY(-1px);box-shadow:0 13px 28px rgba(22,42,70,.075)!important}
[data-testid="stDataFrame"]{overflow:hidden}
[data-testid="stDataFrame"] iframe{border-radius:11px}
[data-testid="stTabs"] button[role="tab"]{transition:color .16s ease,background .16s ease}
[data-testid="stTabs"] button[role="tab"]:hover{background:rgba(216,172,88,.055)}
[data-testid="stExpander"] summary{font-weight:650}
.stButton>button,.stDownloadButton>button{letter-spacing:.005em}
.stButton>button:active,.stDownloadButton>button:active{transform:translateY(1px) scale(.995)}
[data-testid="stFileUploader"] section{border-radius:14px;border-color:#d7e2ed;background:rgba(255,255,255,.72)}
[data-testid="stAlert"]{box-shadow:0 4px 14px rgba(22,42,70,.035)}
[data-testid="stCaptionContainer"] p{letter-spacing:.005em}
@media(max-width:760px){
 .product-topbar{align-items:flex-start;padding:10px 11px}
 .product-topbar__right{flex-direction:column;align-items:flex-end;gap:5px}
 .product-topbar__index{font-size:.55rem}
 .product-topbar__tag{font-size:.55rem;padding:5px 8px}
 .product-topbar__identity small{max-width:180px}
}
@media(prefers-reduced-motion:reduce){
 *,*::before,*::after{scroll-behavior:auto!important;transition:none!important;animation:none!important}
}


/* GradeHelperAI-inspired premium product experience */
:root{
  --gh-navy:#123B70;
  --gh-blue:#2878D0;
  --gh-blue-deep:#1E5FA8;
  --gh-gold:#F4A62A;
  --gh-ink:#26384D;
  --gh-muted:#697B90;
  --gh-line:#E3EBF4;
  --gh-canvas:#F4F7FB;
}
html,body,[class*="css"]{font-family:"DM Sans",Inter,Arial,sans-serif!important}
h1,h2,h3,h4,[data-testid="stMarkdownContainer"] h1,[data-testid="stMarkdownContainer"] h2,[data-testid="stMarkdownContainer"] h3{font-family:"Manrope","DM Sans",sans-serif!important;letter-spacing:-.025em}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{
  background:radial-gradient(ellipse at 92% 0%,rgba(40,120,208,.055),transparent 30%),linear-gradient(180deg,#F8FBFF 0%,var(--gh-canvas) 100%)!important;
  color:var(--gh-ink)!important;
}
[data-testid="stHeader"]{background:rgba(248,251,255,.88)!important;border-bottom:1px solid rgba(227,235,244,.72)!important;backdrop-filter:blur(14px)}
.block-container{max-width:1560px!important;padding:1.25rem clamp(1rem,2.2vw,2.15rem) 3.2rem!important}
[data-testid="stSidebar"]{
  background:#FFFFFF!important;
  border-right:1px solid var(--gh-line)!important;
  box-shadow:8px 0 24px rgba(18,59,112,.035)!important;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{background:#FFFFFF!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li{
  color:var(--gh-ink)!important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:var(--gh-muted)!important}
[data-testid="stSidebar"] hr{border-color:var(--gh-line)!important}
[data-testid="stSidebar"] .product-brand{
  background:linear-gradient(135deg,#FFFFFF 0%,#F4F8FD 100%)!important;
  border:1px solid var(--gh-line)!important;
  border-radius:16px!important;
  box-shadow:0 8px 22px rgba(18,59,112,.055)!important;
}
[data-testid="stSidebar"] .product-mark{
  background:linear-gradient(145deg,var(--gh-blue),var(--gh-navy))!important;
  color:#FFFFFF!important;
  box-shadow:0 7px 18px rgba(40,120,208,.22)!important;
}
[data-testid="stSidebar"] .product-copy strong{color:var(--gh-navy)!important;font-family:"Manrope","DM Sans",sans-serif!important}
[data-testid="stSidebar"] .product-copy span{color:var(--gh-muted)!important}
[data-testid="stSidebar"] .product-index{color:var(--gh-blue)!important;border-left-color:var(--gh-line)!important}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]{gap:5px!important}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label{
  width:100%!important;
  padding:9px 11px!important;
  margin:1px 0!important;
  border:1px solid transparent!important;
  border-radius:11px!important;
  background:transparent!important;
  transition:background .16s ease,border-color .16s ease,transform .16s ease!important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:hover{
  background:#F4F8FD!important;border-color:#E5EEF8!important;transform:translateX(1px)
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"]>label:has(input:checked){
  background:#EAF3FF!important;
  border-color:#D7E8FA!important;
  box-shadow:inset 3px 0 0 var(--gh-blue)!important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p{color:#52677F!important;font-size:.84rem!important;font-weight:620!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p{color:var(--gh-navy)!important;font-weight:760!important}
[data-testid="stSidebar"] [data-baseweb="select"]>div{
  background:#FFFFFF!important;border:1px solid #DCE6F0!important;border-radius:10px!important;color:var(--gh-ink)!important
}
[data-testid="stSidebar"] .stButton>button,
[data-testid="stSidebar"] .stDownloadButton>button{
  background:#F1F6FC!important;color:var(--gh-navy)!important;border:1px solid #D7E5F4!important;border-radius:11px!important;font-weight:700!important
}
[data-testid="stSidebar"] .stButton>button:hover,
[data-testid="stSidebar"] .stDownloadButton>button:hover{
  background:#E6F1FD!important;border-color:#BFD7F1!important;box-shadow:0 6px 16px rgba(40,120,208,.10)!important
}
.hero{
  position:relative!important;isolation:isolate!important;overflow:hidden!important;
  border:1px solid rgba(255,255,255,.22)!important;border-radius:24px!important;
  padding:2.15rem 2.35rem!important;margin-bottom:1.15rem!important;
  background:radial-gradient(circle at 88% 18%,rgba(244,166,42,.22),transparent 24%),linear-gradient(118deg,#123B70 0%,#1D5794 66%,#2878D0 115%)!important;
  box-shadow:0 18px 42px rgba(18,59,112,.15)!important;
}
.hero .eyebrow{color:#F8D99F!important;font-weight:800!important;letter-spacing:.16em!important}
.hero h1{font-family:"Manrope","DM Sans",sans-serif!important;color:#FFFFFF!important;letter-spacing:-.045em!important;line-height:1.08!important}
.hero p{color:#E5EFFA!important;line-height:1.68!important}
.hero .chips span,.hero .hero-chip{border-color:rgba(255,255,255,.25)!important;background:rgba(255,255,255,.09)!important;backdrop-filter:blur(10px)}
.product-topbar{
  background:rgba(255,255,255,.94)!important;border:1px solid var(--gh-line)!important;border-radius:15px!important;
  box-shadow:0 7px 20px rgba(18,59,112,.045)!important;
}
.product-topbar__mark{background:linear-gradient(145deg,var(--gh-blue),var(--gh-navy))!important;color:#FFFFFF!important}
.product-topbar__identity strong{color:var(--gh-navy)!important}
.product-topbar__identity small{color:var(--gh-muted)!important}
.section-kicker,.kicker{color:var(--gh-blue)!important;letter-spacing:.14em!important}
.section-title{font-family:"Manrope","DM Sans",sans-serif!important;color:var(--gh-navy)!important}
.section-copy{color:var(--gh-muted)!important}
[data-testid="stMetric"]{
  background:#FFFFFF!important;border:1px solid var(--gh-line)!important;border-radius:17px!important;
  padding:15px 17px!important;box-shadow:0 5px 17px rgba(18,59,112,.045)!important;
  transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease!important;
}
[data-testid="stMetric"]:hover{
  transform:translateY(-2px);border-color:#C9DDF2!important;box-shadow:0 12px 26px rgba(18,59,112,.085)!important
}
[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] p{color:var(--gh-muted)!important;font-weight:650!important}
[data-testid="stMetricValue"]{color:var(--gh-navy)!important;font-family:"Manrope","DM Sans",sans-serif!important;font-weight:800!important}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"],[data-testid="stTable"]{
  background:#FFFFFF!important;border:1px solid var(--gh-line)!important;border-radius:16px!important;
  box-shadow:0 5px 18px rgba(18,59,112,.035)!important;
}
[data-testid="stTabs"] [data-baseweb="tab-list"]{
  gap:6px!important;padding:5px!important;background:#EAF1F8!important;border:0!important;border-radius:13px!important
}
[data-testid="stTabs"] button[role="tab"]{
  border:0!important;border-radius:9px!important;padding:.62rem .95rem!important;
  color:#60758C!important;font-weight:680!important;transition:background .16s ease,color .16s ease!important
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{
  background:#FFFFFF!important;color:var(--gh-navy)!important;box-shadow:0 2px 8px rgba(18,59,112,.09)!important
}
.stButton>button,.stDownloadButton>button{
  min-height:2.55rem!important;border-radius:11px!important;font-weight:700!important;
  border:1px solid #D5E4F3!important;background:#F1F6FC!important;color:var(--gh-navy)!important;
  transition:transform .16s ease,box-shadow .16s ease,background .16s ease!important
}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(110deg,#2878D0,#1F5FA8)!important;color:#FFFFFF!important;border:0!important;
  box-shadow:0 7px 18px rgba(40,120,208,.19)!important
}
.stButton>button:hover,.stDownloadButton>button:hover{
  transform:translateY(-1px)!important;box-shadow:0 8px 19px rgba(18,59,112,.12)!important;border-color:#BFD6EE!important
}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{
  background:linear-gradient(110deg,#1F6CBF,#174F91)!important;color:#FFFFFF!important
}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,[data-baseweb="select"]>div{
  border-radius:10px!important;border-color:#D9E4EF!important;background:#FFFFFF!important
}
[data-testid="stTextInput"] input:focus,[data-testid="stTextArea"] textarea:focus,[data-testid="stNumberInput"] input:focus{
  border-color:var(--gh-blue)!important;box-shadow:0 0 0 3px rgba(40,120,208,.12)!important
}
div[data-testid="stExpander"],[data-testid="stForm"]{
  background:#FFFFFF!important;border:1px solid var(--gh-line)!important;border-radius:14px!important
}
.notice,.callout{
  border:1px solid #D7E7F7!important;background:#EEF6FF!important;color:#31516F!important;border-radius:13px!important
}
.footer{border-top:1px solid var(--gh-line)!important;color:var(--gh-muted)!important}
button:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid rgba(40,120,208,.30)!important;outline-offset:2px}
@media(max-width:900px){
  .block-container{padding-left:1rem!important;padding-right:1rem!important}
  .hero{padding:1.55rem!important;border-radius:18px!important}
}
@media(max-width:600px){
  .block-container{padding-top:.8rem!important}
  .hero h1{font-size:1.95rem!important}
  .section-title{font-size:1.2rem!important}
  [data-testid="stMetric"]{padding:11px!important}
  [data-testid="stTabs"] [data-baseweb="tab-list"]{overflow-x:auto!important}
}
@media(prefers-reduced-motion:reduce){
  *,*::before,*::after{scroll-behavior:auto!important;transition:none!important;animation:none!important}
}


/* Accessibility contrast repair: keep every label readable on the light workspace. */
:root{
  --gh-ink:#1f2f43;
  --gh-muted:#53657a;
  --gh-subtle:#5d6f83;
}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{
  color:#26384d!important;
}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] *,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *{
  color:#53657a!important;
  opacity:1!important;
  filter:none!important;
}
[data-testid="stSidebar"]{
  background:#ffffff!important;
  color:#26384d!important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] label p,
[data-testid="stSidebar"] [data-testid="stRadio"] label p,
[data-testid="stSidebar"] [data-testid="stSlider"] label,
[data-testid="stSidebar"] [data-testid="stNumberInput"] label,
[data-testid="stSidebar"] [data-testid="stSelectbox"] label,
[data-testid="stSidebar"] [data-testid="stTextInput"] label{
  color:#33465c!important;
  opacity:1!important;
}
[data-testid="stSidebar"] .product-copy strong{
  color:#123b70!important;
}
[data-testid="stSidebar"] .product-copy span{
  color:#53657a!important;
  opacity:1!important;
}
[data-testid="stSidebar"] .product-index{
  color:#2878d0!important;
}
[data-testid="stSidebar"] .product-mark{
  color:#ffffff!important;
}
[data-testid="stSidebar"] [data-baseweb="select"]>div{
  background:#ffffff!important;
  border-color:#d6e1ec!important;
  color:#26384d!important;
}
[data-testid="stSidebar"] [data-baseweb="select"] *{
  color:#26384d!important;
}
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea{
  color:#26384d!important;
  -webkit-text-fill-color:#26384d!important;
}
[data-testid="stSidebar"] input::placeholder,
[data-testid="stSidebar"] textarea::placeholder{
  color:#718096!important;
  -webkit-text-fill-color:#718096!important;
  opacity:1!important;
}
/* Primary actions always use white text on a saturated blue surface. */
.stButton>button[kind="primary"],
.stButton>button[data-testid*="primary"],
.stFormSubmitButton>button[kind="primary"],
.stFormSubmitButton>button[data-testid*="primary"],
[data-testid="stBaseButton-primary"],
button[data-testid*="BaseButton-primary"],
[data-testid="stSidebar"] .stButton>button[kind="primary"],
[data-testid="stSidebar"] .stButton>button[data-testid*="primary"]{
  background:linear-gradient(110deg,#2878d0,#174f91)!important;
  color:#ffffff!important;
  -webkit-text-fill-color:#ffffff!important;
  border:1px solid transparent!important;
  font-weight:750!important;
}
.stButton>button[kind="primary"] *,
.stButton>button[data-testid*="primary"] *,
.stFormSubmitButton>button[kind="primary"] *,
[data-testid="stBaseButton-primary"] *,
button[data-testid*="BaseButton-primary"] *{
  color:inherit!important;
  -webkit-text-fill-color:inherit!important;
}
.stButton>button[kind="primary"]:hover,
.stButton>button[data-testid*="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover{
  background:linear-gradient(110deg,#1f6bbd,#123f78)!important;
  color:#ffffff!important;
}
/* Secondary buttons remain pale with dark, readable labels. */
.stButton>button:not([kind="primary"]):not([data-testid*="primary"]),
.stDownloadButton>button,
.stFormSubmitButton>button:not([kind="primary"]):not([data-testid*="primary"]){
  color:#23466b!important;
  -webkit-text-fill-color:#23466b!important;
}
.stButton>button:not([kind="primary"]):not([data-testid*="primary"]) *,
.stDownloadButton>button *,
.stFormSubmitButton>button:not([kind="primary"]):not([data-testid*="primary"]) *{
  color:inherit!important;
  -webkit-text-fill-color:inherit!important;
}
/* Form values, placeholders, dropdowns, radios and checkboxes. */
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stTimeInput"] input,
[data-baseweb="select"]>div{
  color:#26384d!important;
  -webkit-text-fill-color:#26384d!important;
  opacity:1!important;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder,
[data-testid="stNumberInput"] input::placeholder{
  color:#718096!important;
  -webkit-text-fill-color:#718096!important;
  opacity:1!important;
}
[data-testid="stRadio"] label,
[data-testid="stRadio"] label p,
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] label p,
[data-testid="stSelectbox"] label,
[data-testid="stMultiSelect"] label,
[data-testid="stSlider"] label,
[data-testid="stNumberInput"] label,
[data-testid="stTextInput"] label,
[data-testid="stTextArea"] label{
  color:#33465c!important;
  opacity:1!important;
}
/* Tables and dataframe cells use dark text on light surfaces. */
[data-testid="stDataFrame"],
[data-testid="stTable"]{
  color:#26384d!important;
  --gdg-text-dark:#26384d;
  --gdg-text-medium:#53657a;
  --gdg-bg-cell:#ffffff;
  --gdg-bg-header:#edf3f9;
  --gdg-accent-color:#2878d0;
}
/* Alerts, expanders and code blocks have explicit foreground colours. */
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] *{
  color:#33465c!important;
  opacity:1!important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary *{
  color:#26384d!important;
}
[data-testid="stCode"] pre,
[data-testid="stCode"] code{
  color:#e7eff8!important;
}
[data-testid="stMarkdownContainer"] a{
  color:#1f65ad!important;
  text-decoration-color:rgba(31,101,173,.45);
}
[data-testid="stMarkdownContainer"] a:hover{
  color:#12477f!important;
}
[data-testid="stTabs"] button[role="tab"]{
  color:#53657a!important;
  opacity:1!important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{
  color:#123b70!important;
}


/* Final portfolio accessibility layer: explicit light-surface contrast for Streamlit widgets. */
:root { color-scheme: light; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { color: #26384D !important; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] blockquote,
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] *,
[data-testid="stMain"] label { color: #33465C !important; opacity: 1 !important; }
[data-testid="stMain"] .hero h1, [data-testid="stMain"] .hero h2,
[data-testid="stMain"] .hero h3, [data-testid="stMain"] .hero p,
[data-testid="stMain"] .hero span, [data-testid="stMain"] .hero strong,
[data-testid="stMain"] .hero small, [data-testid="stMain"] .hero li { color: #FFFFFF !important; }
[data-testid="stSidebar"], [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  background: #FFFFFF !important; color: #26384D !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
[data-testid="stSidebar"] label, [data-testid="stSidebar"] label *,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * { color: #33465C !important; opacity: 1 !important; }
[data-baseweb="select"] > div { background: #FFFFFF !important; color: #26384D !important; border-color: #D6E1EC !important; }
[data-baseweb="select"] input, [data-baseweb="select"] [role="combobox"],
[data-baseweb="select"] span, [data-baseweb="select"] div {
  color: #26384D !important; -webkit-text-fill-color: #26384D !important; opacity: 1 !important;
}
[data-baseweb="select"] svg { fill: #53657A !important; color: #53657A !important; }
[data-baseweb="popover"], [data-baseweb="popover"] > div, [data-baseweb="menu"], [role="listbox"] {
  background: #FFFFFF !important; color: #26384D !important;
}
[role="option"], [role="listbox"] [role="option"] {
  background: #FFFFFF !important; color: #26384D !important; -webkit-text-fill-color: #26384D !important; opacity: 1 !important;
}
[role="option"]:hover, [role="option"][aria-selected="true"], [role="option"][data-highlighted="true"] {
  background: #EAF3FF !important; color: #123B70 !important; -webkit-text-fill-color: #123B70 !important;
}
[role="option"] * { color: inherit !important; -webkit-text-fill-color: inherit !important; }
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea, [data-testid="stDateInput"] input,
[data-testid="stTimeInput"] input {
  background: #FFFFFF !important; color: #26384D !important; -webkit-text-fill-color: #26384D !important; border-color: #D6E1EC !important;
}
[data-testid="stTextInput"] input::placeholder, [data-testid="stNumberInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder { color: #718096 !important; -webkit-text-fill-color: #718096 !important; opacity: 1 !important; }
[data-testid="stAlert"], [data-testid="stAlert"] > div {
  background: #EEF6FF !important; color: #24425E !important; border-color: #CFE0F2 !important;
}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] *, [data-testid="stAlert"] p,
[data-testid="stAlert"] span { color: #24425E !important; -webkit-text-fill-color: #24425E !important; opacity: 1 !important; }
.notice, .callout { background: #EEF6FF !important; color: #31516F !important; border: 1px solid #D7E7F7 !important; }
.notice *, .callout * { color: #31516F !important; opacity: 1 !important; }
[data-testid="stExpander"], [data-testid="stExpander"] details, [data-testid="stForm"] { background: #FFFFFF !important; color: #26384D !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *,
[data-testid="stExpander"] [data-testid="stMarkdownContainer"],
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] * { color: #26384D !important; opacity: 1 !important; }
.stButton > button[kind="primary"], .stButton > button[data-testid*="primary"],
.stFormSubmitButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: #2878D0 !important; color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important; border-color: #2878D0 !important;
}
.stButton > button:not([kind="primary"]), .stDownloadButton > button,
.stFormSubmitButton > button:not([kind="primary"]) {
  background: #F1F6FC !important; color: #23466B !important; -webkit-text-fill-color: #23466B !important; border-color: #D5E4F3 !important;
}
.stButton > button:disabled, .stDownloadButton > button:disabled {
  background: #F1F4F7 !important; color: #718096 !important; -webkit-text-fill-color: #718096 !important;
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
  --gdg-text-dark: #26384D; --gdg-text-medium: #53657A; --gdg-bg-cell: #FFFFFF;
  --gdg-bg-header: #EDF3F9; --gdg-accent-color: #2878D0;
}


/* Portfolio-wide accessibility repair: explicit contrast for Streamlit and BaseWeb widgets. */
:root {
  color-scheme: light;
  --portfolio-ink: #26384D;
  --portfolio-muted: #53657A;
  --portfolio-surface: #FFFFFF;
  --portfolio-border: #D9E4EF;
}
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], .stApp {
  color: var(--portfolio-ink) !important;
}
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] *,
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
label {
  color: var(--portfolio-ink) !important;
  opacity: 1 !important;
}
/* Branded hero panels intentionally retain white text on dark gradients. */
.hero, .hero * { color: #FFFFFF; }
.hero p { color: #E5EFFA !important; }
.hero .eyebrow { color: #F8D99F !important; }
/* Light sidebar: readable labels, captions, radio items and controls. */
[data-testid="stSidebar"],
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  background: #FFFFFF !important;
  color: var(--portfolio-ink) !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] label *,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
  color: var(--portfolio-ink) !important;
  opacity: 1 !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
  color: var(--portfolio-muted) !important;
}
[data-testid="stSidebar"] .product-copy strong { color: #123B70 !important; }
[data-testid="stSidebar"] .product-copy span { color: #53657A !important; }
[data-testid="stSidebar"] .product-index { color: #2878D0 !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label p { color: #33465C !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p { color: #123B70 !important; }
/* Select boxes: selected value, placeholder, clear icon and dropdown options. */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-baseweb="select"] > div {
  background: #FFFFFF !important;
  color: var(--portfolio-ink) !important;
  border-color: var(--portfolio-border) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stMultiSelect"] [data-baseweb="select"] *,
[data-baseweb="select"] input,
[data-baseweb="select"] [role="combobox"] {
  color: var(--portfolio-ink) !important;
  -webkit-text-fill-color: var(--portfolio-ink) !important;
}
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
ul[role="listbox"] {
  background: #FFFFFF !important;
  color: var(--portfolio-ink) !important;
}
[data-baseweb="popover"] *,
[data-baseweb="menu"] *,
[role="listbox"] *,
[role="option"] {
  color: var(--portfolio-ink) !important;
  -webkit-text-fill-color: var(--portfolio-ink) !important;
}
[role="option"]:hover,
[role="option"][aria-selected="true"] {
  background: #EAF3FF !important;
  color: #123B70 !important;
}
/* Text inputs, numeric inputs, text areas and placeholders. */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stDateInput"] input {
  background: #FFFFFF !important;
  color: var(--portfolio-ink) !important;
  -webkit-text-fill-color: var(--portfolio-ink) !important;
  border-color: var(--portfolio-border) !important;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stNumberInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
  color: #718096 !important;
  -webkit-text-fill-color: #718096 !important;
  opacity: 1 !important;
}
/* Native Streamlit alerts: light backgrounds with readable text. */
[data-testid="stAlert"] {
  background: #EEF6FF !important;
  border: 1px solid #CFE0F2 !important;
  color: #294967 !important;
}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] *,
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
  color: #294967 !important;
  -webkit-text-fill-color: #294967 !important;
  opacity: 1 !important;
}
/* Explicit light notice/callout surfaces. */
.notice, .callout {
  background: #EEF6FF !important;
  color: #294967 !important;
  border: 1px solid #CFE0F2 !important;
}
.notice *, .callout * { color: #294967 !important; }
/* Buttons pair a defined surface with a readable foreground. */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
  background: #F1F6FC !important;
  color: #123B70 !important;
  -webkit-text-fill-color: #123B70 !important;
  border: 1px solid #D5E4F3 !important;
}
.stButton > button[kind="primary"],
.stButton > button[data-testid*="primary"],
.stFormSubmitButton > button[kind="primary"],
[data-testid="stBaseButton-primary"] {
  background: #2878D0 !important;
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
  border-color: #2878D0 !important;
}
.stButton > button:disabled,
.stDownloadButton > button:disabled {
  background: #F1F4F7 !important;
  color: #7A8796 !important;
  -webkit-text-fill-color: #7A8796 !important;
}
/* Expanders and tabs remain legible in every state. */
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary *,
[data-testid="stTabs"] button[role="tab"] {
  color: #33465C !important;
  opacity: 1 !important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  color: #123B70 !important;
}
/* Data grids use the light palette. */
[data-testid="stDataFrame"], [data-testid="stTable"] {
  --gdg-text-dark: #26384D;
  --gdg-text-medium: #53657A;
  --gdg-bg-cell: #FFFFFF;
  --gdg-bg-header: #EDF3F9;
  --gdg-accent-color: #2878D0;
}
/* Code remains intentionally dark, with light text. */
[data-testid="stCode"] pre, [data-testid="stCode"] code {
  background: #14243A !important;
  color: #E7EFF8 !important;
}

</style>
""",unsafe_allow_html=True)

def section(kicker,title,copy):
    st.markdown(f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div><div class="section-copy">{copy}</div>',unsafe_allow_html=True)

def style_chart(fig,height=350):
    fig.update_layout(template="portfolio_modern",height=height,margin=dict(l=12,r=12,t=55,b=12),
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
    st.markdown(
        """<div class="product-brand"><div class="product-mark">▣</div><div class="product-copy"><strong>BANKING INTELLIGENCE</strong><span>TRANSACTION RISK OPERATIONS</span></div><div class="product-index">03</div></div>""",
        unsafe_allow_html=True,
    )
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

st.markdown(
    """<div class="product-topbar">
      <div class="product-topbar__left">
        <span class="product-topbar__mark">▣</span>
        <span class="product-topbar__identity">
          <strong>BANKING INTELLIGENCE</strong>
          <small>TRANSACTION RISK OPERATIONS</small>
        </span>
      </div>
      <div class="product-topbar__right">
        <span class="product-topbar__tag"><span class="product-topbar__dot"></span> INTERACTIVE WORKSPACE</span>
        <span class="product-topbar__index">PORTFOLIO / 03 OF 10</span>
      </div>
    </div>""",
    unsafe_allow_html=True,
)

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
    section(
        "03 / Investigator workspace",
        "Transaction investigation workbench",
        "Filter the prioritised review queue, inspect transaction-level model and audit-rule evidence, and export a structured review packet.",
    )
    c=st.columns(4)
    c[0].metric("Transactions in review queue",f"{len(review):,}")
    c[1].metric("Model alerts",f"{int(scored.exploratory_model_flag.sum()):,}")
    c[2].metric("Rule alerts",f"{int(scored.rule_flag.sum()):,}")
    c[3].metric("Exploratory alert rate",f"{float(scored.exploratory_review_flag.mean()):.2%}")

    filter_columns=st.columns(3)
    with filter_columns[0]:
        priorities=st.multiselect("Review priority",["High","Elevated","Rule review","Routine"],default=["High","Elevated","Rule review"])
        channels=st.multiselect("Transaction channel",sorted(scored.channel.unique().tolist()))
    with filter_columns[1]:
        merchants=st.multiselect("Merchant category",sorted(scored.merchant_category.unique().tolist()))
        minimum_probability=st.slider("Minimum model probability",0.0,1.0,0.0,0.01)
    with filter_columns[2]:
        minimum_amount=st.number_input("Minimum transaction amount ($)",min_value=0.0,max_value=float(scored.amount.max()),value=0.0,step=100.0)
        rule_only=st.checkbox("Rule-triggered transactions only",value=False)
    transaction_search=st.text_input("Transaction ID search",placeholder="Search TXN- identifier")

    shown=review[review.exploratory_priority.isin(priorities)].copy()
    if channels:
        shown=shown[shown.channel.isin(channels)]
    if merchants:
        shown=shown[shown.merchant_category.isin(merchants)]
    shown=shown[
        (shown.fraud_probability>=minimum_probability)
        &(shown.amount>=minimum_amount)
    ]
    if rule_only:
        shown=shown[shown.rule_flag==1]
    if transaction_search.strip():
        shown=shown[
            shown.transaction_id.astype(str).str.contains(transaction_search.strip(),case=False,na=False)
        ]
    shown=shown.sort_values("fraud_probability",ascending=False)

    queue_metrics=st.columns(4)
    queue_metrics[0].metric("Filtered cases",f"{len(shown):,}")
    queue_metrics[1].metric("Total exposure","$"+f"{shown.amount.sum():,.2f}")
    queue_metrics[2].metric("Mean model score",f"{shown.fraud_probability.mean():.2%}" if len(shown) else "—")
    queue_metrics[3].metric("Rule-triggered share",f"{shown.rule_flag.mean():.1%}" if len(shown) else "—")
    st.caption(
        "The queue is sorted by model probability after the selected filters. A model score or audit-rule hit is a prioritisation signal, not proof of fraud."
    )

    cols=[
        "transaction_id","transaction_time","amount","channel","merchant_category",
        "fraud_probability","rule_count","rule_reason_codes","exploratory_priority",
    ]
    st.dataframe(shown[cols].head(500),use_container_width=True,hide_index=True)

    if not shown.empty:
        st.markdown("### Selected transaction evidence")
        selected_id=st.selectbox(
            "Choose a transaction for detailed review",
            shown.transaction_id.astype(str).tolist(),
            format_func=lambda value: (
                f"{value} · $" + f"{float(shown.loc[shown.transaction_id.astype(str)==value,'amount'].iloc[0]):,.2f} · "
                + f"{float(shown.loc[shown.transaction_id.astype(str)==value,'fraud_probability'].iloc[0]):.1%} model score"
            ),
        )
        selected_record=shown.loc[shown.transaction_id.astype(str)==selected_id].iloc[0]
        detail_metrics=st.columns(4)
        detail_metrics[0].metric("Transaction amount","$"+f"{selected_record.amount:,.2f}")
        detail_metrics[1].metric("Model probability",f"{selected_record.fraud_probability:.2%}")
        detail_metrics[2].metric("Audit rule hits",f"{int(selected_record.rule_count)}")
        detail_metrics[3].metric("Review priority",str(selected_record.exploratory_priority))

        evidence_left,evidence_right=st.columns([1,1.15])
        with evidence_left:
            st.markdown("#### Point-in-time transaction context")
            evidence_fields=[
                ("Transaction time",selected_record.transaction_time),
                ("Channel",selected_record.channel),
                ("Merchant category",selected_record.merchant_category),
                ("Region",selected_record.region),
                ("Card present",bool(selected_record.card_present)),
                ("International",bool(selected_record.is_international)),
                ("Transaction hour",int(selected_record.hour)),
                ("Distance from home (km)",float(selected_record.distance_from_home_km)),
                ("Transactions in last hour",int(selected_record.transactions_last_1h)),
                ("Transactions in last 24 hours",int(selected_record.transactions_last_24h)),
                ("Failed attempts in last 24 hours",int(selected_record.failed_attempts_last_24h)),
                ("Merchant risk score",float(selected_record.merchant_risk_score)),
                ("Device age (days)",int(selected_record.device_age_days)),
                ("Account tenure (days)",int(selected_record.account_tenure_days)),
            ]
            st.dataframe(
                pd.DataFrame(evidence_fields,columns=["Field","Observed value"]),
                use_container_width=True,
                hide_index=True,
            )
        with evidence_right:
            st.markdown("#### Deterministic audit evidence")
            rule_codes=[code for code in str(selected_record.rule_reason_codes).split(";") if code]
            if rule_codes:
                rule_frame=pd.DataFrame(
                    [{"Rule ID":code,"Audit rule":RULES.get(code,"Unmapped rule")} for code in rule_codes]
                )
                st.dataframe(rule_frame,use_container_width=True,hide_index=True)
            else:
                st.info("No deterministic audit rule was triggered for this transaction.")
            st.markdown("#### Model and review interpretation")
            st.info(
                f"The calibrated model assigned a synthetic fraud-risk probability of {selected_record.fraud_probability:.2%}. "
                f"The transaction triggered {int(selected_record.rule_count)} deterministic rule(s). "
                "These are separate signals and must be reviewed in context."
            )

        review_packet={
            "transaction_id":str(selected_record.transaction_id),
            "transaction_time":str(selected_record.transaction_time),
            "model_probability":float(selected_record.fraud_probability),
            "exploratory_priority":str(selected_record.exploratory_priority),
            "rule_reason_codes":rule_codes,
            "rule_descriptions":[RULES.get(code,"Unmapped rule") for code in rule_codes],
            "transaction_context":{label:str(value) for label,value in evidence_fields},
            "synthetic_data_notice":"All records are synthetic. This packet is an investigation aid, not a fraud determination.",
        }
        st.download_button(
            "Export selected transaction review packet (JSON)",
            json.dumps(review_packet,indent=2,default=str).encode("utf-8"),
            f"{selected_id.lower()}_review_packet.json",
            "application/json",
        )
    else:
        st.info("No transactions match the current investigation filters.")

    st.download_button(
        "Export filtered investigation queue (CSV)",
        shown[cols].to_csv(index=False).encode("utf-8"),
        "transaction_review_queue.csv",
        "text/csv",
        disabled=shown.empty,
    )
    st.warning(
        "Responsible-use boundary: the model and audit rules support human investigation only. "
        "This synthetic demonstration must not be used to block cards, deny services, accuse customers or trigger other adverse action."
    )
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

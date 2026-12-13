"""Warna, CSS, komponen tampilan, template Plotly, helper gambar, dan format angka."""
import base64
import html
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BASE = Path(__file__).resolve().parent
DATA, ASSETS = BASE / "app_data", BASE / "assets"

# ---------------------------------------------------------------- palet
GREEN, GREEN_DARK, GREEN_SOFT = "#2E8B6E", "#1F5F4B", "#E3F4EA"
WHITE, MIST = "#FFFFFF", "#F6FAF8"
SKY_SOFT, SKY = "#DCEFFA", "#5AAFD6"
BUTTER, GOLD = "#FFF3C4", "#F2C94C"
CORAL, INK, MUTED, LINE = "#E07A5F", "#1D3B3A", "#6B7F7C", "#DCE7E2"
SAGE = "#9BB7B0"
MODEL_COLOR = {"LR": GREEN, "DT": GOLD, "RF": GREEN_DARK, "KNN": SAGE, "XGB": SKY}
CLASS_COLOR = {0: SKY, 1: CORAL, "Tidak stroke": SKY, "Stroke": CORAL}
HEAT = [[0, WHITE], [0.33, GREEN_SOFT], [0.7, GREEN], [1, GREEN_DARK]]


# ---------------------------------------------------------------- data
@st.cache_data
def pq(name):
    return pd.read_parquet(DATA / f"{name}.parquet")


@st.cache_data
def facts():
    return json.loads((DATA / "facts.json").read_text())


@lru_cache(maxsize=None)
def img(name: str):
    p = ASSETS / (name if "." in name else f"{name}.jpg")
    if not p.exists():
        return None
    mime = "image/svg+xml" if p.suffix == ".svg" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"


# ---------------------------------------------------------------- angka
def fmt(x, d=1, pct=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s + ("%" if pct else "")


def th(x):
    return f"{int(round(x)):,}".replace(",", ".")


def pv(p):
    return "p < 0,001" if p < 0.001 else f"p = {fmt(p, 3)}"


# ---------------------------------------------------------------- plotly
pio.templates["rs"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, sans-serif", color=INK, size=13), separators=",.",
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[GREEN, SKY, GOLD, CORAL, GREEN_DARK, SAGE],
    title=dict(font=dict(size=15, color=GREEN_DARK, family="Plus Jakarta Sans, Inter, sans-serif"), x=0, xanchor="left"),
    xaxis=dict(showgrid=False, linecolor=LINE, zeroline=False, tickfont=dict(color=MUTED), title=dict(font=dict(color=MUTED))),
    yaxis=dict(gridcolor=LINE, zeroline=False, tickfont=dict(color=MUTED), title=dict(font=dict(color=MUTED))),
    legend=dict(orientation="h", y=1.1, x=0, font=dict(size=12), title=dict(text="")),
    margin=dict(l=10, r=10, t=50, b=10),
    hoverlabel=dict(bgcolor="white", bordercolor=LINE, font=dict(family="Inter, sans-serif", color=INK))))
pio.templates.default = "rs"


def show(fig, h=360):
    fig.update_layout(height=h)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False, "displayModeBar": False})


# ---------------------------------------------------------------- CSS
def css():
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label, input, textarea, button {{font-family: Inter, sans-serif;}}
h1, h2, h3, h4 {{font-family: 'Plus Jakarta Sans', Inter, sans-serif !important; color: {GREEN_DARK}; letter-spacing: -.02em;}}
h2 {{font-size: 1.55rem !important; margin-top: .6rem !important;}}
h3 {{font-size: 1.2rem !important;}}
.block-container {{max-width: 1280px; padding-top: 1.5rem; padding-bottom: 3rem;}}
#MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"] {{display: none !important;}}
[data-testid="stHeader"] {{background: transparent;}}
[data-testid="stSidebar"] {{background: {MIST}; border-right: 1px solid {LINE};}}
[data-testid="stSidebarNav"] a[aria-current="page"], [data-testid="stSidebarNavLink"][aria-current="page"] {{background: {GREEN_SOFT} !important;}}
[data-testid="stSidebarNav"] a[aria-current="page"] span, [data-testid="stSidebarNavLink"][aria-current="page"] span {{color: {GREEN_DARK} !important; font-weight: 700;}}
[data-testid="stSidebarNavSeparator"] {{display:none}}
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{border-radius: 10px; border: 1px solid {GREEN}; color: {GREEN_DARK}; font-weight: 600;}}
.stButton > button[kind="primary"], .stFormSubmitButton > button {{background: {GREEN}; color: white; border: none;}}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover {{background: {GREEN_DARK}; color: white;}}
.stTabs [data-baseweb="tab-highlight"] {{background: {GREEN};}}
.stTabs [aria-selected="true"] p {{color: {GREEN_DARK}; font-weight: 700;}}
[data-testid="stMetricValue"] {{font-family: 'Plus Jakarta Sans', Inter, sans-serif; color: {GREEN_DARK};}}
[data-testid="stExpander"] details {{border-radius: 14px; border: 1px solid {LINE};}}
.num {{font-variant-numeric: tabular-nums;}}

.bn {{position: relative; height: 260px; border-radius: 20px; overflow: hidden; background-size: cover; background-position: center; margin-bottom: 1.4rem; display: flex; align-items: center;}}
.bn .ov {{position: absolute; inset: 0; background: linear-gradient(90deg, rgba(31,95,75,.93) 0%, rgba(31,95,75,.62) 52%, rgba(31,95,75,.12) 100%);}}
.bn .tx {{position: relative; padding: 0 2.6rem; max-width: 760px; color: white;}}
.bn h1 {{color: white !important; font-size: 34px !important; line-height: 1.15; margin: .35rem 0 .5rem; padding: 0;}}
.bn p {{color: rgba(255,255,255,.88); font-size: 17px; margin: 0; line-height: 1.45;}}
.rm {{display: inline-block; background: {BUTTER}; color: {GREEN_DARK}; font-weight: 700; font-size: 12px; padding: 4px 12px; border-radius: 30px; letter-spacing: .02em;}}
.hero {{position: relative; height: 430px; border-radius: 24px; overflow: hidden; background-size: cover; background-position: center right; display: flex; align-items: center;}}
.hero .ov {{position: absolute; inset: 0; background: linear-gradient(90deg, rgba(31,95,75,.95) 0%, rgba(31,95,75,.7) 45%, rgba(31,95,75,.05) 85%);}}
.hero .tx {{position: relative; padding: 0 3rem 3rem; max-width: 640px; color: white;}}
.hero h1 {{color: white !important; font-size: 46px !important; line-height: 1.08; margin: .6rem 0 .8rem; padding: 0;}}
.hero p {{color: rgba(255,255,255,.9); font-size: 19px; line-height: 1.45; margin: 0;}}
.kpirow {{display: grid; gap: 16px; margin: -64px 2rem 1.6rem; position: relative; z-index: 2;}}

.kpi {{background: white; border: 1px solid {LINE}; border-left: 5px solid {GREEN}; border-radius: 14px; padding: 16px 18px; box-shadow: 0 4px 14px rgba(31,95,75,.08); height: 100%;}}
.kpi .v {{font-family: 'Plus Jakarta Sans', Inter, sans-serif; font-size: 32px; font-weight: 800; color: {GREEN_DARK}; line-height: 1.05; font-variant-numeric: tabular-nums;}}
.kpi .l {{font-size: 14px; color: {INK}; margin-top: 4px; font-weight: 600;}}
.kpi .s {{font-size: 12px; color: {MUTED}; margin-top: 2px;}}
.kpi.coral {{border-left-color: {CORAL};}} .kpi.coral .v {{color: {CORAL};}}
.kpi.gold {{border-left-color: {GOLD};}}
.kpi.sky {{border-left-color: {SKY};}} .kpi.sky .v {{color: #2C7FA8;}}

.card {{background: white; border: 1px solid {LINE}; border-radius: 16px; padding: 20px 22px; box-shadow: 0 4px 14px rgba(31,95,75,.08); height: 100%; margin-bottom: .6rem;}}
.card h4 {{margin: 0 0 .45rem; font-size: 18px; display: flex; align-items: center; gap: 8px; word-break: normal; overflow-wrap: normal;}}
.card.model h4 {{display: block; font-size: 16.5px;}} .card.model .ic {{display: block; font-size: 30px; margin-bottom: 6px;}}
.rec {{display: grid; grid-template-columns: 1fr 44px 1.8fr; gap: 0; align-items: stretch; margin-bottom: 12px;}}
.rec .a {{background: {GREEN_SOFT}; border-radius: 14px; padding: 14px 18px; display: flex; gap: 12px; align-items: center; font-weight: 700; color: {GREEN_DARK};}}
.rec .ar {{font-family: 'Material Symbols Rounded'; font-size: 28px; color: {GOLD}; display: flex; align-items: center; justify-content: center;}}
.rec .b {{background: white; border: 1px solid {LINE}; border-radius: 14px; padding: 14px 18px; font-size: 15px; line-height: 1.5; display: flex; align-items: center;}}
.card p, .card li {{font-size: 15px; line-height: 1.55; color: {INK}; margin: 0 0 .35rem;}}
.card.soft {{background: {GREEN_SOFT}; border-color: #CDE9D9;}}
.card.sky {{background: {SKY_SOFT}; border-color: #C5E2F4;}}
.card.butter {{background: {BUTTER}; border-color: #F6E3A0;}}
.card .ic {{font-family: 'Material Symbols Rounded'; font-size: 22px; color: {GREEN};}}
.big {{font-family: 'Plus Jakarta Sans', Inter, sans-serif; font-weight: 800; color: {GREEN_DARK}; font-size: 40px; line-height: 1; font-variant-numeric: tabular-nums;}}
.big.coral {{color: {CORAL};}} .big.sky {{color: #2C7FA8;}}
.nolbl {{display: inline-flex; align-items: center; justify-content: center; width: 38px; height: 38px; border-radius: 50%; background: {GREEN}; color: white; font-weight: 800; font-family: 'Plus Jakarta Sans', Inter, sans-serif; margin-bottom: 8px;}}

.ins {{background: {BUTTER}; border-left: 5px solid {GOLD}; border-radius: 12px; padding: 14px 18px; margin: 1rem 0 .6rem; display: flex; gap: 12px; align-items: flex-start; font-size: 15.5px; line-height: 1.5; color: {INK};}}
.ins .ic, .an .ic, .dc .ic {{font-family: 'Material Symbols Rounded'; font-size: 24px; line-height: 1;}}
.ins .ic {{color: #B8901A;}}
.an {{background: {GREEN_SOFT}; border-radius: 14px; padding: 16px 18px; display: flex; gap: 12px; margin-bottom: .6rem; height: 100%;}}
.an .ic {{color: {GREEN};}} .an b.t {{display: block; color: {GREEN_DARK}; font-size: 16px; margin-bottom: 4px;}}
.an p {{margin: 0; font-size: 15px; line-height: 1.55;}}
.dc {{background: rgba(224,122,95,.1); border: 1px solid rgba(224,122,95,.45); border-radius: 14px; padding: 14px 18px; display: flex; gap: 12px; color: #7A3B2A; font-size: 15px; line-height: 1.5; margin: .4rem 0 1rem;}}
.dc .ic {{color: {CORAL};}}
.tech {{display: inline-block; background: {SKY_SOFT}; border-radius: 10px; padding: 5px 12px; font-size: 13px; color: #24506A; margin: .35rem 0 .2rem; line-height: 1.45;}}
.tech b {{color: #1B5E86; margin-right: 6px;}}
.howto {{font-size: 13px; color: {MUTED}; margin: -.4rem 0 .8rem;}}
.howto b {{color: {INK}; font-weight: 600;}}
.intro {{font-size: 16.5px; line-height: 1.6; color: {INK}; max-width: 900px; margin-bottom: 1rem;}}

.steps {{display: grid; gap: 14px; align-items: stretch; margin: .4rem 0 1rem;}}
.step {{background: white; border: 1px solid {LINE}; border-radius: 16px; padding: 16px 18px; position: relative; box-shadow: 0 4px 14px rgba(31,95,75,.06);}}
.step .n {{width: 34px; height: 34px; border-radius: 50%; background: {GREEN}; color: white; font-weight: 800; display: flex; align-items: center; justify-content: center; margin-bottom: 8px;}}
.step b {{display: block; color: {GREEN_DARK}; font-size: 16px; margin-bottom: 4px;}}
.step span {{font-size: 14px; color: {INK}; line-height: 1.5;}}
.step:not(:last-child)::after {{content: "arrow_forward"; font-family: 'Material Symbols Rounded'; position: absolute; right: -19px; top: 50%; transform: translateY(-50%); width: 24px; height: 24px; border-radius: 50%; background: {GOLD}; color: {GREEN_DARK}; display: flex; align-items: center; justify-content: center; font-size: 16px; z-index: 2;}}

.icons {{display: grid; gap: 4px; margin: .4rem 0;}}
.icons span {{font-family: 'Material Symbols Rounded'; font-size: 26px; line-height: 1; text-align: center;}}
.mini span {{font-size: 9px; width: 9px; height: 9px; border-radius: 2px; display: block;}}
.mini {{display: grid; gap: 2px;}}

.tbl {{width: 100%; border-collapse: separate; border-spacing: 0; font-size: 14.5px; border: 1px solid {LINE}; border-radius: 14px; overflow: hidden;}}
.tbl th {{background: {GREEN_SOFT}; color: {GREEN_DARK}; text-align: right; padding: 10px 12px; font-weight: 700; font-size: 13.5px;}}
.tbl td {{padding: 9px 12px; text-align: right; border-top: 1px solid {LINE}; font-variant-numeric: tabular-nums;}}
.tbl th:first-child, .tbl td:first-child {{text-align: left;}}
.tbl tr.sel td {{background: {BUTTER};}}
.tbl td.best {{font-weight: 800; color: {GREEN_DARK};}}
.badge {{display: inline-block; background: {GOLD}; color: {GREEN_DARK}; font-size: 11px; font-weight: 800; padding: 2px 8px; border-radius: 20px; margin-left: 6px; vertical-align: middle;}}
.person {{text-align: center;}}
.av {{width: 92px; height: 92px; border-radius: 50%; background: {GREEN}; color: white; display: flex; align-items: center; justify-content: center; margin: 0 auto 10px; font-family: 'Plus Jakarta Sans', Inter, sans-serif; font-weight: 800; font-size: 30px; border: 4px solid {GREEN_SOFT};}}
.av.gold {{background: {GOLD}; color: {GREEN_DARK};}}
.foot {{color: {MUTED}; font-size: 12.5px; margin-top: 2rem; border-top: 1px solid {LINE}; padding-top: .8rem;}}
@media (max-width: 900px) {{ .kpirow, .steps {{grid-template-columns: 1fr !important;}} .step::after {{display:none}} .hero h1 {{font-size: 34px !important;}} }}
</style>
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,500,1,0" rel="stylesheet">
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- komponen
EKG_SVG = ("data:image/svg+xml;utf8," +
           "<svg xmlns='http://www.w3.org/2000/svg' width='600' height='260'>"
           "<polyline fill='none' stroke='white' stroke-opacity='.15' stroke-width='3' "
           "points='0,150 120,150 140,150 155,110 170,190 185,60 200,210 215,150 330,150 345,150 360,115 375,185 "
           "390,70 405,205 420,150 600,150'/></svg>").replace("#", "%23")


def _bg(name):
    src = img(name) if name else None
    if src:
        return f"background-image:url({src})"
    return (f"background-image:url(\"{EKG_SVG}\"),linear-gradient(120deg,{GREEN_DARK},{GREEN} 55%,{SKY});"
            "background-repeat:repeat-x,no-repeat;background-size:600px 260px,cover")


def banner(name, judul, sub, rm=None):
    pill = f'<span class="rm">Menjawab Rumusan Masalah {rm}</span>' if rm else ""
    st.markdown(f'<div class="bn" style="{_bg(name)}" role="img" aria-label="{html.escape(judul)}"><div class="ov"></div>'
                f'<div class="tx">{pill}<h1>{judul}</h1><p>{sub}</p></div></div>', unsafe_allow_html=True)


def hero(name, judul, sub, tag=""):
    t = f'<span class="rm">{tag}</span>' if tag else ""
    st.markdown(f'<div class="hero" style="{_bg(name)}" role="img" aria-label="{html.escape(judul)}"><div class="ov"></div>'
                f'<div class="tx">{t}<h1>{judul}</h1><p>{sub}</p></div></div>', unsafe_allow_html=True)


def kpi_html(angka, label, sub=None, tone=""):
    s = f'<div class="s">{sub}</div>' if sub else ""
    return f'<div class="kpi {tone}"><div class="v">{angka}</div><div class="l">{label}</div>{s}</div>'


def kpi(angka, label, sub=None, tone=""):
    st.markdown(kpi_html(angka, label, sub, tone), unsafe_allow_html=True)


def kpi_row(items, overlap=False):
    html_ = "".join(kpi_html(*it) for it in items)
    extra = "" if overlap else "margin:0 0 1.2rem;"
    st.markdown(f'<div class="kpirow" style="grid-template-columns:repeat({len(items)},1fr);{extra}">{html_}</div>',
                unsafe_allow_html=True)


def insight(teks):
    st.markdown(f'<div class="ins"><span class="ic">lightbulb</span><div>{teks}</div></div>', unsafe_allow_html=True)


def tech(teks, ret=False):
    h = f'<span class="tech"><b>Angka teknis</b>{teks}</span>'
    if ret:
        return h
    st.markdown(h, unsafe_allow_html=True)


def howto(teks):
    st.markdown(f'<div class="howto"><b>Cara membaca:</b> {teks}</div>', unsafe_allow_html=True)


def intro(teks):
    st.markdown(f'<div class="intro">{teks}</div>', unsafe_allow_html=True)


def card(judul, isi, ikon=None, warna="", ret=False):
    ic = f'<span class="ic">{ikon}</span>' if ikon else ""
    h = f'<div class="card {warna}"><h4>{ic}{judul}</h4>{isi}</div>' if judul else f'<div class="card {warna}">{isi}</div>'
    if ret:
        return h
    st.markdown(h, unsafe_allow_html=True)


def analogy(judul, isi):
    st.markdown(f'<div class="an"><span class="ic">emoji_objects</span><div><b class="t">{judul}</b><p>{isi}</p></div></div>',
                unsafe_allow_html=True)


def disclaimer(teks):
    st.markdown(f'<div class="dc"><span class="ic">medical_information</span><div>{teks}</div></div>', unsafe_allow_html=True)


def steps(items):
    h = "".join(f'<div class="step"><div class="n">{i + 1}</div><b>{a}</b><span>{b}</span></div>' for i, (a, b) in enumerate(items))
    st.markdown(f'<div class="steps" style="grid-template-columns:repeat({len(items)},1fr)">{h}</div>', unsafe_allow_html=True)


def table(df, sel=None, best_cols=(), fmt_map=None, high_is_best=True):
    fmt_map = fmt_map or {}
    best = {}
    for c in best_cols:
        best[c] = df[c].max() if high_is_best else df[c].min()
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    body = ""
    for i, r in df.reset_index(drop=True).iterrows():
        cls = ' class="sel"' if sel is not None and i == sel else ""
        tds = ""
        for c in df.columns:
            v = r[c]
            txt = fmt_map[c](v) if c in fmt_map else (v if isinstance(v, str) else fmt(v, 3))
            b = ' class="best"' if c in best and v == best[c] else ""
            tds += f"<td{b}>{txt}</td>"
        body += f"<tr{cls}>{tds}</tr>"
    st.markdown(f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>', unsafe_allow_html=True)


def next_page(path, label):
    st.write("")
    _, c = st.columns([1.5, 1])
    with c:
        st.page_link(path, label=f"Lanjut ke: {label}", icon=":material/arrow_forward:")


def footer():
    st.markdown('<div class="foot">Final Project Data Mining dan Visualisasi B · Statistika ITS · Kelompok 5 · '
                'Data: Kaggle Stroke Prediction Dataset. Dashboard ini untuk keperluan akademik, bukan alat diagnosis.</div>',
                unsafe_allow_html=True)

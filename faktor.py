import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import content as C
import ui

f = ui.facts()
perm = ui.pq("perm_importance").copy()
coef = ui.pq("lr_coef").copy()
ui.banner("mri_tanda", "Usia Paling Diperhatikan Komputer",
          "Informasi apa yang paling membantu model mengenali pasien stroke?", rm=5)
ui.intro("Ada dua cara melihatnya. Pertama, dari Random Forest: informasi mana yang paling membuat model kebingungan kalau "
         "isinya diacak. Kedua, dari Logistic Regression: ke arah mana dan seberapa besar setiap informasi menggeser peluang stroke.")

st.markdown("## Menurut Random Forest")
c1, c2 = st.columns([1.5, 1])
perm["label"] = perm.variabel.map(C.VAR)
perm = perm.sort_values("mean")
with c1:
    clr = [ui.GREEN_DARK if m > 2 * s else ui.SAGE for m, s in zip(perm["mean"], perm["std"])]
    fig = go.Figure(go.Bar(x=perm["mean"], y=perm.label, orientation="h", marker_color=clr,
                           error_x=dict(type="data", array=perm["std"], color=ui.MUTED, thickness=1.2),
                           text=[ui.fmt(v, 3) for v in perm["mean"]], textposition="outside",
                           hovertemplate="%{y}: turun %{x:.4f} ± %{error_x.array:.4f}<extra></extra>"))
    fig.update_xaxes(title="Penurunan PR-AUC saat informasi diacak", zeroline=True, zerolinecolor=ui.LINE)
    ui.show(fig, 420)
    ui.howto("makin panjang batang, makin turun kemampuan model kalau informasi itu diacak. Batang hijau tua = pengaruhnya jelas "
             "(lebih dari 2× simpangan bakunya); hijau abu = tidak bisa dibedakan dari nol.")
with c2:
    pa = perm.set_index("variabel")["mean"]
    ui.kpi(ui.fmt(pa["age"], 3), "penurunan PR-AUC saat usia diacak",
           f"hampir {ui.fmt(pa['age'] / pa['avg_glucose_level'], 0)}× kadar glukosa ({ui.fmt(pa['avg_glucose_level'], 3)})", "")
    st.write("")
    ui.card("Cara kerjanya", "<p>Satu informasi diacak isinya antarpasien, lalu dilihat seberapa turun kemampuan model. "
            "Kalau model jadi jauh lebih buruk, berarti informasi itu penting baginya.</p>", "shuffle")
    ui.card("Urutannya", "<p><b>Usia</b> jauh di atas yang lain, disusul <b>kadar glukosa</b> dan <b>penyakit jantung</b>. "
            "Hipertensi, merokok, dan gender bernilai negatif kecil, artinya bagi model ini setara dengan tidak berpengaruh.</p>",
            "format_list_numbered", "soft")
    ui.tech("Permutation importance pada data uji, skor PR-AUC, 30 pengulangan")

st.markdown("## Menurut Logistic Regression")
coef["label"] = coef.fitur.map(C.LR_FEAT).fillna(coef.fitur)
nz = coef[coef.koefisien.abs() > 1e-9].sort_values("odds_ratio")
c1, c2 = st.columns([1.5, 1])
with c1:
    fig = go.Figure()
    for _, r in nz.iterrows():
        col = ui.CORAL if r.odds_ratio > 1 else ui.SKY
        fig.add_shape(type="line", x0=1, x1=r.odds_ratio, y0=r.label, y1=r.label, line=dict(color=col, width=6))
    fig.add_scatter(x=nz.odds_ratio, y=nz.label, mode="markers+text", text=[ui.fmt(v, 2) for v in nz.odds_ratio],
                    textposition=["middle right" if v > 1 else "middle left" for v in nz.odds_ratio],
                    marker=dict(size=11, color=[ui.CORAL if v > 1 else ui.SKY for v in nz.odds_ratio]),
                    hovertemplate="%{y}: odds ratio %{x:.3f}<extra></extra>", showlegend=False)
    fig.add_vline(x=1, line_dash="dash", line_color=ui.MUTED)
    fig.update_xaxes(type="log", title="Odds ratio (skala log; 1 = tidak berpengaruh)", tickvals=[.5, .7, 1, 1.5, 2, 4, 8],
                     range=[np.log10(.55), np.log10(11)])
    ui.show(fig, 440)
    ui.howto("garis coral ke kanan = menaikkan peluang stroke; garis biru ke kiri = menurunkan. Usia dan glukosa dihitung per 1 simpangan baku.")
with c2:
    orr = coef.set_index("fitur")["odds_ratio"]
    ui.card("Cara membaca", f"<p>Setiap usia bertambah sekitar <b>{ui.fmt(f['age_sd_train'], 1)} tahun</b>, odds (peluang relatif) stroke naik "
            f"sekitar <b>{ui.fmt(orr['num__age'], 1)} kali</b>. Pasien hipertensi punya odds sekitar <b>{ui.fmt(orr['bin__hypertension'], 1)} kali</b> "
            f"pasien tanpa hipertensi. Setiap glukosa naik sekitar {ui.fmt(f['glu_sd_train'], 0)} mg/dL, odds naik {ui.fmt(orr['num__avg_glucose_level'], 2)} kali.</p>",
            "menu_book")
    zero = coef[coef.koefisien.abs() <= 1e-9].label.tolist()
    ui.card("Kenapa ada yang nol?", "<p>Model ini memakai penalti L1 yang membuat sebagian bobot menjadi nol: "
            f"<i>{', '.join(zero)}</i>. Nol <b>bukan</b> berarti tidak berhubungan, tetapi informasinya sudah terwakili "
            "variabel lain, terutama usia.</p>", "exposure_zero", "sky")

st.markdown("## Dua model, pesan yang mirip")
rf_rank = perm.sort_values("mean", ascending=False).label.tolist()[:5]
lr_dir = [("Usia", "↑ menaikkan"), ("Hipertensi", "↑ menaikkan"), ("Kadar glukosa", "↑ menaikkan"),
          ("Penyakit jantung", "0 (terwakili usia)"), ("BMI", "0 (terwakili usia)")]
t = pd.DataFrame({"Peringkat": [1, 2, 3, 4, 5], "Menurut Random Forest": rf_rank,
                  "Arah menurut Logistic Regression": [f"{a}: {b}" for a, b in lr_dir]})
ui.table(t, fmt_map={"Peringkat": lambda v: str(int(v))})
ui.disclaimer("Hasil ini menunjukkan <b>keterkaitan, bukan sebab-akibat</b>. Misalnya, model tidak membuktikan bahwa usia "
              "menyebabkan stroke; usia hanya paling membantu menebak siapa yang berisiko di data ini.")
ui.insight("Usia paling membantu prediksi, disusul kadar glukosa, penyakit jantung, dan hipertensi. Kedua model memberi pesan yang sama.")
ui.next_page("views/cek.py", "Cek Risiko")
ui.footer()

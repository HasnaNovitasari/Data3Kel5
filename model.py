import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

import content as C
import ui

f = ui.facts()
tm = ui.pq("test_metrics").set_index("model")
tun = ui.pq("tuning").set_index("model")
oof = ui.pq("oof").set_index("model")
ci = ui.pq("bootstrap_ci")
proba = ui.pq("test_proba")
rf = tm.loc["RF"]
ui.banner("dokter_ct", "Random Forest Paling Seimbang Mendeteksi Stroke",
          f"Lima model diuji pada {ui.th(f['n_test'])} pasien yang sama sekali tidak dipakai saat melatih.", rm=4)
ui.intro("Model klasifikasi adalah cara komputer belajar dari contoh. Kelima model di bawah dilatih dengan data yang sama, "
         "lalu dinilai dengan ukuran yang sama, supaya perbandingannya adil.")

st.markdown("## Lima cara komputer belajar")
cols = st.columns(5)
for col, (m, ikon, isi, cat) in zip(cols, C.MODEL_CARDS):
    with col:
        ui.card(C.MODEL[m], f"<p>{isi}</p><p style='color:{ui.MUTED};font-size:13.5px'><b>Catatan:</b> {cat}</p>", ikon, "model")

st.markdown("## Tiga langkah melatih")
ui.steps([("Tangani data timpang", "Pakai cara terbaik untuk tiap model dari halaman Data Timpang."),
          ("Cari setelan terbaik", "Misalnya jumlah pohon atau kedalaman pohon. Banyak kombinasi dicoba, dipilih yang PR-AUC-nya tertinggi."),
          ("Atur sensitivitas alarm", "Geser batas peluang untuk menyebut pasien \"berisiko\" sampai skor F2 paling tinggi.")])
with st.expander("Lihat setelan terbaik dan threshold tiap model"):
    rows = []
    for m in ["LR", "DT", "KNN", "RF", "XGB"]:
        bp = json.loads(tun.loc[m, "best_params"])
        rows.append({"Model": C.MODEL[m], "Penanganan": C.RS[tun.loc[m, "resampling"]],
                     "Setelan terbaik": ", ".join(f"{k} = {v}" for k, v in bp.items()),
                     "PR-AUC tuning": tun.loc[m, "cv_pr_auc"], "Threshold": tun.loc[m, "threshold"], "F2 (CV)": tun.loc[m, "cv_f2"],
                     "F2 OOF": oof.loc[m, "f2"], "MCC OOF": oof.loc[m, "mcc"]})
    ui.table(pd.DataFrame(rows), sel=3, best_cols=["F2 OOF", "MCC OOF"])
    st.caption("OOF = out-of-fold, yaitu prediksi validasi silang 5 lipatan pada data latih. Random Forest dipilih karena "
               "F2 dan MCC OOF-nya tertinggi. GridSearchCV untuk LR, DT, KNN; RandomizedSearchCV 25 iterasi untuk RF dan XGBoost.")

st.markdown("## Cara membaca hasil model")
ex = {"recall": f"Random Forest: {int(rf.tp)} dari {int(rf.tp + rf.fn)} = <b>{ui.fmt(rf.recall, 2)}</b>",
      "precision": f"Random Forest: {int(rf.tp)} dari {int(rf.tp + rf.fp)} yang dicurigai = <b>{ui.fmt(rf.precision, 2)}</b>",
      "specificity": f"Random Forest: {int(rf.tn)} dari {int(rf.tn + rf.fp)} = <b>{ui.fmt(rf.specificity, 2)}</b>",
      "f2": f"Random Forest: <b>{ui.fmt(rf.f2, 3)}</b> (makin dekat 1 makin baik)",
      "mcc": f"Random Forest: <b>{ui.fmt(rf.mcc, 3)}</b>",
      "auc": f"Tebakan acak: PR-AUC ≈ <b>{ui.fmt(f['n_test_stroke'] / f['n_test'], 3)}</b>, ROC-AUC = <b>0,5</b>"}
for row in (C.METRIC_CARDS[:3], C.METRIC_CARDS[3:]):
    cols = st.columns(3)
    for col, (judul, isi, key) in zip(cols, row):
        with col:
            ui.card(judul, f"<p>{isi}</p><p style='color:{ui.GREEN};font-size:13.5px;border-top:1px solid {ui.LINE};"
                           f"padding-top:6px;margin-top:6px'>{ex[key]}</p>")

st.markdown("## Hasil pada data uji")
show_ci = st.toggle("Tampilkan interval kepercayaan 95% (bootstrap 2.000×)")
rows = []
for m in C.MODEL_ORDER:
    r = tm.loc[m]
    name = C.MODEL[m] + ('<span class="badge">TERPILIH</span>' if m == "RF" else "")
    row = {"Model": name, "Recall": r.recall, "Precision": r.precision, "Specificity": r.specificity, "F2": r.f2,
           "MCC": r.mcc, "PR-AUC": r.pr_auc, "ROC-AUC": r.roc_auc}
    if show_ci:
        for key, lab in [("f2", "F2"), ("recall", "Recall"), ("mcc", "MCC"), ("pr_auc", "PR-AUC")]:
            c = ci[(ci.model == m) & (ci.metrik == key)].iloc[0]
            row[f"IK {lab}"] = f"[{ui.fmt(c.lo, 3)}; {ui.fmt(c.hi, 3)}]"
    rows.append(row)
ui.table(pd.DataFrame(rows), sel=0, best_cols=["Recall", "Precision", "Specificity", "F2", "MCC", "PR-AUC", "ROC-AUC"])
ui.howto("angka tebal = tertinggi di kolomnya. Setiap model memakai threshold terpilihnya sendiri.")

t1, t2 = st.tabs(["Kurva ROC", "Kurva Precision–Recall"])
y = proba.y_true.to_numpy()
with t1:
    fig = go.Figure()
    for m in C.MODEL_ORDER:
        fpr, tpr, _ = roc_curve(y, proba[f"p_{m}"])
        fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{C.MODEL[m]} ({ui.fmt(tm.loc[m, 'roc_auc'], 3)})",
                        line=dict(color=ui.MODEL_COLOR[m], width=3 if m == "RF" else 2),
                        hovertemplate=C.MODEL[m] + "<br>alarm palsu %{x:.2f}, tertangkap %{y:.2f}<extra></extra>")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color=ui.MUTED), name="Tebakan acak")
    fig.update_layout(xaxis_title="Proporsi pasien tidak stroke yang ikut dicurigai", yaxis_title="Recall (pasien stroke tertangkap)")
    ui.show(fig, 420)
    ui.howto("makin dekat kurva ke pojok kiri atas, makin baik. Klik nama model di legenda untuk menyembunyikannya.")
with t2:
    fig = go.Figure()
    for m in C.MODEL_ORDER:
        pr, rc, _ = precision_recall_curve(y, proba[f"p_{m}"])
        fig.add_scatter(x=rc, y=pr, mode="lines", name=f"{C.MODEL[m]} ({ui.fmt(tm.loc[m, 'pr_auc'], 3)})",
                        line=dict(color=ui.MODEL_COLOR[m], width=3 if m == "RF" else 2, shape="hv"),
                        hovertemplate=C.MODEL[m] + "<br>recall %{x:.2f}, precision %{y:.2f}<extra></extra>")
    fig.add_hline(y=y.mean(), line_dash="dot", line_color=ui.MUTED, annotation_text="tebakan acak")
    fig.update_layout(xaxis_title="Recall", yaxis_title="Precision")
    ui.show(fig, 420)
    ui.howto("precision tetap rendah di hampir semua titik karena pasien tidak stroke jauh lebih banyak. Ini wajar untuk kasus langka.")

st.markdown("## Apakah perbedaannya nyata?")
rep = ui.pq("repeated_cv")
nem = ui.pq("nemenyi").set_index("model")
c1, c2 = st.columns([1.3, 1])
with c1:
    fig = go.Figure()
    for m in C.MODEL_ORDER:
        fig.add_box(y=rep[rep.model == m].pr_auc, name=C.MODEL[m], marker_color=ui.MODEL_COLOR[m], boxmean=True,
                    hovertemplate=C.MODEL[m] + ": %{y:.3f}<extra></extra>")
    fig.update_layout(showlegend=False, yaxis_title="PR-AUC per lipatan")
    ui.show(fig, 380)
    ui.howto("setiap kotak berisi 25 nilai PR-AUC dari 25 potongan data. Garis putus-putus di dalam kotak = rata-rata.")
with c2:
    ui.card("Ide ujinya", "<p>Model dilatih ulang 25 kali pada potongan data yang berbeda. Kalau satu model <b>konsisten</b> "
            "lebih baik di semua potongan, perbedaannya nyata, bukan kebetulan.</p>", "science")
    ui.card("Hasilnya", "<p><b>KNN</b> berbeda nyata (lebih rendah) dari semua model. <b>Logistic Regression</b> lebih baik dari "
            "Decision Tree. <b>Random Forest, Logistic Regression, dan XGBoost</b> tidak berbeda nyata.</p>"
            + ui.tech(f"Friedman χ² = {ui.fmt(f['friedman_chi2'], 3)}, {ui.pv(f['friedman_p'])} · Nemenyi RF–LR "
                      f"p = {ui.fmt(nem.loc['RF', 'LR'], 3)}, RF–XGB p = {ui.fmt(nem.loc['RF', 'XGB'], 3)}", ret=True),
            "fact_check", "soft")
with st.expander("Matriks p-value Nemenyi"):
    t = nem.loc[["LR", "DT", "KNN", "RF", "XGB"], ["LR", "DT", "KNN", "RF", "XGB"]]
    st.dataframe(t.style.format(lambda v: ui.fmt(v, 4)).map(lambda v: f"background-color:{ui.BUTTER};font-weight:700" if v < .05 else ""),
                 use_container_width=True)
    st.caption("Sel kuning = p < 0,05 (berbeda nyata). Skor repeated CV tidak sepenuhnya saling bebas, jadi p-value dibaca sebagai gambaran.")

ui.insight("Random Forest paling seimbang (F2 dan MCC tertinggi), sedangkan Logistic Regression adalah alternatif yang hampir "
           "setara dan lebih mudah dijelaskan.")
ui.next_page("views/simulasi.py", "Simulasi Sensitivitas Alarm")
ui.footer()

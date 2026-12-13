import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import content as C
import ui

f = ui.facts()
combo = ui.pq("combo_cv")
ui.banner("mri_grid", "Data Timpang Membuat Komputer “Malas”",
          "Kasus stroke cuma 4,9%. Tanpa bantuan, komputer memilih jalan pintas: menebak semua pasien tidak stroke.", rm=3)
ui.intro(f"Di data latih hanya ada {f['n_train_stroke']} pasien stroke di antara {ui.th(f['n_train'])} pasien. "
         "Komputer jadi jarang melihat contoh stroke, sehingga ia lebih mudah menebak \"tidak stroke\" untuk siapa pun. "
         "Ada enam cara yang dicoba untuk membantunya.")

st.markdown("## Enam cara menangani data timpang")
rows = [C.RESAMPLING_CARDS[:3], C.RESAMPLING_CARDS[3:]]
for row in rows:
    cols = st.columns(3)
    for col, (judul, ikon, isi) in zip(cols, row):
        with col:
            ui.card(judul, f"<p>{isi}</p>", ikon)
ui.tech(f"scale_pos_weight XGBoost = {ui.fmt(f['spw'], 2)} · resampling hanya dilakukan pada lipatan latih di dalam pipeline")

st.markdown("## Seperti apa data tiruannya?")
demo = ui.pq("resample_demo")
c1, c2 = st.columns([1.6, 1])
with c1:
    met = st.radio("Pilih metode", ["RandomOS", "SMOTE", "Borderline-SMOTE", "ADASYN"], horizontal=True,
                   format_func=lambda x: C.RS[x])
    base = demo[demo.metode == "semua"]
    new = demo[demo.metode == met]
    fig = go.Figure()
    b0 = base[base.jenis == "tidak stroke"]
    fig.add_scatter(x=b0.age, y=b0.glucose, mode="markers", name="Tidak stroke (sampel)",
                    marker=dict(color=ui.SKY, size=5, opacity=.35), hovertemplate="usia %{x:.0f}, glukosa %{y:.0f}<extra></extra>")
    if met == "RandomOS":
        fig.add_scatter(x=new.age, y=new.glucose, mode="markers", name="Stroke hasil gandaan",
                        marker=dict(color=ui.CORAL, size=14, opacity=.18, line=dict(width=0)),
                        hovertemplate="salinan: usia %{x:.0f}, glukosa %{y:.0f}<extra></extra>")
    else:
        fig.add_scatter(x=new.age, y=new.glucose, mode="markers", name="Stroke tiruan",
                        marker=dict(color=ui.CORAL, size=6, opacity=.35, symbol="diamond"),
                        hovertemplate="tiruan: usia %{x:.0f}, glukosa %{y:.0f}<extra></extra>")
    b1 = base[base.jenis == "stroke asli"]
    fig.add_scatter(x=b1.age, y=b1.glucose, mode="markers", name="Stroke asli",
                    marker=dict(color=ui.CORAL, size=7, line=dict(color="white", width=1)),
                    hovertemplate="asli: usia %{x:.0f}, glukosa %{y:.0f}<extra></extra>")
    fig.update_layout(xaxis_title="Usia (tahun)", yaxis_title="Kadar glukosa (mg/dL)")
    ui.show(fig, 400)
    ui.howto("ilustrasi memakai dua informasi saja (usia dan glukosa). Lingkaran coral = pasien stroke asli; "
             "titik coral samar = data tambahan buatan metode yang dipilih.")
with c2:
    txt = {"RandomOS": "Titik tambahan persis menumpuk di atas pasien stroke asli, karena datanya hanya disalin.",
           "SMOTE": "Titik tiruan muncul di garis antara pasien stroke yang berdekatan, mengisi celah di antara mereka.",
           "Borderline-SMOTE": "Titik tiruan lebih banyak di daerah yang bercampur dengan pasien tidak stroke, yaitu \"perbatasan\".",
           "ADASYN": "Titik tiruan paling banyak di sekitar pasien stroke yang dikelilingi pasien tidak stroke."}[met]
    ui.card(C.RS[met], f"<p>{txt}</p>", "visibility", "soft")
    bal = ui.pq("balance_counts")
    fig = go.Figure()
    fig.add_bar(name="Tidak stroke", x=bal.metode.map(lambda x: C.RS.get(x, "Asli")), y=bal.non_stroke, marker_color=ui.SKY)
    fig.add_bar(name="Stroke", x=bal.metode.map(lambda x: C.RS.get(x, "Asli")), y=bal.stroke, marker_color=ui.CORAL)
    fig.update_layout(barmode="group", yaxis_title="Jumlah data latih", title="Jumlah data setelah ditangani")
    ui.show(fig, 260)

st.markdown("## Tanpa penanganan, LR, RF, dan KNN tidak menangkap satu pun pasien stroke")
best_rs = combo.loc[combo[combo.resampling != "Baseline"].groupby("model")["recall"].idxmax()].set_index("model")
base = combo[combo.resampling == "Baseline"].set_index("model")
order = ["LR", "DT", "RF", "KNN", "XGB"]
fig = go.Figure()
fig.add_bar(name="Tanpa penanganan", x=[C.MODEL[m] for m in order], y=[base.loc[m, "recall"] for m in order],
            marker_color=ui.SAGE, text=[ui.fmt(base.loc[m, "recall"], 2) for m in order], textposition="outside")
fig.add_bar(name="Dengan penanganan (recall tertinggi)", x=[C.MODEL[m] for m in order], y=[best_rs.loc[m, "recall"] for m in order],
            marker_color=ui.GREEN, text=[ui.fmt(best_rs.loc[m, "recall"], 2) for m in order], textposition="outside",
            customdata=[C.RS[best_rs.loc[m, "resampling"]] for m in order],
            hovertemplate="%{x}<br>%{customdata}: recall %{y:.3f}<extra></extra>")
fig.update_layout(barmode="group", yaxis_title="Recall (rata-rata CV, batas 0,5)", yaxis_range=[0, 1])
ui.show(fig, 360)
ui.howto("recall = dari semua pasien stroke, berapa bagian yang tertangkap. Random Forest masih hampir nol pada batas tebakan 0,5; "
         "ini diperbaiki di halaman Simulasi Sensitivitas Alarm.")

st.markdown("## 29 kombinasi model × penanganan")
metric = st.segmented_control("Pilih ukuran", ["pr_auc", "recall", "f2", "mcc"], default="pr_auc",
                              format_func=lambda x: C.METRIC[x], key="hm")
metric = metric or "pr_auc"
pv = combo.pivot(index="model", columns="resampling", values=metric).reindex(index=order, columns=C.RS_ORDER)
fig = px.imshow(pv.values, x=[C.RS[c] for c in pv.columns], y=[C.MODEL[m] for m in pv.index], text_auto=".3f",
                color_continuous_scale=ui.HEAT, aspect="auto")
for i, m in enumerate(pv.index):
    j = int(pv.loc[m].fillna(-9).values.argmax())
    fig.add_shape(type="rect", x0=j - .5, x1=j + .5, y0=i - .5, y1=i + .5, line=dict(color=ui.GOLD, width=4))
fig.update_traces(hovertemplate="%{y} + %{x}<br>" + C.METRIC[metric] + " = %{z:.3f}<extra></extra>")
fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="")
ui.show(fig, 360)
ui.howto("makin gelap makin baik; kotak berbingkai emas = nilai terbaik di baris itu. Sel KNN × Class weight kosong karena KNN tidak punya opsi class weight.")

c1, c2 = st.columns([1.2, 1])
with c1:
    sel = combo.loc[combo.groupby("model")["pr_auc"].idxmax()].set_index("model").reindex(order).reset_index()
    t = sel[["model", "resampling", "pr_auc", "recall", "f2"]].copy()
    t["model"] = t.model.map(C.MODEL)
    t["resampling"] = t.resampling.map(C.RS)
    t.columns = ["Model", "Penanganan terpilih", "PR-AUC", "Recall", "F2"]
    ui.table(t)
with c2:
    ui.card("Kenapa dipilih dari PR-AUC?",
            "<p>PR-AUC menilai kemampuan model <b>mengurutkan pasien dari yang paling berisiko</b>, tanpa bergantung pada "
            "batas tebakan. Recall dan F2 di tabel masih memakai batas 0,5, jadi angka yang nol bukan akhir cerita.</p>",
            "rule", "sky")

ui.insight("Tidak ada satu cara yang terbaik untuk semua model. Logistic Regression cocok dengan SMOTE, Random Forest dan "
           "XGBoost dengan class weight, KNN dengan Borderline-SMOTE, dan Decision Tree justru paling baik tanpa penanganan.")
ui.next_page("views/model.py", "Perbandingan Model")
ui.footer()

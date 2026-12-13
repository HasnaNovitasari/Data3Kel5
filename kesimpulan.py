import streamlit as st

import content as C
import ui

f = ui.facts()
tm = ui.pq("test_metrics").set_index("model")
rf = tm.loc["RF"]
ui.banner("rumah_sakit", "Data Sederhana Bisa Membantu Skrining Awal Stroke",
          "Jawaban lima pertanyaan, apa artinya, dan apa yang masih perlu diperbaiki.")

st.markdown("## Jawaban lima pertanyaan")
ans = [("Karakteristik data", ui.fmt(f["pct_stroke"], 1, True),
        f"Hanya {f['n_stroke']} dari {ui.th(f['n'])} pasien stroke. BMI kosong diisi, bukan dibuang."),
       ("Perbedaan pasien", f"±{ui.fmt(f['age_q']['1'][1], 0)} vs ±{ui.fmt(f['age_q']['0'][1], 0)}",
        "Pasien stroke jauh lebih tua dan lebih sering punya penyakit jantung, hipertensi, dan glukosa tinggi."),
       ("Data timpang", "Berbeda", "SMOTE (LR), class weight (RF, XGBoost), Borderline-SMOTE (KNN), tanpa penanganan (DT)."),
       ("Model terbaik", f"{int(rf.tp)} / {int(rf.tp + rf.fn)}",
        f"Random Forest: F2 {ui.fmt(rf.f2, 3)} dan MCC {ui.fmt(rf.mcc, 3)}, setara secara statistik dengan LR dan XGBoost."),
       ("Faktor penting", "Usia", "Disusul kadar glukosa, penyakit jantung, dan hipertensi.")]
n = 0
for row in (ans[:3], ans[3:]):
    cols = st.columns(len(row))
    for col, (j, big, t) in zip(cols, row):
        n += 1
        with col:
            st.markdown(f'<div class="card"><span class="nolbl">{n}</span><h4>{j}</h4><div class="big" style="margin:.3rem 0 .6rem">{big}</div>'
                        f'<p>{t}</p></div>', unsafe_allow_html=True)

st.markdown("## Apa artinya buat kita?")
rec = "".join(f'<div class="rec"><div class="a"><span class="nolbl" style="margin:0;flex:none">{i}</span>{a}</div>'
              f'<div class="ar">arrow_forward</div><div class="b">{b}</div></div>' for i, (a, b) in enumerate(C.REKOMENDASI, 1))
st.markdown('<div class="howto" style="margin:0 0 .6rem"><b>Dasar temuan</b> → <b>Rekomendasi</b></div>' + rec, unsafe_allow_html=True)

st.markdown("## Yang perlu diingat")
cols = st.columns(3)
for col, (j, ikon, items) in zip(cols, C.KETERBATASAN):
    with col:
        ui.card(j, "".join(f"<p style='border-top:1px solid {ui.LINE};padding-top:6px'>{x}</p>" for x in items), ikon)

ui.insight(f"Random Forest dengan class weight dan threshold {ui.fmt(rf.threshold, 3)} mengenali {int(rf.tp)} dari {int(rf.tp + rf.fn)} pasien "
           "stroke di data uji. Hasilnya cocok untuk <b>menandai siapa yang perlu diperiksa lebih lanjut</b>, bukan untuk diagnosis.")
ui.next_page("views/metodologi.py", "Metodologi")
ui.footer()

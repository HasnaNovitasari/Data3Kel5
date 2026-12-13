import streamlit as st

import content as C
import ui

ui.banner("alat_bantu", "Tim di Balik Dashboard",
          "Final Project Data Mining dan Visualisasi B (SS234522) · Departemen Statistika ITS · Kelompok 5")

st.markdown("## Anggota kelompok")
cols = st.columns(3)
for col, (ini, nama, nrp) in zip(cols, C.TIM):
    with col:
        st.markdown(f'<div class="card person"><div class="av">{ini}</div><h4 style="justify-content:center">{nama}</h4>'
                    f'<p style="color:{ui.MUTED}">{nrp}</p></div>', unsafe_allow_html=True)

st.markdown("## Dosen pengampu")
cols = st.columns(2)
for col, (ini, nama) in zip(cols, C.DOSEN):
    with col:
        st.markdown(f'<div class="card person"><div class="av gold">{ini}</div><h4 style="justify-content:center">{nama}</h4></div>',
                    unsafe_allow_html=True)

st.markdown("## Sumber")
credits = (ui.ASSETS / "CREDITS.md").read_text() if (ui.ASSETS / "CREDITS.md").exists() else ""
c1, c2 = st.columns(2)
with c1:
    ui.card("Data", "<p>Kaggle: <i>Stroke Prediction Dataset</i> oleh fedesoriano "
            "(kaggle.com/datasets/fedesoriano/stroke-prediction-dataset). 5.110 pasien, 12 kolom.</p>", "dataset")
with c2:
    ui.card("Foto", "<p>" + credits.replace("\n", "<br>") + "</p>", "photo_library")
ui.footer()

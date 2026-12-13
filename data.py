import pandas as pd
import streamlit as st

import content as C
import ui

raw = ui.pq("raw")
ui.banner("mri_grid", "Lihat Data Mentah",
          "Semua 5.110 baris data yang dipakai, lengkap dengan kamus variabelnya. Bisa difilter dan diunduh.")

c1, c2, c3, c4 = st.columns(4)
with c1:
    st_sel = st.multiselect("Status stroke", ["Stroke", "Tidak stroke"], default=["Stroke", "Tidak stroke"])
with c2:
    g_sel = st.multiselect("Gender", ["Male", "Female", "Other"], default=["Male", "Female", "Other"],
                           format_func=lambda x: C.CAT["gender"][x])
with c3:
    a_rng = st.slider("Usia", 0, 82, (0, 82))
with c4:
    bmi_only = st.checkbox("Hanya yang BMI-nya kosong")

d = raw[raw.stroke.isin([1 if s == "Stroke" else 0 for s in st_sel]) & raw.gender.isin(g_sel)
        & raw.age.between(a_rng[0], a_rng[1] + .99)]
if bmi_only:
    d = d[d.bmi_missing]
show = d.drop(columns=["bmi_missing"]).rename(columns=C.VAR)
st.caption(f"{ui.th(len(show))} baris")
cfg = {C.VAR[k]: st.column_config.Column(help=f"Nama asli: {k}") for k in C.VAR if C.VAR[k] in show.columns}
st.dataframe(show, use_container_width=True, hide_index=True, height=420, column_config=cfg)
st.download_button("Unduh CSV hasil filter", d.drop(columns=["bmi_missing", "age_group"]).to_csv(index=False).encode(),
                   "data_stroke_filter.csv", "text/csv", icon=":material/download:")

st.markdown("## Kamus variabel")
k = pd.DataFrame(C.KAMUS, columns=["Nama asli", "Nama tampil", "Tipe", "Arti", "Contoh nilai"])
ui.table(k)
st.caption("Sumber: Kaggle Stroke Prediction Dataset (fedesoriano). Kolom id dibuang karena hanya nomor identitas.")
ui.next_page("views/tim.py", "Tim")
ui.footer()

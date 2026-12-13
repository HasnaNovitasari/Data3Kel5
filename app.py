import streamlit as st

import ui

st.set_page_config(page_title="Cek Stroke · Deteksi Dini Risiko Stroke", page_icon="assets/icon.svg", layout="wide")
ui.css()
st.logo("assets/logo.svg", size="large")

P = lambda f, t, i, **k: st.Page(f"views/{f}.py", title=t, icon=f":material/{i}:", **k)  # noqa: E731
nav = st.navigation({
    "Mulai": [P("beranda", "Beranda", "home", default=True)],
    "Kenali Data": [P("profil", "Profil Pasien", "groups"), P("risiko", "Siapa yang Lebih Berisiko?", "monitor_heart"),
                    P("rapikan", "Merapikan Data", "cleaning_services")],
    "Mengajari Komputer": [P("timpang", "Data Timpang", "balance"), P("model", "Perbandingan Model", "leaderboard"),
                           P("simulasi", "Simulasi Sensitivitas Alarm", "tune"), P("faktor", "Faktor Penting", "insights")],
    "Coba Sendiri": [P("cek", "Cek Risiko", "stethoscope")],
    "Tentang": [P("kesimpulan", "Kesimpulan & Rekomendasi", "task_alt"), P("metodologi", "Metodologi", "science"),
                P("data", "Lihat Data", "table_view"), P("tim", "Tim", "badge")],
}, expanded=True)
with st.sidebar:
    st.caption("Dashboard Final Project Data Mining dan Visualisasi B · Statistika ITS · "
               "Data: Kaggle Stroke Prediction Dataset (5.110 pasien)")
nav.run()

import streamlit as st
from ui import inject_css, sidebar_brand

st.set_page_config(
    page_title="Cek Stroke · Deteksi Dini Risiko Stroke",
    page_icon="icon.svg",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.logo("logo.svg", size="large")

P = lambda f, t, i, **k: st.Page(f"{f}.py", title=t, icon=i, **k)

pg = st.navigation(
    {
        "Mulai": [
            P("beranda", "Beranda", ":material/home:", default=True),
            P("profil", "Profil Dataset", ":material/dataset:"),
        ],
        "Eksplorasi": [
            P("timpang", "Ketimpangan Kelas", ":material/balance:"),
            P("faktor", "Faktor Risiko", ":material/analytics:"),
            P("risiko", "Segmen Risiko", ":material/warning:"),
        ],
        "Pemodelan": [
            P("metodologi", "Metodologi", ":material/science:"),
            P("model", "Perbandingan Model", ":material/leaderboard:"),
            P("simulasi", "Simulasi Ambang", ":material/tune:"),
        ],
        "Prediksi & Penutup": [
            P("cek", "Cek Risiko", ":material/health_and_safety:"),
            P("kesimpulan", "Kesimpulan & Saran", ":material/summarize:"),
            P("tim", "Tim & Sumber", ":material/groups:"),
        ],
    },
    position="sidebar",
)

inject_css()
sidebar_brand()
pg.run()

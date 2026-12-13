import streamlit as st

import content as C
import ui

f = ui.facts()
ui.hero("otak_ekg", "Kenali Risiko Stroke Lebih Awal",
        "Bisakah data kesehatan sederhana membantu menandai siapa yang perlu diperiksa lebih lanjut?",
        "Final Project Data Mining dan Visualisasi B")
ui.kpi_row([(ui.th(f["n"]), "pasien dalam data", "Kaggle Stroke Prediction Dataset", ""),
            (ui.th(f["n_stroke"]), "kasus stroke", f"hanya {ui.fmt(f['pct_stroke'], 1, True)} dari semua pasien", "coral"),
            ("10", "informasi per pasien", "usia, tekanan darah, gula darah, dll.", "sky"),
            ("5", "model dibandingkan", "dari regresi sampai XGBoost", "gold")], overlap=True)

st.markdown("## Kenapa stroke?")
c1, c2 = st.columns([1.35, 1])
with c1:
    st.markdown(
        '<div class="intro">Stroke terjadi ketika aliran darah ke otak terganggu, baik karena pembuluhnya tersumbat '
        'maupun pecah. Dampaknya bisa permanen, mulai dari kelumpuhan sampai kehilangan kemampuan bicara.</div>'
        '<div class="intro">Banyak faktor risikonya sebenarnya sudah tercatat di rekam medis: usia, tekanan darah, '
        'gula darah, berat badan. Kalau data sederhana ini bisa membantu menandai siapa yang berisiko, pemeriksaan '
        'bisa dilakukan <b>sebelum</b> stroke terjadi.</div>', unsafe_allow_html=True)
with c2:
    ui.analogy("Bukan pengganti dokter",
               "Dashboard ini membantu menandai siapa yang sebaiknya diperiksa lebih lanjut. "
               "Keputusan medis tetap di tangan tenaga kesehatan.")

st.markdown("## Lima pertanyaan yang dijawab")
rows = [C.RM[:3], C.RM[3:]]
n = 0
for row in rows:
    cols = st.columns(3)
    for col, (judul, tanya, jawab, page) in zip(cols, row):
        n += 1
        with col:
            ui.card(f'<span class="nolbl">{n}</span>', f"<p><b>{judul}</b></p><p>{tanya}</p>"
                    f'<p style="color:{ui.GREEN_DARK};font-weight:600">→ {jawab}</p>')
            st.page_link(page, label="Lihat jawabannya", icon=":material/arrow_forward:")

st.markdown("## Cara memakai dashboard ini")
ui.steps([("Ikuti menu dari atas ke bawah", "Urutannya mengikuti alur cerita: kenali data, lihat siapa yang berisiko, lalu modelnya."),
          ("Arahkan kursor ke grafik", "Angka lengkap muncul saat kursor diarahkan. Klik legenda untuk menyembunyikan kelompok."),
          ("Coba sendiri", "Di halaman Cek Risiko, masukkan data contoh dan lihat bagaimana model membaca risikonya.")])

ui.insight("Dari 5.110 pasien, hanya 249 yang stroke. Karena itu, keberhasilan model di sini diukur dari "
           "<b>berapa pasien stroke yang tertangkap</b>, bukan dari berapa persen tebakannya benar.")
ui.next_page("views/profil.py", "Profil Pasien")
ui.footer()

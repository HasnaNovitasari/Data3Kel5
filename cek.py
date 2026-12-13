import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import content as C
import model_io
import ui

raw = ui.pq("raw")
ui.banner("perawat_pasien", "Cek Risiko dengan Data Contoh",
          "Masukkan data seorang pasien dan lihat bagaimana model Random Forest membaca risikonya.")
ui.disclaimer("<b>Alat ini dibuat untuk tugas kuliah dan memakai data publik luar negeri.</b> Hasilnya bukan diagnosis dan "
              "tidak menggantikan pemeriksaan dokter. Jika ada gejala stroke (wajah mencong, lengan lemah, bicara pelo), "
              "segera ke IGD.")

WORK = {"Swasta": "Private", "Wiraswasta": "Self-employed", "PNS": "Govt_job", "Anak-anak": "children",
        "Belum pernah bekerja": "Never_worked"}
SMOKE = {"Tidak pernah merokok": "never smoked", "Mantan perokok": "formerly smoked", "Perokok aktif": "smokes",
         "Tidak diketahui": "Unknown"}

with st.form("cek"):
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Usia (tahun)", 0, 100, 50, 1)
        gender = st.radio("Gender", ["Laki-laki", "Perempuan"], index=1, horizontal=True)
        hyp = st.toggle("Punya hipertensi (tekanan darah tinggi)")
        heart = st.toggle("Punya penyakit jantung")
        married = st.toggle("Pernah menikah", value=True)
    with c2:
        work = st.selectbox("Jenis pekerjaan", list(WORK))
        res = st.radio("Tempat tinggal", ["Kota", "Desa"], horizontal=True)
        glu = st.number_input("Kadar glukosa rata-rata (mg/dL)", 50.0, 300.0, 100.0, 1.0)
        cb1, cb2 = st.columns([1.4, 1])
        with cb1:
            bmi = st.number_input("BMI (kg/m²)", 10.0, 60.0, 25.0, 0.1)
        with cb2:
            st.write("")
            st.write("")
            bmi_unknown = st.checkbox("Tidak tahu")
        smoke = st.selectbox("Status merokok", list(SMOKE))
    go_ = st.form_submit_button("Cek risiko", type="primary", use_container_width=True)

if go_:
    g = "Male" if gender == "Laki-laki" else "Female"
    if bmi_unknown:
        bmi = model_io.bmi_fill(g, age)
    row = {"gender": g, "age": float(age), "hypertension": int(hyp), "heart_disease": int(heart),
           "ever_married": "Yes" if married else "No", "work_type": WORK[work], "Residence_type": "Urban" if res == "Kota" else "Rural",
           "avg_glucose_level": float(glu), "bmi": float(bmi), "smoking_status": SMOKE[smoke]}
    p, thr, contrib = model_io.predict(row)
    st.session_state.setdefault("riwayat", []).append(
        {"Usia": age, "Gender": gender, "Hipertensi": "Ya" if hyp else "Tidak", "Penyakit jantung": "Ya" if heart else "Tidak",
         "Glukosa": glu, "BMI": round(bmi, 1), "Merokok": smoke, "Peluang (%)": round(p * 100, 1),
         "Hasil": "Perlu pemeriksaan lanjut" if p >= thr else "Belum terdeteksi berisiko tinggi"})
    if bmi_unknown:
        st.info(f"BMI diisi {ui.fmt(bmi, 1)}, yaitu nilai tengah BMI pasien {gender.lower()} kelompok usia {C.AGE_LABEL[model_io.age_group(age)]} di data latih.")

    c1, c2 = st.columns([1, 1.15])
    with c1:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, number=dict(suffix="%", valueformat=".1f", font=dict(color=ui.GREEN_DARK, size=46)),
            gauge=dict(axis=dict(range=[0, 100], ticksuffix="%"), bar=dict(color=ui.GREEN_DARK, thickness=.25),
                       steps=[dict(range=[0, 30], color=ui.GREEN_SOFT), dict(range=[30, thr * 100], color=ui.BUTTER),
                              dict(range=[thr * 100, 100], color="#F6D3C8")],
                       threshold=dict(line=dict(color=ui.CORAL, width=4), thickness=.9, value=thr * 100))))
        fig.update_layout(margin=dict(l=30, r=30, t=30, b=10))
        ui.show(fig, 280)
        ui.howto(f"jarum = perkiraan peluang dari model; garis coral = batas {ui.fmt(thr * 100, 1, True)} untuk menyebut pasien perlu diperiksa lanjut.")
    with c2:
        if p >= thr:
            ui.card("Perlu pemeriksaan lanjut", f"<p>Peluang yang diperkirakan model ({ui.fmt(p * 100, 1, True)}) melewati batas "
                    f"{ui.fmt(thr * 100, 1, True)}. Ini <b>bukan</b> berarti pasien pasti akan stroke: dari pasien uji yang ditandai seperti ini, "
                    "kira-kira 1 dari 6 yang benar-benar stroke. Artinya, profil ini layak dicek lebih lanjut ke tenaga kesehatan.</p>",
                    "priority_high", "butter")
        else:
            ui.card("Belum terdeteksi berisiko tinggi", f"<p>Peluang yang diperkirakan model ({ui.fmt(p * 100, 1, True)}) masih di bawah "
                    f"batas {ui.fmt(thr * 100, 1, True)}. Model tetap bisa keliru (sekitar 1 dari 5 pasien stroke di data uji terlewat), "
                    "jadi pemeriksaan rutin tetap penting.</p>", "check_circle", "soft")
        sub = raw[(raw.age_group == model_io.age_group(age)) & (raw.hypertension == int(hyp))]
        if len(sub):
            ui.card("Pembanding dari data", f"<p>Di data, pasien kelompok usia {C.AGE_LABEL[model_io.age_group(age)]} "
                    f"{'dengan' if hyp else 'tanpa'} hipertensi: <b>{ui.fmt(sub.stroke.mean() * 100, 1, True)}</b> mengalami stroke "
                    f"(n = {ui.th(len(sub))}).</p>", "groups")

    st.markdown("### Apa yang paling menggeser perkiraan?")
    desc = {"age": f"Usia {age} tahun", "avg_glucose_level": f"Glukosa {ui.fmt(glu, 0)} mg/dL", "bmi": f"BMI {ui.fmt(bmi, 1)}",
            "hypertension": "Hipertensi: " + ("ya" if hyp else "tidak"), "heart_disease": "Penyakit jantung: " + ("ya" if heart else "tidak"),
            "gender": f"Gender: {gender.lower()}", "ever_married": "Pernah menikah" if married else "Belum menikah",
            "work_type": f"Pekerjaan: {work.lower()}", "Residence_type": f"Tinggal di {res.lower()}", "smoking_status": smoke}
    top = contrib[contrib.abs() > 1e-6].head(3)
    if top.empty:
        st.caption("Profil ini sangat dekat dengan rata-rata pasien di data latih, jadi tidak ada faktor yang menonjol.")
    else:
        c1, c2 = st.columns([1.3, 1])
        with c1:
            t = top.iloc[::-1]
            fig = go.Figure(go.Bar(x=t.values, y=[desc[v] for v in t.index], orientation="h",
                                   marker_color=[ui.CORAL if v > 0 else ui.SKY for v in t.values],
                                   hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
            fig.add_vline(x=0, line_color=ui.MUTED)
            fig.update_xaxes(title="← menurunkan  ·  menaikkan →")
            ui.show(fig, 220)
        with c2:
            kal = []
            for v, val in top.items():
                arah = "menaikkan" if val > 0 else "menurunkan"
                kal.append(f"<li><b>{desc[v]}</b> {arah} perkiraan risiko dibanding pasien rata-rata.</li>")
            ui.card("Dibaca begini", f"<ul style='margin:0;padding-left:1.1rem'>{''.join(kal)}</ul>"
                    + ui.tech("kontribusi dari Logistic Regression: koefisien × (nilai pasien − rata-rata data latih)", ret=True), "psychology")
    ui.card("Saran umum", "<p>Kontrol tekanan darah dan gula darah secara rutin, jaga berat badan, berhenti merokok, dan "
            "konsultasikan hasil pemeriksaan ke fasilitas kesehatan terdekat. Saran ini bersifat umum, bukan anjuran medis pribadi.</p>",
            "health_and_safety", "sky")

if st.session_state.get("riwayat"):
    st.markdown("### Riwayat cek di sesi ini")
    st.dataframe(pd.DataFrame(st.session_state["riwayat"]), use_container_width=True, hide_index=True)
    if st.button("Hapus riwayat"):
        st.session_state["riwayat"] = []
        st.rerun()

ui.next_page("views/kesimpulan.py", "Kesimpulan & Rekomendasi")
ui.footer()

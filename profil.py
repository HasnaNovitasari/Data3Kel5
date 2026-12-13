import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import content as C
import ui

raw = ui.pq("raw").copy()
f = ui.facts()
ui.banner("perawat_pasien", "Dari 100 Pasien, Hanya 5 yang Stroke",
          "Kenalan dulu dengan 5.110 pasien di dalam data: siapa mereka dan apa saja yang dicatat.", rm=1)

with st.sidebar:
    st.markdown("**Filter halaman ini**")
    g_opt = {"Laki-laki": "Male", "Perempuan": "Female", "Lainnya": "Other"}
    g_sel = st.multiselect("Gender", list(g_opt), default=list(g_opt))
    a_sel = st.multiselect("Kelompok usia", C.AGE_GROUPS, default=C.AGE_GROUPS, format_func=lambda g: C.AGE_LABEL[g])
    r_opt = {"Kota": "Urban", "Desa": "Rural"}
    r_sel = st.multiselect("Tempat tinggal", list(r_opt), default=list(r_opt))

d = raw[raw.gender.isin([g_opt[x] for x in g_sel]) & raw.age_group.isin(a_sel) & raw.Residence_type.isin([r_opt[x] for x in r_sel])]
if d.empty:
    st.warning("Tidak ada pasien yang cocok dengan filter. Coba longgarkan pilihan di sidebar.")
    st.stop()
pct = d.stroke.mean() * 100
st.caption(f"Menampilkan **{ui.th(len(d))}** dari {ui.th(len(raw))} pasien.")

ui.intro("Setiap baris data mewakili satu pasien dengan sepuluh informasi: usia, gender, tekanan darah, penyakit jantung, "
         "status menikah, pekerjaan, tempat tinggal, gula darah, berat badan (BMI), dan kebiasaan merokok. "
         "Yang ingin ditebak adalah satu kolom: pernah stroke atau tidak.")
ui.kpi_row([(ui.th(len(d)), "pasien", None, ""), (ui.fmt(pct, 1, True), "mengalami stroke", f"{ui.th(d.stroke.sum())} orang", "coral"),
            (ui.fmt(d.age.mean(), 1), "rata-rata usia (tahun)", None, "sky"),
            (ui.fmt(d.hypertension.mean() * 100, 1, True), "punya hipertensi", None, "gold"),
            (ui.fmt(d.heart_disease.mean() * 100, 1, True), "punya penyakit jantung", None, "")])

c1, c2 = st.columns([1.1, 1])
with c1:
    k = int(round(pct))
    k = min(max(k, 0), 100)
    icons = "".join(f'<span style="color:{ui.CORAL if i >= 100 - k else ui.SKY}">person</span>' for i in range(100))
    st.markdown(f"### Dari 100 pasien, {k} yang stroke")
    st.markdown(f'<div class="icons" style="grid-template-columns:repeat(20,1fr)" role="img" '
                f'aria-label="{k} dari 100 pasien stroke">{icons}</div>', unsafe_allow_html=True)
    ui.howto(f"setiap ikon mewakili 1 dari 100 pasien; ikon <b style='color:{ui.CORAL}'>coral</b> = stroke, "
             f"<b style='color:{ui.SKY}'>biru</b> = tidak stroke.")
with c2:
    ui.analogy("Jebakan akurasi",
               "Bayangkan satpam yang selalu bilang \"semua aman\". Ia benar 95 dari 100 kali, tapi tidak pernah "
               "menangkap siapa pun. Komputer bisa berperilaku sama: menebak \"tidak stroke\" untuk semua pasien dan "
               "tetap terlihat akurat.")
    ui.tech(f"Akurasi model yang menebak semua 'tidak stroke' = {ui.fmt(f['baseline_acc'] * 100, 1, True)}")

st.markdown("## Seperti apa pasiennya?")
t1, t2 = st.tabs(["Angka (usia, gula darah, BMI)", "Kategori"])
with t1:
    v = st.segmented_control("Pilih variabel", ["age", "avg_glucose_level", "bmi"], default="age",
                             format_func=lambda x: C.VAR[x], key="pv")
    v = v or "age"
    split = st.toggle("Warnai per status stroke", value=False)
    dd = d.dropna(subset=[v]).assign(status=lambda x: x.stroke.map({0: "Tidak stroke", 1: "Stroke"}))
    if split:
        fig = px.histogram(dd, x=v, color="status", nbins=40, barmode="overlay", opacity=.75,
                           color_discrete_map=ui.CLASS_COLOR, histnorm="percent",
                           labels={v: C.UNIT[v], "status": ""})
        fig.update_yaxes(title="Persentase dalam kelompok (%)")
    else:
        fig = px.histogram(dd, x=v, nbins=40, color_discrete_sequence=[ui.GREEN], labels={v: C.UNIT[v]})
        fig.update_yaxes(title="Jumlah pasien")
    fig.update_traces(hovertemplate="%{x}<br>%{y:.1f}<extra></extra>")
    ui.show(fig, 360)
    ui.howto("tinggi batang = banyaknya pasien pada rentang nilai itu."
             + (" Dengan pewarnaan per status, tinggi batang dibaca sebagai persentase di dalam kelompoknya sendiri." if split else ""))
with t2:
    v2 = st.selectbox("Pilih variabel", C.CAT_VARS, format_func=lambda x: C.VAR[x], key="pc")
    cnt = d[v2].astype(str).map(lambda x: C.CAT[v2].get(x, x)).value_counts().sort_values()
    fig = go.Figure(go.Bar(x=cnt.values, y=cnt.index, orientation="h", marker_color=ui.GREEN,
                           text=[ui.th(x) for x in cnt.values], textposition="outside",
                           hovertemplate="%{y}: %{x} pasien<extra></extra>"))
    fig.update_xaxes(title="Jumlah pasien")
    ui.show(fig, 340)
    ui.howto("panjang batang = jumlah pasien pada kategori itu.")

ui.insight(f"Usia pasien sangat beragam ({ui.fmt(f['age_min'], 2)}–{ui.fmt(f['age_max'], 0)} tahun), sedangkan kadar gula darah "
           "punya <b>dua puncak</b>, sekitar 70–110 dan 200–220 mg/dL. Kasus stroke hanya sedikit, sehingga perlu "
           "perhatian khusus saat melatih model.")
ui.next_page("views/risiko.py", "Siapa yang Lebih Berisiko?")
ui.footer()

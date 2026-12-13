import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import content as C
import ui

raw = ui.pq("raw")
f = ui.facts()
cr = ui.pq("cat_rate")
spear = ui.pq("spearman").set_index("var")
ui.banner("alat_bantu", "Usia Paling Membedakan Pasien Stroke",
          "Membandingkan pasien stroke dan tidak stroke: dari usia, gula darah, sampai penyakit penyerta.", rm=2)
ui.intro("Di halaman ini pasien dibagi dua kelompok: yang pernah stroke dan yang tidak. "
         "Kalau sebuah informasi sangat berbeda antara dua kelompok ini, informasi itu kemungkinan berguna untuk mengenali risiko.")
dd = raw.assign(status=raw.stroke.map({0: "Tidak stroke", 1: "Stroke"}))


def box(v, h=360):
    fig = px.box(dd, x="status", y=v, color="status", color_discrete_map=ui.CLASS_COLOR, points=False,
                 category_orders={"status": ["Tidak stroke", "Stroke"]}, labels={v: C.UNIT[v], "status": ""})
    fig.update_layout(showlegend=False)
    ui.show(fig, h)


# A. usia
st.markdown("## Pasien stroke jauh lebih tua")
c1, c2 = st.columns([1.1, 1])
with c1:
    box("age", 380)
    ui.howto("kotak = rentang usia separuh pasien di tengah; garis di dalam kotak = usia tengah (median).")
with c2:
    a0, a1 = f["age_q"]["0"], f["age_q"]["1"]
    st.markdown(f'<div class="card" style="text-align:center"><div style="display:flex;justify-content:space-around;align-items:center">'
                f'<div><div class="big coral">±{ui.fmt(a1[1], 0)}</div><p>tahun, usia tengah pasien <b>stroke</b></p></div>'
                f'<div style="font-weight:800;color:{ui.MUTED}">vs</div>'
                f'<div><div class="big sky">±{ui.fmt(a0[1], 0)}</div><p>tahun, usia tengah pasien <b>tidak stroke</b></p></div></div></div>',
                unsafe_allow_html=True)
    under30 = int(((raw.stroke == 1) & (raw.age < 30)).sum())
    ui.card("Yang terlihat", f"<p>Separuh pasien stroke berusia sekitar <b>{ui.fmt(a1[0], 0)}–{ui.fmt(a1[2], 0)} tahun</b>, "
            f"sedangkan pasien tidak stroke sekitar {ui.fmt(a0[0], 0)}–{ui.fmt(a0[2], 0)} tahun. Hanya {under30} dari 249 pasien "
            f"stroke yang berusia di bawah 30 tahun.</p>" + ui.tech(f"Spearman usia–stroke {ui.fmt(spear.loc['age', 'stroke'], 2)}", ret=True),
            "elderly")

# B. glukosa & BMI
st.markdown("## Gula darah tinggi lebih sering pada pasien stroke")
c1, c2, c3 = st.columns([1, 1, .9])
with c1:
    box("avg_glucose_level")
with c2:
    box("bmi")
with c3:
    ui.card("Gula darah", f"<p>Seperempat pasien stroke punya glukosa di atas <b>±{ui.fmt(f['glu_q3']['1'], 0)} mg/dL</b>, "
            f"sedangkan pada pasien tidak stroke batas itu sekitar <b>±{ui.fmt(f['glu_q3']['0'], 0)} mg/dL</b>.</p>", "bloodtype")
    ui.card("Berat badan (BMI)", "<p>Kotak kedua kelompok hampir sejajar. BMI <b>tidak banyak membedakan</b> pasien stroke "
            "dan tidak stroke di data ini.</p>", "monitor_weight")
ui.howto("titik di luar kotak tidak ditampilkan agar bentuk kotak lebih jelas; arahkan kursor untuk melihat nilai kuartil.")
ui.tech(f"Spearman glukosa–stroke {ui.fmt(spear.loc['avg_glucose_level', 'stroke'], 2)} · BMI–stroke {ui.fmt(spear.loc['bmi', 'stroke'], 2)}")

# C. penyakit penyerta
st.markdown("## Penyakit penyerta berkaitan dengan stroke")


def rate(v, k):
    r = cr[(cr.variabel == v) & (cr.kategori == k)]
    return float(r.pct_stroke.iloc[0])


h1, h0, t1, t0 = rate("heart_disease", "1"), rate("heart_disease", "0"), rate("hypertension", "1"), rate("hypertension", "0")
c1, c2 = st.columns([1.5, 1])
with c1:
    fig = go.Figure()
    fig.add_bar(name="Punya", x=["Penyakit jantung", "Hipertensi"], y=[h1, t1], marker_color=ui.CORAL,
                text=[ui.fmt(h1, 1, True), ui.fmt(t1, 1, True)], textposition="outside",
                hovertemplate="%{x}, punya: %{y:.1f}% stroke<extra></extra>")
    fig.add_bar(name="Tidak punya", x=["Penyakit jantung", "Hipertensi"], y=[h0, t0], marker_color=ui.SKY,
                text=[ui.fmt(h0, 1, True), ui.fmt(t0, 1, True)], textposition="outside",
                hovertemplate="%{x}, tidak punya: %{y:.1f}% stroke<extra></extra>")
    fig.update_layout(barmode="group", yaxis_title="Persentase stroke (%)", yaxis_range=[0, 21])
    ui.show(fig, 360)
    ui.howto("tinggi batang = persentase pasien dalam kelompok itu yang mengalami stroke.")
with c2:
    ui.kpi(f"{ui.fmt(h1 / h0, 0)}×", "lebih sering stroke pada pasien dengan penyakit jantung",
           f"{ui.fmt(h1, 1, True)} vs {ui.fmt(h0, 1, True)}", "coral")
    st.write("")
    ui.kpi(f"{ui.fmt(t1 / t0, 0)}×", "lebih sering stroke pada pasien dengan hipertensi",
           f"{ui.fmt(t1, 1, True)} vs {ui.fmt(t0, 1, True)}", "gold")
    ui.tech(f"Spearman hipertensi–stroke {ui.fmt(spear.loc['hypertension', 'stroke'], 2)} · penyakit jantung–stroke "
            f"{ui.fmt(spear.loc['heart_disease', 'stroke'], 2)}")

# D. penjelajah kategori
st.markdown("## Jelajahi kategori lain")
v = st.selectbox("Pilih informasi", [x for x in C.CAT_VARS if x not in ("heart_disease", "hypertension")],
                 format_func=lambda x: C.VAR[x])
sub = cr[cr.variabel == v].copy()
sub["label"] = sub.kategori.map(lambda x: C.CAT[v].get(x, x))
sub = sub.sort_values("pct_stroke")
c1, c2 = st.columns([1.5, 1])
with c1:
    fig = go.Figure(go.Bar(x=sub.pct_stroke, y=sub.label, orientation="h", marker_color=ui.GREEN,
                           text=[f"{ui.fmt(p, 1, True)}  (n = {ui.th(n)})" for p, n in zip(sub.pct_stroke, sub.n)],
                           textposition="outside", hovertemplate="%{y}: %{x:.1f}% stroke<extra></extra>"))
    fig.add_vline(x=f["pct_stroke"], line_dash="dash", line_color=ui.CORAL,
                  annotation_text=f"rata-rata {ui.fmt(f['pct_stroke'], 1, True)}", annotation_position="top")
    fig.update_xaxes(title="Persentase stroke (%)", range=[0, max(sub.pct_stroke) * 1.45 + 1])
    ui.show(fig, 320)
    ui.howto("garis putus-putus = persentase stroke seluruh pasien (4,9%). Batang yang jauh dari garis berarti kelompoknya berbeda.")
with c2:
    notes = {
        "gender": ("Hampir sama", "<p>Laki-laki 5,1% vs perempuan 4,7%: selisihnya kecil. Gender \"Lainnya\" hanya 1 pasien.</p>"),
        "Residence_type": ("Hampir sama", "<p>Kota 5,2% vs desa 4,5%. Tempat tinggal tidak banyak membedakan.</p>"),
        "ever_married": ("Hati-hati membaca", "<p>Pernah menikah 6,6% vs belum 1,7% terlihat besar, tetapi kelompok belum "
                                             "menikah didominasi <b>usia muda</b>. Perbedaannya ikut terbawa usia.</p>"
                         + ui.tech("Cramér's V menikah–pekerjaan 0,57", ret=True)),
        "work_type": ("Hati-hati membaca", "<p>Kelompok \"anak-anak\" dan \"belum pernah bekerja\" hampir tidak ada yang stroke "
                                           "karena usianya muda. Wiraswasta tertinggi (7,9%) karena rata-rata lebih tua.</p>"
                      + ui.tech("Cramér's V menikah–pekerjaan 0,57", ret=True)),
        "smoking_status": ("Mantan perokok tertinggi", "<p>Mantan perokok punya persentase stroke tertinggi (7,9%), lebih "
                                                       "tinggi dari perokok aktif, karena mantan perokok umumnya lebih tua.</p>"
                           + ui.tech("Cramér's V menikah–merokok 0,34 · pekerjaan–merokok 0,30", ret=True)),
    }
    t, b = notes[v]
    ui.card(t, b, "info", "sky")

# E. korelasi
with st.expander("Untuk yang ingin lebih teknis: korelasi antarvariabel"):
    t1, t2 = st.tabs(["Spearman (angka dan biner)", "Cramér's V (kategorik)"])
    with t1:
        m = spear.copy()
        m.index = m.columns = [C.VAR[c] for c in m.columns]
        fig = px.imshow(m.round(2), text_auto=".2f", color_continuous_scale=ui.HEAT, zmin=-.1, zmax=1, aspect="auto")
        ui.show(fig, 420)
        ui.howto("angka mendekati 0 = hubungan lemah, mendekati 1 = hubungan kuat. Usia–BMI 0,38 adalah yang tertinggi di antara prediktor.")
    with t2:
        m = ui.pq("cramer").set_index("var")
        m.index = m.columns = [C.VAR[c] for c in m.columns]
        fig = px.imshow(m.round(2), text_auto=".2f", color_continuous_scale=ui.HEAT, zmin=0, zmax=1, aspect="auto")
        ui.show(fig, 440)
        ui.howto("Cramér's V 0–1; tidak ada pasangan di atas 0,7, jadi tidak ada variabel yang benar-benar tumpang tindih.")

ui.insight("Usia adalah pembeda paling jelas, disusul <b>penyakit jantung, hipertensi, dan gula darah tinggi</b>. "
           "Status menikah dan pekerjaan terlihat berbeda, tetapi sebagian besar karena ikut terbawa usia.")
ui.next_page("views/rapikan.py", "Merapikan Data")
ui.footer()

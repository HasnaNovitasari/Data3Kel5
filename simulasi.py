import numpy as np
import plotly.graph_objects as go
import streamlit as st

import content as C
import ui

tm = ui.pq("test_metrics").set_index("model")
proba = ui.pq("test_proba")
y = proba.y_true.to_numpy()
ui.banner("otak_ekg", "Atur Sensitivitas Alarm, Lihat Akibatnya",
          "Geser batas peluang dan lihat berapa pasien stroke yang tertangkap, terlewat, dan berapa alarm palsunya.", rm=4)
ui.intro("Model tidak langsung berkata \"stroke\" atau \"tidak\". Ia memberi <b>peluang</b> antara 0 dan 1. Pasien baru disebut "
         "berisiko kalau peluangnya melewati batas tertentu, yang disebut <b>threshold</b>.")
ui.analogy("Seperti detektor logam di bandara",
           "Kalau terlalu sensitif, semua orang berbunyi dan antrean panjang. Kalau terlalu longgar, barang berbahaya lolos. "
           "Batasnya dicari yang paling pas, dan untuk skrining stroke kita lebih rela banyak yang diperiksa ulang daripada ada yang lolos.")

c1, c2, c3 = st.columns([1, 2.2, .9])
with c1:
    m = st.selectbox("Model", C.MODEL_ORDER, format_func=lambda x: C.MODEL[x])
best = float(tm.loc[m, "threshold"])
key = f"thr_{m}"
if key not in st.session_state:
    st.session_state[key] = round(best / .005) * .005
with c3:
    st.write("")
    st.write("")
    if st.button("Reset ke terpilih", use_container_width=True, icon=":material/restart_alt:"):
        st.session_state[key] = round(best / .005) * .005
with c2:
    thr = st.slider("Threshold (batas peluang)", 0.0, 1.0, step=0.005, key=key, format="%.3f")
p = proba[f"p_{m}"].to_numpy()


def cm(t):
    pr = p >= t
    tp = int((pr & (y == 1)).sum()); fn = int((~pr & (y == 1)).sum())
    fp = int((pr & (y == 0)).sum()); tn = int((~pr & (y == 0)).sum())
    rec = tp / (tp + fn) if tp + fn else 0
    prec = tp / (tp + fp) if tp + fp else 0
    f2 = 5 * prec * rec / (4 * prec + rec) if prec + rec else 0
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / den if den else 0
    return tp, fn, fp, tn, rec, prec, f2, mcc


tp, fn, fp, tn, rec, prec, f2, mcc = cm(thr)
b = cm(best)
st.markdown(f'<div class="kpirow" style="grid-template-columns:repeat(4,1fr);margin:.4rem 0 1rem">'
            f'{ui.kpi_html(tp, "pasien stroke tertangkap", "benar ditandai berisiko", "")}'
            f'{ui.kpi_html(fn, "pasien stroke terlewat", "dianggap aman, padahal stroke", "coral")}'
            f'{ui.kpi_html(fp, "alarm palsu", "tidak stroke, tapi ikut dicurigai", "gold")}'
            f'{ui.kpi_html(tn, "aman dengan benar", "tidak stroke, dinyatakan aman", "sky")}</div>', unsafe_allow_html=True)
ratio = (tp + fp) / tp if tp else None
kal = (f"Dari {tp + fn} pasien stroke, <b>{tp}</b> tertangkap dan <b>{fn}</b> terlewat. Ada <b>{fp}</b> pasien tidak stroke "
       f"yang ikut dicurigai")
kal += f", jadi dari sekitar <b>{ui.fmt(ratio, 0)}</b> orang yang dicurigai, 1 benar-benar stroke." if ratio else "."
st.markdown(f'<div class="card soft"><p style="font-size:16.5px;margin:0">{kal}</p></div>', unsafe_allow_html=True)

st.write("")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Recall", ui.fmt(rec, 3), delta=ui.fmt(rec - b[4], 3) if abs(rec - b[4]) > 1e-9 else None)
k2.metric("Precision", ui.fmt(prec, 3), delta=ui.fmt(prec - b[5], 3) if abs(prec - b[5]) > 1e-9 else None)
k3.metric("F2", ui.fmt(f2, 3), delta=ui.fmt(f2 - b[6], 3) if abs(f2 - b[6]) > 1e-9 else None)
k4.metric("MCC", ui.fmt(mcc, 3), delta=ui.fmt(mcc - b[7], 3) if abs(mcc - b[7]) > 1e-9 else None)
st.caption(f"Selisih dibandingkan threshold terpilih {C.MODEL[m]} ({ui.fmt(best, 3)}).")

c1, c2 = st.columns([1.5, 1])
with c1:
    grid = np.round(np.arange(0, 1.0001, .005), 3)
    vals = np.array([cm(t)[4:7] for t in grid])
    fig = go.Figure()
    for i, (nm, col) in enumerate([("Recall", ui.CORAL), ("Precision", ui.SKY), ("F2", ui.GREEN)]):
        fig.add_scatter(x=grid, y=vals[:, i], mode="lines", name=nm, line=dict(color=col, width=3 if nm == "F2" else 2),
                        hovertemplate=nm + " %{y:.3f} pada threshold %{x:.3f}<extra></extra>")
    fig.add_vline(x=thr, line_color=ui.GREEN_DARK, line_width=2, annotation_text="posisi slider")
    fig.add_scatter(x=[best], y=[b[6]], mode="markers", name="Threshold terpilih",
                    marker=dict(symbol="star", size=16, color=ui.GOLD, line=dict(color=ui.GREEN_DARK, width=1)))
    fig.update_layout(xaxis_title="Threshold", yaxis_title="Nilai", yaxis_range=[0, 1.02])
    ui.show(fig, 360)
    ui.howto("geser ke kiri: recall naik tetapi precision turun. Bintang emas = threshold terpilih saat latihan.")
with c2:
    st.markdown(f"**{ui.th(len(y))} pasien uji**")
    order = np.argsort(-y * 2 - (p >= thr))
    colors = []
    for i in order:
        pr = p[i] >= thr
        colors.append(ui.GREEN if (pr and y[i]) else ui.CORAL if y[i] else ui.GOLD if pr else "#E6EEEA")
    cells = "".join(f'<span style="background:{c}"></span>' for c in colors)
    st.markdown(f'<div class="mini" style="grid-template-columns:repeat(34,1fr)" role="img" aria-label="Grid pasien uji">{cells}</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="howto" style="margin-top:.5rem"><b style="color:{ui.GREEN}">■</b> tertangkap · '
                f'<b style="color:{ui.CORAL}">■</b> terlewat · <b style="color:{ui.GOLD}">■</b> alarm palsu · '
                f'<b style="color:#B8C7C0">■</b> aman dengan benar</div>', unsafe_allow_html=True)

ui.insight("Menurunkan threshold menangkap lebih banyak pasien stroke, tetapi alarm palsu ikut bertambah. "
           "Untuk skrining, pasien yang terlewat lebih berbahaya, sehingga threshold dipilih dengan skor F2 yang lebih mementingkan recall.")
ui.next_page("views/faktor.py", "Faktor Penting")
ui.footer()

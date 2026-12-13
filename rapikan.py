import pandas as pd
import streamlit as st

import content as C
import ui

f = ui.facts()
ui.banner("rumah_sakit", "Merapikan Data Tanpa Membuang Pasien Stroke",
          "Sebelum dipakai melatih komputer, data diperiksa dan dirapikan dulu, tanpa kehilangan kasus stroke yang sudah sedikit.", rm=1)
ui.intro("Data rumah sakit jarang sempurna. Di data ini, satu-satunya yang kosong adalah BMI. Cara mengisinya ternyata "
         "cukup menentukan, karena pasien yang BMI-nya kosong justru lebih sering stroke.")

ui.steps([("Cek data kosong", f"Hanya BMI yang kosong: {ui.th(f['bmi_missing'])} pasien. Tidak ada data ganda."),
          ("BMI diisi, bukan dibuang", f"Kalau dibuang, {f['bmi_missing_stroke']} dari {f['n_stroke']} pasien stroke ikut hilang."),
          ("Bagi data 80 : 20", f"{ui.th(f['n_train'])} pasien untuk belajar, {ui.th(f['n_test'])} untuk ujian. Proporsi stroke dijaga sama."),
          ("Isi BMI dari data latih", "Pakai nilai tengah BMI pasien dengan gender dan kelompok usia yang sama.")])

c1, c2 = st.columns(2)
with c1:
    st.markdown(f'<div class="card" style="text-align:center"><h4 style="justify-content:center">Kenapa BMI tidak dibuang?</h4>'
                f'<div style="display:flex;justify-content:space-around;align-items:center;margin:.6rem 0">'
                f'<div><div class="big coral">{ui.fmt(f["pct_stroke_bmi_missing"], 1, True)}</div><p>stroke pada pasien yang<br>BMI-nya <b>kosong</b></p></div>'
                f'<div style="font-weight:800;color:{ui.MUTED}">vs</div>'
                f'<div><div class="big sky">{ui.fmt(f["pct_stroke_bmi_ok"], 1, True)}</div><p>stroke pada pasien yang<br>BMI-nya <b>terisi</b></p></div></div>'
                f'<p>Membuang 201 baris berarti membuang {f["bmi_missing_stroke"]} pasien stroke ({ui.fmt(f["bmi_missing_stroke"] / f["n_stroke"] * 100, 1, True)} '
                f'dari semua kasus stroke).</p></div>', unsafe_allow_html=True)
with c2:
    ui.analogy("Soal ujian tidak boleh bocor",
               "Data dibagi dulu, baru BMI diisi. Nilai pengisinya dihitung hanya dari data latih, supaya data ujian "
               "benar-benar \"belum pernah dilihat\" komputer, seperti soal ujian yang tidak boleh bocor ke siswa.")
    ui.card("Catatan lain", f"<p>{f['dup']} data ganda · {f['under2']} pasien berusia di bawah 2 tahun tetap dipertahankan · "
            f"{ui.th(f['smoke_unknown'])} status merokok \"tidak diketahui\" dijadikan kategori sendiri · "
            f"{f['gender_other']} pasien gender \"lainnya\".</p>", "fact_check")

st.markdown("## Nilai pengisi BMI")
m = ui.pq("bmi_median")
tab = m.pivot(index="age_group", columns="gender", values="median_bmi").reindex(C.AGE_GROUPS)
tab.index = [C.AGE_LABEL[g] for g in tab.index]
tab.columns = [C.CAT["gender"].get(c, c) for c in tab.columns]
c1, c2 = st.columns([1.2, 1])
with c1:
    st.dataframe(tab.astype(float).style.format(lambda v: ui.fmt(v, 2), na_rep="–")
                 .background_gradient(cmap="Greens", axis=None).highlight_null(color="#FFFFFF").set_properties(**{"text-align": "right"}),
                 use_container_width=True)
    ui.howto("misalnya, pasien perempuan berusia 45–<60 tahun yang BMI-nya kosong diisi dengan nilai di sel itu. "
             "Makin tua warnanya, makin besar BMI.")
with c2:
    ui.card("Hasil pengisian", f"<p>Rata-rata BMI data latih hampir tidak berubah: {ui.fmt(f['bmi_before_mean'], 2)} → "
            f"{ui.fmt(f['bmi_after_mean'], 2)}. Nilai tengahnya {ui.fmt(f['bmi_before_median'], 1)} → {ui.fmt(f['bmi_after_median'], 1)}.</p>"
            "<p>BMI anak-anak jauh lebih kecil daripada orang dewasa, jadi mengisi semua yang kosong dengan satu angka "
            "yang sama akan keliru. Itulah alasan pengisiannya dibedakan per kelompok usia.</p>", "monitor_weight", "soft")
    bt = f["box_tidwell"]
    ui.tech(f"Box-Tidwell (uji linearitas logit) p usia {ui.fmt(bt['age'], 3)} · glukosa {ui.fmt(bt['avg_glucose_level'], 3)} · "
            f"BMI {ui.fmt(bt['bmi'], 3)} → semua di atas 0,05/3, asumsi terpenuhi")

ui.insight("BMI yang kosong <b>diisi, bukan dibuang</b>, karena kelompok ini justru lebih sering stroke. "
           "Pengisian dilakukan setelah data dibagi agar data ujian tetap bersih.")
ui.next_page("views/timpang.py", "Data Timpang")
ui.footer()

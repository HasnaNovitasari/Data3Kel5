import json
from importlib.metadata import version

import pandas as pd
import streamlit as st

import content as C
import ui

f = ui.facts()
ui.banner("dokter_ct", "Metodologi Lengkap",
          "Untuk yang ingin melihat detail teknis: urutan analisis, parameter, dan uji statistik.")

st.markdown("## Alur analisis")
flow = [("Data mentah", "5.110 × 12"), ("Pemeriksaan", "missing, duplikat, nilai aneh"), ("Split 80:20", "stratified, seed 42"),
        ("Imputasi BMI", "median gender × usia"), ("Encoding & scaling", "one-hot; scaling LR/KNN"),
        ("6 × 5 kombinasi", "CV 5-fold, PR-AUC"), ("Tuning", "Grid / Randomized (25)"), ("Threshold", "TunedThreshold, F2"),
        ("Pemilihan", "out-of-fold F2 & MCC"), ("Uji data uji", "+ bootstrap 2.000×"), ("Uji antarmodel", "CV 5×5, Friedman–Nemenyi"),
        ("Interpretasi", "permutation 30× & koefisien LR")]
html = "".join(f'<div class="step"><div class="n">{i + 1}</div><b>{a}</b><span>{b}</span></div>' for i, (a, b) in enumerate(flow))
st.markdown(f'<div class="steps" style="grid-template-columns:repeat(6,1fr)">{html}</div>', unsafe_allow_html=True)

t1, t2, t3, t4 = st.tabs(["Parameter terbaik", "Interval kepercayaan", "Uji antarmodel", "Uji asumsi"])
with t1:
    tun = ui.pq("tuning")
    oof = ui.pq("oof").set_index("model")
    rows = []
    for _, r in tun.iterrows():
        bp = json.loads(r.best_params)
        rows.append({"Model": C.MODEL[r.model], "Resampling": C.RS[r.resampling], "Parameter": ", ".join(f"{k}={v}" for k, v in bp.items()),
                     "PR-AUC CV": r.cv_pr_auc, "Threshold": r.threshold, "PR-AUC OOF": oof.loc[r.model, "pr_auc"],
                     "ROC-AUC OOF": oof.loc[r.model, "roc_auc"], "F2 OOF": oof.loc[r.model, "f2"], "MCC OOF": oof.loc[r.model, "mcc"]})
    ui.table(pd.DataFrame(rows), sel=3, best_cols=["PR-AUC OOF", "ROC-AUC OOF", "F2 OOF", "MCC OOF"],
             fmt_map={c: (lambda v: ui.fmt(v, 4)) for c in ["PR-AUC CV", "PR-AUC OOF", "ROC-AUC OOF", "F2 OOF", "MCC OOF"]})
    st.caption("Grid LR: C ∈ {0,01; 0,1; 1; 10; 100}, penalti L1/L2. DT: kedalaman 3–10, min. data per daun 1–40. KNN: k 5–61, bobot "
               "uniform/jarak. RF dan XGBoost: RandomizedSearchCV 25 iterasi. Semua dengan StratifiedKFold 5 lipatan, seed 42.")
with t2:
    ci = ui.pq("bootstrap_ci")
    rows = []
    for m in C.MODEL_ORDER:
        d = ci[ci.model == m].set_index("metrik")
        rows.append({"Model": C.MODEL[m], **{C.METRIC[k]: f"{ui.fmt(d.loc[k, 'nilai'], 3)} [{ui.fmt(d.loc[k, 'lo'], 3)}; {ui.fmt(d.loc[k, 'hi'], 3)}]"
                                              for k in ["pr_auc", "recall", "f2", "mcc"]}})
    ui.table(pd.DataFrame(rows), sel=0)
    st.caption("Bootstrap persentil 2.000 kali pada data uji (pasangan label–probabilitas diambil ulang). Interval antarmodel saling tumpang tindih.")
with t3:
    rep = ui.pq("repeated_cv")
    st.markdown(f"Friedman χ² = **{ui.fmt(f['friedman_chi2'], 3)}**, {ui.pv(f['friedman_p'])}. Rata-rata PR-AUC 25 lipatan: "
                + " · ".join(f"{C.MODEL[m]} {ui.fmt(v, 4)}" for m, v in rep.groupby("model").pr_auc.mean().sort_values(ascending=False).items()))
    nem = ui.pq("nemenyi").set_index("model").loc[["LR", "DT", "KNN", "RF", "XGB"], ["LR", "DT", "KNN", "RF", "XGB"]]
    st.dataframe(nem.style.format(lambda v: ui.fmt(v, 4)).map(lambda v: f"background-color:{ui.BUTTER};font-weight:700" if v < .05 else ""),
                 use_container_width=True)
with t4:
    bt = f["box_tidwell"]
    ui.card("Box-Tidwell (linearitas logit)", f"<p>p usia {ui.fmt(bt['age'], 4)} · glukosa {ui.fmt(bt['avg_glucose_level'], 4)} · "
            f"BMI {ui.fmt(bt['bmi'], 4)}. Semua di atas batas Bonferroni 0,05/3 = 0,0167, sehingga asumsi linearitas untuk "
            "Logistic Regression terpenuhi.</p>", "functions")
    ui.card("Multikolinearitas", "<p>Korelasi Spearman tertinggi antarprediktor: usia–BMI 0,38; usia–hipertensi 0,28; usia–penyakit "
            "jantung 0,27. Cramér's V tertinggi: status menikah–pekerjaan 0,57. Tidak ada pasangan di atas 0,7.</p>", "hub")

st.markdown("## Library")
libs = ["streamlit", "pandas", "numpy", "scikit-learn", "imbalanced-learn", "xgboost", "plotly", "scipy"]
st.markdown(" · ".join(f"`{l} {version(l)}`" for l in libs))
st.caption("Model disimpan dengan scikit-learn 1.6.1 (sama dengan versi di Google Colab saat notebook dijalankan) agar hasilnya identik.")
ui.next_page("model.py", "Perbandingan Model")
ui.footer()

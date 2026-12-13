"""Membandingkan isi app_data/ dengan angka acuan dari notebook (toleransi ±0,001).

    python prep/check.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parent.parent / "app_data"
tm = pd.read_parquet(D / "test_metrics.parquet").set_index("model")
oof = pd.read_parquet(D / "oof.parquet").set_index("model")
tun = pd.read_parquet(D / "tuning.parquet").set_index("model")
ci = pd.read_parquet(D / "bootstrap_ci.parquet")
rep = pd.read_parquet(D / "repeated_cv.parquet")
nem = pd.read_parquet(D / "nemenyi.parquet").set_index("model")
perm = pd.read_parquet(D / "perm_importance.parquet").set_index("variabel")
coef = pd.read_parquet(D / "lr_coef.parquet").set_index("fitur")
f = json.loads((D / "facts.json").read_text())

REF = {
    # data
    ("facts", "n"): (f["n"], 5110), ("facts", "n_stroke"): (f["n_stroke"], 249),
    ("facts", "bmi_missing"): (f["bmi_missing"], 201), ("facts", "bmi_missing_stroke"): (f["bmi_missing_stroke"], 40),
    ("facts", "n_train_stroke"): (f["n_train_stroke"], 199), ("facts", "n_test_stroke"): (f["n_test_stroke"], 50),
    ("facts", "friedman_chi2"): (f["friedman_chi2"], 47.744),
}
test_ref = {  # accuracy, precision, recall, specificity, f2, mcc, pr_auc, roc_auc
    "LR": (.7838, .1538, .76, .7850, .4251, .2746, .2702, .8427), "DT": (.7524, .1463, .84, .7479, .4312, .2822, .1821, .8315),
    "KNN": (.7593, .1288, .68, .7634, .3664, .2185, .1335, .7973), "RF": (.8063, .1726, .78, .8076, .4577, .3054, .2357, .8323),
    "XGB": (.6918, .1159, .80, .6862, .3670, .2218, .2198, .8237)}
cols = ["accuracy", "precision", "recall", "specificity", "f2", "mcc", "pr_auc", "roc_auc"]
for m, vals in test_ref.items():
    for c, v in zip(cols, vals):
        REF[(f"uji {m}", c)] = (tm.loc[m, c], v)
for m, (tp, fn, fp, tn) in {"RF": (39, 11, 187, 785), "LR": (38, 12, 209, 763), "DT": (42, 8, 245, 727),
                            "XGB": (40, 10, 305, 667), "KNN": (34, 16, 230, 742)}.items():
    for c, v in zip(["tp", "fn", "fp", "tn"], (tp, fn, fp, tn)):
        REF[(f"cm {m}", c)] = (tm.loc[m, c], v)
for m, vals in {"LR": (.1782, .8365, .3988, .2500), "DT": (.1789, .8190, .3993, .2524), "KNN": (.1297, .7854, .3570, .2097),
                "RF": (.1663, .8369, .4137, .2648), "XGB": (.1730, .8218, .3902, .2472)}.items():
    for c, v in zip(["pr_auc", "roc_auc", "f2", "mcc"], vals):
        REF[(f"oof {m}", c)] = (oof.loc[m, c], v)
for m, (pr, thr) in {"LR": (.1983, .565), "DT": (.1965, .051), "KNN": (.1406, .525), "RF": (.1871, .525), "XGB": (.2025, .267)}.items():
    REF[(f"tuning {m}", "cv_pr_auc")] = (tun.loc[m, "cv_pr_auc"], pr)
    REF[(f"tuning {m}", "threshold")] = (round(tun.loc[m, "threshold"], 3), thr)
for m, (v, lo, hi) in {"RF": (.458, .369, .543), "LR": (.425, .338, .509), "DT": (.431, .349, .508),
                       "XGB": (.367, .288, .442), "KNN": (.366, .282, .450)}.items():
    r = ci[(ci.model == m) & (ci.metrik == "f2")].iloc[0]
    REF[(f"bootstrap {m}", "f2")] = (round(r.nilai, 3), v)
    REF[(f"bootstrap {m}", "lo")] = (round(r.lo, 3), lo)
    REF[(f"bootstrap {m}", "hi")] = (round(r.hi, 3), hi)
for m, v in {"LR": .1873, "DT": .1646, "KNN": .1328, "RF": .1770, "XGB": .1789}.items():
    REF[("repeated cv", m)] = (rep[rep.model == m].pr_auc.mean(), v)
REF[("nemenyi", "RF-LR")] = (nem.loc["RF", "LR"], .9835)
REF[("nemenyi", "LR-DT")] = (nem.loc["LR", "DT"], .0200)
for k, v in {"age": .1446, "avg_glucose_level": .0517, "heart_disease": .0286, "hypertension": -.0034, "gender": -.0078}.items():
    REF[("perm", k)] = (perm.loc[k, "mean"], v)
for k, v in {"num__age": 7.6471, "bin__hypertension": 1.5522, "num__avg_glucose_level": 1.2509}.items():
    REF[("odds ratio", k)] = (coef.loc[k, "odds_ratio"], v)

bad = []
for (grp, key), (got, ref) in REF.items():
    tol = 0.001 if abs(ref) < 10 else 0.0011
    if abs(float(got) - float(ref)) > tol:
        bad.append((grp, key, got, ref))
print(f"Diperiksa {len(REF)} angka.")
if bad:
    print("BERBEDA dari notebook:")
    print(pd.DataFrame(bad, columns=["kelompok", "angka", "hasil", "notebook"]).to_string(index=False))
    sys.exit(1)
print("Semua angka sama dengan notebook (toleransi ±0,001).")

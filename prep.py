"""Membuat ulang semua isi app_data/ dari CSV.

Langkahnya mengikuti notebook FP_DMV_Stroke_026_033_070.ipynb sel demi sel
(random_state=42 di semua tempat). Jalankan dari folder proyek:

    python prep/prep.py

Butuh waktu sekitar 10-20 menit karena ada tuning, repeated CV, bootstrap,
dan permutation importance.
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.metrics import specificity_score
from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy import stats
from scipy.stats import bootstrap
from scipy.stats.contingency import association
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, fbeta_score, make_scorer,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     TunedThresholdClassifierCV, cross_val_predict, cross_val_score, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "app_data"
OUT.mkdir(exist_ok=True)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)


def save(df, name):
    df.to_parquet(OUT / f"{name}.parquet", index=False)


# ------------------------------------------------------------------ data & EDA
df = pd.read_csv(BASE / "prep" / "data" / "healthcare-dataset-stroke-data.csv")
kolom_num = ["age", "avg_glucose_level", "bmi"]
kolom_kat = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
kolom_bin = ["hypertension", "heart_disease"]
batas_usia = [0, 2, 5, 12, 18, 30, 45, 60, float("inf")]
label_usia = ["0 - <2", "2 - <5", "5 - <12", "12 - <18", "18 - <30", "30 - <45", "45 - <60", "60+"]

raw = df.drop(columns=["id"]).copy()
raw["age_group"] = pd.cut(raw["age"], bins=batas_usia, labels=label_usia, right=False, include_lowest=True).astype(str)
raw["bmi_missing"] = raw["bmi"].isna()
save(raw, "raw")

rows = []
for v in kolom_kat + kolom_bin:
    g = df.groupby(v)["stroke"].agg(["size", "sum", "mean"]).reset_index()
    g[v] = g[v].astype(str)
    for _, r in g.iterrows():
        rows.append({"variabel": v, "kategori": str(r[v]), "n": int(r["size"]), "n_stroke": int(r["sum"]),
                     "pct_stroke": float(r["mean"] * 100)})
save(pd.DataFrame(rows), "cat_rate")

rows = []
for v in kolom_num:
    for k in (0, 1):
        s = df.loc[df.stroke == k, v].dropna()
        rows.append({"variabel": v, "kelas": k, "q1": s.quantile(.25), "median": s.median(), "q3": s.quantile(.75),
                     "mean": s.mean(), "min": s.min(), "max": s.max()})
num_summary = pd.DataFrame(rows)
save(num_summary, "num_summary")

sp_cols = kolom_num + kolom_bin + ["stroke"]
spear = df[sp_cols].corr(method="spearman")
save(spear.reset_index().rename(columns={"index": "var"}), "spearman")
kp = kolom_kat + kolom_bin
cram = pd.DataFrame(index=kp, columns=kp, dtype=float)
for a in kp:
    for b in kp:
        cram.loc[a, b] = association(pd.crosstab(df[a], df[b]), method="cramer")
save(cram.reset_index().rename(columns={"index": "var"}), "cramer")
log("EDA selesai")

# ------------------------------------------------------------------ split & imputasi
X = df.drop(columns=["id", "stroke"])
y = df["stroke"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
bmi_before = X_train["bmi"].describe()
for d in (X_train, X_test):
    d["kelompok_usia"] = pd.cut(d["age"], bins=batas_usia, labels=label_usia, right=False, include_lowest=True)
median_bmi = X_train.groupby(["gender", "kelompok_usia"], observed=True)["bmi"].median()
for d in (X_train, X_test):
    pas = list(zip(d["gender"], d["kelompok_usia"]))
    d["bmi"] = d["bmi"].fillna(pd.Series(pas, index=d.index).map(median_bmi))
X_train.drop(columns=["kelompok_usia"], inplace=True)
X_test.drop(columns=["kelompok_usia"], inplace=True)
bmi_after = X_train["bmi"].describe()
save(median_bmi.reset_index().rename(columns={"kelompok_usia": "age_group", "bmi": "median_bmi"})
     .assign(age_group=lambda d: d.age_group.astype(str)), "bmi_median")

# Box-Tidwell
import statsmodels.formula.api as smf  # noqa: E402

data_bt = pd.concat([X_train, y_train], axis=1).dropna()
bt = smf.logit("stroke ~ age + avg_glucose_level + bmi + hypertension + heart_disease"
               " + age:np.log(age) + avg_glucose_level:np.log(avg_glucose_level) + bmi:np.log(bmi)",
               data=data_bt).fit(disp=0).pvalues.filter(like="np.log")

# ------------------------------------------------------------------ pipeline
pre_scaled = ColumnTransformer([
    ("num", Pipeline(steps=[("scale", StandardScaler())]), kolom_num),
    ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), kolom_kat),
    ("bin", "passthrough", kolom_bin)])
pre_unscaled = ColumnTransformer([
    ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), kolom_kat),
    ("bin", "passthrough", kolom_bin),
    ("num", "passthrough", kolom_num)], verbose_feature_names_out=False)
spw = (y_train == 0).sum() / (y_train == 1).sum()
models = {
    "LR": LogisticRegression(solver="liblinear", max_iter=3000, random_state=42),
    "DT": DecisionTreeClassifier(max_depth=5, random_state=42),
    "RF": RandomForestClassifier(n_estimators=200, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=15),
    "XGB": XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=4, eval_metric="logloss", random_state=42)}
models_cw = {
    "LR": LogisticRegression(solver="liblinear", max_iter=3000, class_weight="balanced", random_state=42),
    "DT": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
    "RF": RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", random_state=42),
    "XGB": XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=4, scale_pos_weight=spw,
                         eval_metric="logloss", random_state=42)}
samplers = {"Baseline": "passthrough", "ClassWeight": "passthrough",
            "RandomOS": RandomOverSampler(random_state=42), "SMOTE": SMOTE(random_state=42),
            "Borderline-SMOTE": BorderlineSMOTE(random_state=42), "ADASYN": ADASYN(random_state=42)}

# jumlah data latih setelah balancing
Xp = pre_scaled.fit(X_train).transform(X_train)
bal = [{"metode": "Original", "non_stroke": int((y_train == 0).sum()), "stroke": int((y_train == 1).sum())}]
for n in ["RandomOS", "SMOTE", "Borderline-SMOTE", "ADASYN"]:
    _, yr = samplers[n].fit_resample(Xp, y_train)
    bal.append({"metode": n, "non_stroke": int((yr == 0).sum()), "stroke": int((yr == 1).sum())})
save(pd.DataFrame(bal), "balance_counts")

# ilustrasi resampling 2D (usia vs glukosa)
rng = np.random.default_rng(42)
Z = X_train[["age", "avg_glucose_level"]].to_numpy()
demo = []
for n in ["RandomOS", "SMOTE", "Borderline-SMOTE", "ADASYN"]:
    smp = {"RandomOS": RandomOverSampler(random_state=42), "SMOTE": SMOTE(random_state=42),
           "Borderline-SMOTE": BorderlineSMOTE(random_state=42), "ADASYN": ADASYN(random_state=42)}[n]
    Zr, yr = smp.fit_resample(Z, y_train.to_numpy())
    new = Zr[len(Z):]
    new_y = yr[len(Z):]
    new = new[new_y == 1]
    take = rng.choice(len(new), size=min(500, len(new)), replace=False)
    demo.append(pd.DataFrame({"metode": n, "age": new[take, 0], "glucose": new[take, 1], "jenis": "tiruan"}))
non = X_train[y_train == 0].sample(900, random_state=42)
demo.append(pd.DataFrame({"metode": "semua", "age": non.age, "glucose": non.avg_glucose_level, "jenis": "tidak stroke"}))
st_ = X_train[y_train == 1]
demo.append(pd.DataFrame({"metode": "semua", "age": st_.age, "glucose": st_.avg_glucose_level, "jenis": "stroke asli"}))
save(pd.concat(demo, ignore_index=True), "resample_demo")
log("balancing selesai")

# ------------------------------------------------------------------ 29 kombinasi
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {"pr_auc": "average_precision", "roc_auc": "roc_auc", "accuracy": "accuracy", "recall": "recall",
           "precision": "precision", "specificity": make_scorer(specificity_score), "f1": "f1",
           "f2": make_scorer(fbeta_score, beta=2), "mcc": make_scorer(matthews_corrcoef)}
pipelines, combo = {}, []
for nama in models:
    for rs in samplers:
        if rs == "ClassWeight":
            if nama not in models_cw:
                continue
            model = models_cw[nama]
        else:
            model = models[nama]
        prep = pre_scaled if nama in ["LR", "KNN"] else pre_unscaled
        pipe = ImbPipeline([("prep", prep), ("sampler", samplers[rs]), ("clf", model)])
        pipelines[(nama, rs)] = pipe
        sk = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        row = {"model": nama, "resampling": rs}
        row.update({m: sk["test_" + m].mean() for m in scoring})
        combo.append(row)
combo = pd.DataFrame(combo)
save(combo, "combo_cv")
best_rs = combo.loc[combo.groupby("model")["pr_auc"].idxmax()].set_index("model")["resampling"].to_dict()
log(f"29 kombinasi selesai: {best_rs}")

# ------------------------------------------------------------------ tuning
param_grid = {
    "LR": {"clf__C": [0.01, 0.1, 1, 10, 100], "clf__penalty": ["l1", "l2"]},
    "DT": {"clf__max_depth": [3, 4, 5, 6, 8, 10], "clf__min_samples_leaf": [1, 5, 10, 20, 40]},
    "KNN": {"clf__n_neighbors": [5, 9, 15, 25, 41, 61], "clf__weights": ["uniform", "distance"]}}
param_random = {
    "RF": {"clf__n_estimators": [200, 300, 500], "clf__max_depth": [None, 4, 6, 8, 12],
           "clf__min_samples_leaf": [1, 3, 5, 10, 20], "clf__max_features": ["sqrt", "log2", 0.5]},
    "XGB": {"clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2], "clf__max_depth": [2, 3, 4, 5, 6],
            "clf__n_estimators": [100, 200, 300, 500], "clf__subsample": [0.6, 0.8, 1.0],
            "clf__colsample_bytree": [0.6, 0.8, 1.0], "clf__min_child_weight": [1, 3, 5]}}
tuned = {}
for nama in ["LR", "DT", "KNN"]:
    s = GridSearchCV(pipelines[(nama, best_rs[nama])], param_grid[nama], scoring="average_precision", cv=cv, n_jobs=-1)
    tuned[nama] = s.fit(X_train, y_train)
    log(f"tuning {nama}: {s.best_score_:.4f} {s.best_params_}")
for nama in ["RF", "XGB"]:
    s = RandomizedSearchCV(pipelines[(nama, best_rs[nama])], param_random[nama], n_iter=25,
                           scoring="average_precision", cv=cv, n_jobs=-1, random_state=42)
    tuned[nama] = s.fit(X_train, y_train)
    log(f"tuning {nama}: {s.best_score_:.4f} {s.best_params_}")

# Hasil RandomizedSearch RF di notebook (Colab) adalah max_features="sqrt". Pada versi scikit-learn lain,
# urutan/skor kandidat bisa sedikit bergeser sehingga terpilih kandidat lain. Supaya dashboard sama persis
# dengan notebook, parameter RF dikunci ke hasil notebook.
NB_RF = {"clf__n_estimators": 300, "clf__min_samples_leaf": 20, "clf__max_features": "sqrt", "clf__max_depth": 8}
if tuned["RF"].best_params_ != NB_RF:
    log(f"RF: hasil tuning di versi ini {tuned['RF'].best_params_} -> dikunci ke hasil notebook {NB_RF}")
    s = GridSearchCV(pipelines[("RF", best_rs["RF"])], {k: [v] for k, v in NB_RF.items()},
                     scoring="average_precision", cv=cv, n_jobs=-1)
    tuned["RF"] = s.fit(X_train, y_train)
    log(f"tuning RF (dikunci): {s.best_score_:.4f}")

f2s = make_scorer(fbeta_score, beta=2)
model_thr, tun_rows, thr_curve = {}, [], []
for nama in tuned:
    thr = TunedThresholdClassifierCV(tuned[nama].best_estimator_, scoring=f2s, cv=cv, store_cv_results=True, n_jobs=-1)
    thr.fit(X_train, y_train)
    model_thr[nama] = thr
    bp = {k.replace("clf__", ""): v for k, v in tuned[nama].best_params_.items()}
    tun_rows.append({"model": nama, "resampling": best_rs[nama], "best_params": json.dumps(bp, default=str),
                     "cv_pr_auc": tuned[nama].best_score_, "threshold": thr.best_threshold_, "cv_f2": thr.best_score_})
    thr_curve.append(pd.DataFrame({"model": nama, "threshold": thr.cv_results_["thresholds"],
                                   "f2": thr.cv_results_["scores"]}))
save(pd.DataFrame(tun_rows), "tuning")
save(pd.concat(thr_curve, ignore_index=True), "thr_curve")
log("threshold selesai")

# ------------------------------------------------------------------ out-of-fold
oof = []
for nama in tuned:
    p = cross_val_predict(tuned[nama].best_estimator_, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    pr = p >= model_thr[nama].best_threshold_
    oof.append({"model": nama, "pr_auc": average_precision_score(y_train, p), "roc_auc": roc_auc_score(y_train, p),
                "f2": fbeta_score(y_train, pr, beta=2), "mcc": matthews_corrcoef(y_train, pr)})
save(pd.DataFrame(oof), "oof")
log("OOF selesai")

# ------------------------------------------------------------------ data uji
proba_test, test_rows = {}, []
for nama in model_thr:
    p = model_thr[nama].predict_proba(X_test)[:, 1]
    pr = model_thr[nama].predict(X_test)
    proba_test[nama] = p
    test_rows.append({"model": nama, "resampling": best_rs[nama], "threshold": model_thr[nama].best_threshold_,
                      "accuracy": accuracy_score(y_test, pr), "precision": precision_score(y_test, pr),
                      "recall": recall_score(y_test, pr), "specificity": specificity_score(y_test, pr),
                      "f1": f1_score(y_test, pr), "f2": fbeta_score(y_test, pr, beta=2),
                      "mcc": matthews_corrcoef(y_test, pr), "pr_auc": average_precision_score(y_test, p),
                      "roc_auc": roc_auc_score(y_test, p),
                      "tp": int(((pr == 1) & (y_test == 1)).sum()), "fn": int(((pr == 0) & (y_test == 1)).sum()),
                      "fp": int(((pr == 1) & (y_test == 0)).sum()), "tn": int(((pr == 0) & (y_test == 0)).sum())})
save(pd.DataFrame(test_rows), "test_metrics")
tp = pd.DataFrame({"idx": X_test.index, "y_true": y_test.to_numpy()})
for n, p in proba_test.items():
    tp[f"p_{n}"] = p
save(tp, "test_proba")
log("evaluasi data uji selesai")

# ------------------------------------------------------------------ bootstrap
ci_rows = []
for nama in proba_test:
    thr = model_thr[nama].best_threshold_
    fns = {"pr_auc": lambda yy, pp: average_precision_score(yy, pp),
           "recall": lambda yy, pp, t=thr: recall_score(yy, pp >= t),
           "f2": lambda yy, pp, t=thr: fbeta_score(yy, pp >= t, beta=2),
           "mcc": lambda yy, pp, t=thr: matthews_corrcoef(yy, pp >= t)}
    for m, fn in fns.items():
        ci = bootstrap((y_test.values, proba_test[nama]), fn, paired=True, vectorized=False, n_resamples=2000,
                       random_state=42, method="percentile").confidence_interval
        ci_rows.append({"model": nama, "metrik": m, "nilai": fn(y_test.values, proba_test[nama]),
                        "lo": ci.low, "hi": ci.high})
save(pd.DataFrame(ci_rows), "bootstrap_ci")
log("bootstrap selesai")

# ------------------------------------------------------------------ repeated CV + Friedman-Nemenyi
import scikit_posthocs as sp  # noqa: E402

rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
skor = pd.DataFrame({n: cross_val_score(tuned[n].best_estimator_, X_train, y_train, cv=rcv,
                                        scoring="average_precision", n_jobs=-1) for n in tuned})
rep = skor.reset_index().melt(id_vars="index", var_name="model", value_name="pr_auc").rename(columns={"index": "fold"})
save(rep, "repeated_cv")
chi, pval = stats.friedmanchisquare(*[skor[c] for c in skor.columns])
nem = sp.posthoc_nemenyi_friedman(skor)
save(nem.reset_index().rename(columns={"index": "model"}), "nemenyi")
log("repeated CV selesai")

# ------------------------------------------------------------------ interpretasi
perm = permutation_importance(tuned["RF"].best_estimator_, X_test, y_test, scoring="average_precision",
                              n_repeats=30, random_state=42, n_jobs=-1)
save(pd.DataFrame({"variabel": X_test.columns, "mean": perm.importances_mean, "std": perm.importances_std})
     .sort_values("mean", ascending=False), "perm_importance")
est_lr = tuned["LR"].best_estimator_
coef = est_lr.named_steps["clf"].coef_[0]
save(pd.DataFrame({"fitur": est_lr.named_steps["prep"].get_feature_names_out(), "koefisien": coef,
                   "odds_ratio": np.exp(coef)}), "lr_coef")
log("interpretasi selesai")

# ------------------------------------------------------------------ model untuk Cek Risiko
joblib.dump(model_thr["RF"], OUT / "rf_final.joblib", compress=3)
joblib.dump(est_lr, OUT / "lr_final.joblib", compress=3)
Xt_lr = est_lr.named_steps["prep"].transform(X_train)
np.save(OUT / "lr_train_mean.npy", Xt_lr.mean(axis=0))

# ------------------------------------------------------------------ facts
s0 = num_summary.set_index(["variabel", "kelas"])
facts = {
    "n": int(len(df)), "n_stroke": int(df.stroke.sum()), "pct_stroke": float(df.stroke.mean() * 100),
    "bmi_missing": int(df.bmi.isna().sum()), "bmi_missing_stroke": int(df.loc[df.bmi.isna(), "stroke"].sum()),
    "pct_stroke_bmi_missing": float(df.loc[df.bmi.isna(), "stroke"].mean() * 100),
    "pct_stroke_bmi_ok": float(df.loc[df.bmi.notna(), "stroke"].mean() * 100),
    "dup": int(df.duplicated().sum()), "under2": int((df.age < 2).sum()),
    "smoke_unknown": int((df.smoking_status == "Unknown").sum()), "gender_other": int((df.gender == "Other").sum()),
    "age_min": float(df.age.min()), "age_max": float(df.age.max()), "age_mean": float(df.age.mean()),
    "glu_mean": float(df.avg_glucose_level.mean()), "glu_median": float(df.avg_glucose_level.median()),
    "glu_max": float(df.avg_glucose_level.max()), "bmi_mean": float(df.bmi.mean()), "bmi_max": float(df.bmi.max()),
    "n_train": int(len(y_train)), "n_train_stroke": int(y_train.sum()), "n_test": int(len(y_test)),
    "n_test_stroke": int(y_test.sum()), "baseline_acc": float(1 - y_test.mean()),
    "bmi_before_mean": float(bmi_before["mean"]), "bmi_after_mean": float(bmi_after["mean"]),
    "bmi_before_median": float(bmi_before["50%"]), "bmi_after_median": float(bmi_after["50%"]),
    "spw": float(spw), "box_tidwell": {k.split(":")[0]: float(v) for k, v in bt.items()},
    "age_q": {k: [float(s0.loc[("age", k), c]) for c in ("q1", "median", "q3")] for k in (0, 1)},
    "glu_q3": {k: float(s0.loc[("avg_glucose_level", k), "q3"]) for k in (0, 1)},
    "friedman_chi2": float(chi), "friedman_p": float(pval), "best_resampling": best_rs,
    "age_sd_train": float(X_train.age.std(ddof=0)), "glu_sd_train": float(X_train.avg_glucose_level.std(ddof=0)),
}
(OUT / "facts.json").write_text(json.dumps(facts, indent=2, default=float))
log("SELESAI")

"""Memuat model final dan menghitung prediksi + penjelasan untuk halaman Cek Risiko."""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import ui

COLS = ["gender", "age", "hypertension", "heart_disease", "ever_married", "work_type", "Residence_type",
        "avg_glucose_level", "bmi", "smoking_status"]
ORIG = {"num__age": "age", "num__avg_glucose_level": "avg_glucose_level", "num__bmi": "bmi",
        "bin__hypertension": "hypertension", "bin__heart_disease": "heart_disease"}


@st.cache_resource
def models():
    rf = joblib.load(ui.DATA / "rf_final.joblib")
    lr = joblib.load(ui.DATA / "lr_final.joblib")
    mean = np.load(ui.DATA / "lr_train_mean.npy")
    return rf, lr, mean


def age_group(age):
    edges = [0, 2, 5, 12, 18, 30, 45, 60]
    labels = ["0 - <2", "2 - <5", "5 - <12", "12 - <18", "18 - <30", "30 - <45", "45 - <60", "60+"]
    i = max(j for j, e in enumerate(edges) if age >= e)
    return labels[i]


def bmi_fill(gender, age):
    m = ui.pq("bmi_median")
    g = age_group(age)
    hit = m[(m.gender == gender) & (m.age_group == g)]
    if hit.empty:
        hit = m[m.age_group == g]
    return float(hit.median_bmi.median())


def predict(row: dict):
    rf, lr, mean = models()
    X = pd.DataFrame([row])[COLS]
    p = float(rf.predict_proba(X)[0, 1])
    thr = float(rf.best_threshold_)
    prep = lr.named_steps["prep"]
    coef = lr.named_steps["clf"].coef_[0]
    x = prep.transform(X)[0]
    contrib = coef * (x - mean)
    names = prep.get_feature_names_out()
    df = pd.DataFrame({"fitur": names, "kontribusi": contrib})
    df["var"] = [ORIG.get(n, n.split("__")[1].split("_")[0] if n.startswith("cat__") else n) for n in names]
    # nama kategori one-hot: gabungkan ke variabel aslinya
    for v in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]:
        df.loc[df.fitur.str.startswith(f"cat__{v}_"), "var"] = v
    agg = df.groupby("var")["kontribusi"].sum().sort_values(key=np.abs, ascending=False)
    return p, thr, agg

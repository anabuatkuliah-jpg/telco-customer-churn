"""Fungsi inti (tanpa Streamlit): data, pipeline, metrik, threshold, penjelasan."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score,
                             accuracy_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "telco.csv"
ART = ROOT / "artifacts"
SEED = 42

BIRU, BIRU_MUDA, KORAL, HIJAU, ORANYE, ABU = (
    "#3B6FD4", "#9DB8EA", "#E07B80", "#4FAE7B", "#F0A04B", "#8A94A8")

NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
       "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
       "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
       "Contract", "PaperlessBilling", "PaymentMethod"]
FEATURES = NUM + CAT
MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest",
               "KNN", "Gradient Boosting"]

KAMUS = {
    "customerID": ("ID", "ID unik pelanggan (dibuang dari model)"),
    "gender": ("Kategorikal", "Jenis kelamin pelanggan"),
    "SeniorCitizen": ("Biner", "1 = lansia, 0 = bukan"),
    "Partner": ("Kategorikal", "Punya pasangan"),
    "Dependents": ("Kategorikal", "Punya tanggungan"),
    "tenure": ("Numerik", "Lama berlangganan (bulan)"),
    "PhoneService": ("Kategorikal", "Layanan telepon"),
    "MultipleLines": ("Kategorikal", "Beberapa saluran telepon"),
    "InternetService": ("Kategorikal", "Jenis internet: DSL / Fiber optic / No"),
    "OnlineSecurity": ("Kategorikal", "Layanan keamanan online"),
    "OnlineBackup": ("Kategorikal", "Layanan cadangan online"),
    "DeviceProtection": ("Kategorikal", "Perlindungan perangkat"),
    "TechSupport": ("Kategorikal", "Dukungan teknis"),
    "StreamingTV": ("Kategorikal", "Layanan TV streaming"),
    "StreamingMovies": ("Kategorikal", "Layanan film streaming"),
    "Contract": ("Ordinal", "Jenis kontrak: bulanan / 1 tahun / 2 tahun"),
    "PaperlessBilling": ("Kategorikal", "Tagihan tanpa kertas"),
    "PaymentMethod": ("Kategorikal", "Metode pembayaran"),
    "MonthlyCharges": ("Numerik", "Tagihan per bulan (USD)"),
    "TotalCharges": ("Numerik", "Total tagihan sejak berlangganan (USD)"),
    "Churn": ("Target", "Yes = berhenti berlangganan"),
}


# ----------------------------------------------------------------- data
def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def to_numeric_tc(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.strip().replace("", np.nan), errors="coerce")


def load_clean_view() -> pd.DataFrame:
    """Untuk EDA: TotalCharges numerik (NaN dipertahankan), target biner."""
    df = load_raw()
    df["TotalCharges"] = to_numeric_tc(df["TotalCharges"])
    df["y"] = (df["Churn"] == "Yes").astype(int)
    return df


def clean_rows(D: pd.DataFrame) -> pd.DataFrame:
    """Aturan domain tanpa statistik yang dipelajari -> aman dari leakage."""
    D = D.copy()
    D["TotalCharges"] = to_numeric_tc(D["TotalCharges"])
    D["TC_is_missing"] = D["TotalCharges"].isna().astype(int)
    D.loc[D["tenure"] == 0, "TotalCharges"] = 0.0
    return D.drop(columns=["customerID", "Churn", "y"], errors="ignore")


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore",
                                                sparse_output=False))]),
         CAT + ["TC_is_missing"]),
    ])


def make_estimator(name: str):
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=1.0),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=50,
                                                random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=10,
                                                max_features="sqrt", n_jobs=-1,
                                                random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=51),
        "Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.06, max_depth=2, max_iter=200, random_state=SEED),
    }[name]


def make_pipeline(name: str) -> Pipeline:
    return Pipeline([("clean", FunctionTransformer(clean_rows)),
                     ("prep", make_preprocessor()),
                     ("m", make_estimator(name))])


# --------------------------------------------------------------- metrik
def eval_at(y, p, t=0.5) -> dict:
    yp = (p >= t).astype(int)
    return {
        "Accuracy": accuracy_score(y, yp),
        "Balanced Acc": balanced_accuracy_score(y, yp),
        "Precision": precision_score(y, yp, zero_division=0),
        "Recall": recall_score(y, yp),
        "F1": f1_score(y, yp),
        "MCC": matthews_corrcoef(y, yp),
        "ROC-AUC": roc_auc_score(y, p),
        "PR-AUC": average_precision_score(y, p),
        "Brier": brier_score_loss(y, p),
    }


def confusion(y, p, t):
    yp = (np.asarray(p) >= t).astype(int)
    y = np.asarray(y)
    tn = int(((y == 0) & (yp == 0)).sum()); fp = int(((y == 0) & (yp == 1)).sum())
    fn = int(((y == 1) & (yp == 0)).sum()); tp = int(((y == 1) & (yp == 1)).sum())
    return tn, fp, fn, tp


GRID = np.round(np.arange(0.02, 0.98, 0.01), 2)


def cost_curve(y, p, c_fn, c_fp, grid=GRID):
    out = []
    for t in grid:
        tn, fp, fn, tp = confusion(y, p, t)
        out.append(c_fn * fn + c_fp * fp)
    return np.array(out)


def best_cost_threshold(y, p, c_fn, c_fp) -> float:
    return float(GRID[int(np.argmin(cost_curve(y, p, c_fn, c_fp)))])


def best_f1_threshold(y, p) -> float:
    f = [f1_score(y, (p >= t).astype(int)) for t in GRID]
    return float(GRID[int(np.argmax(f))])


def vif_table(df: pd.DataFrame) -> pd.Series:
    """VIF_j = elemen diagonal invers matriks korelasi."""
    c = np.corrcoef(df.values, rowvar=False)
    return pd.Series(np.diag(np.linalg.inv(c)), index=df.columns)


# ------------------------------------------------------- artefak & model
def load_metrics() -> dict:
    return json.loads((ART / "metrics.json").read_text())


def load_model(name: str):
    return joblib.load(ART / "models" / (name.replace(" ", "_") + ".joblib"))


# ----------------------------------------------------- bantuan prediksi
def profile_to_frame(profile: dict) -> pd.DataFrame:
    p = dict(profile)
    if p.get("TotalCharges") in (None, ""):
        p["TotalCharges"] = p["tenure"] * p["MonthlyCharges"]
    return pd.DataFrame([p])[FEATURES]


def baseline_profile(df: pd.DataFrame) -> dict:
    """Profil pembanding: modus kategori, median numerik (dari data)."""
    b = {c: df[c].mode()[0] for c in CAT}
    b.update({"tenure": float(df["tenure"].median()),
              "MonthlyCharges": float(df["MonthlyCharges"].median())})
    return b


def explain_local(model, profile: dict, base: dict) -> pd.DataFrame:
    """Kontribusi per fitur = p(profil) - p(profil dengan fitur diganti nilai baseline).
    TotalCharges dianggap turunan (tenure x MonthlyCharges)."""
    p0 = float(model.predict_proba(profile_to_frame(profile))[0, 1])
    rows = []
    for f in [c for c in FEATURES if c != "TotalCharges"]:
        alt = dict(profile); alt[f] = base[f]; alt["TotalCharges"] = None
        if f not in ("tenure", "MonthlyCharges"):
            alt["TotalCharges"] = profile["tenure"] * profile["MonthlyCharges"]
        p1 = float(model.predict_proba(profile_to_frame(alt))[0, 1])
        rows.append((f, profile[f], base[f], p0 - p1))
    out = pd.DataFrame(rows, columns=["Fitur", "Nilai pelanggan", "Pembanding", "Pengaruh"])
    return out.reindex(out["Pengaruh"].abs().sort_values(ascending=False).index)


def rekomendasi(p: dict, proba: float, thr: float) -> list:
    s = []
    if proba >= max(thr, 0.7):
        s.append("PRIORITAS TINGGI: hubungi pelanggan secara proaktif (telepon/CS) minggu ini.")
    elif proba >= thr:
        s.append("Masukkan ke daftar kampanye retensi bulan ini.")
    else:
        s.append("Risiko rendah: cukup pertahankan layanan dan pantau berkala.")
    if p["Contract"] == "Month-to-month":
        s.append("Tawarkan insentif upgrade ke kontrak 1 atau 2 tahun (kontrak bulanan = churn 42,7%).")
    if p["InternetService"] == "Fiber optic" and p["TechSupport"] == "No":
        s.append("Pengguna Fiber optic tanpa Tech Support: beri paket dukungan teknis gratis/diskon.")
    if p["InternetService"] != "No" and p["OnlineSecurity"] == "No":
        s.append("Tawarkan Online Security sebagai bundling.")
    if p["PaymentMethod"] == "Electronic check":
        s.append("Dorong pindah ke pembayaran otomatis (kartu/transfer) dengan insentif kecil.")
    if p["tenure"] < 12:
        s.append("Masukkan ke program onboarding 12 bulan pertama (periode paling rentan).")
    return s

import io

import pandas as pd
import plotly.express as px
import streamlit as st

import ui
import utils as U

ui.judul("Prediksi Massal (CSV)", "Unggah banyak pelanggan sekaligus, dapatkan skor risiko dan daftar prioritas retensi")
M = ui.metrik(); d = ui.data_raw()

c = st.columns([2, 2, 2])
nama = c[0].selectbox("Model", U.MODEL_NAMES, index=U.MODEL_NAMES.index(M["best_model"]))
mm = M["models"][nama]
mode = c[1].selectbox("Threshold", ["Biaya-minimum", "F1-optimal", "Default 0,50"])
thr = {"Biaya-minimum": mm["thr_cost"], "F1-optimal": mm["thr_f1"], "Default 0,50": .5}[mode]
c[2].metric("Threshold dipakai", f"{thr:.2f}")

with st.expander("Kolom yang dibutuhkan"):
    st.write(", ".join(U.FEATURES) + ". Kolom `customerID` dan `Churn` bersifat opsional.")
    st.download_button("Unduh template CSV (5 baris)", d.drop(columns="Churn").head(5).to_csv(index=False),
                       "template_pelanggan.csv", "text/csv")

up = st.file_uploader("Unggah file CSV", type="csv")
pakai = st.checkbox("Tidak punya file? Pakai 300 baris contoh dari dataset")
df = None
if up is not None:
    df = pd.read_csv(up)
elif pakai:
    df = d.sample(300, random_state=1).reset_index(drop=True)

if df is None:
    st.info("Unggah file CSV atau centang contoh data untuk memulai.")
    st.stop()

miss = [f for f in U.FEATURES if f not in df.columns]
if miss:
    st.error(f"Kolom berikut tidak ditemukan: {', '.join(miss)}")
    st.stop()

mdl = ui.model(nama)
proba = mdl.predict_proba(df)[:, 1]
out = df.copy()
out["Prob_Churn"] = proba.round(4)
out["Keputusan"] = ["Tawarkan retensi" if p >= thr else "Tidak perlu" for p in proba]
out["Risiko"] = pd.cut(proba, [-1, thr, max(thr, .7), 2], labels=["Rendah", "Sedang", "Tinggi"])
if thr >= .7:
    out["Risiko"] = pd.cut(proba, [-1, thr, 2], labels=["Rendah", "Tinggi"])

k = st.columns(4)
k[0].metric("Jumlah pelanggan", f"{len(out):,}")
k[1].metric("Ditawari retensi", f"{(proba >= thr).sum():,}", f"{(proba >= thr).mean():.1%}")
k[2].metric("Rata-rata probabilitas", f"{proba.mean():.1%}")
k[3].metric("Risiko tinggi", f"{(out['Risiko'] == 'Tinggi').sum():,}")

a, b = st.columns(2)
fig = px.histogram(out, x="Prob_Churn", nbins=30, color_discrete_sequence=[U.BIRU], title="Distribusi probabilitas churn")
fig.add_vline(x=thr, line_dash="dash", line_color=U.KORAL, annotation_text="threshold")
a.plotly_chart(ui.layout(fig, 330), width="stretch")
g = out.groupby("Contract")["Prob_Churn"].mean().reset_index()
fig = px.bar(g, x="Contract", y="Prob_Churn", color_discrete_sequence=[U.KORAL], title="Rata-rata risiko per kontrak")
b.plotly_chart(ui.layout(fig, 330), width="stretch")

if "Churn" in df.columns:
    from sklearn.metrics import recall_score, roc_auc_score
    yt = (df["Churn"] == "Yes").astype(int)
    st.success(f"CSV memuat label Churn: ROC-AUC = {roc_auc_score(yt, proba):.3f}, "
               f"Recall pada threshold = {recall_score(yt, (proba >= thr).astype(int)):.3f}. "
               "(Jika baris ini ikut dipakai melatih model, angka akan terlalu optimis.)")

st.subheader("Daftar prioritas (probabilitas tertinggi)")
cols = [c for c in ["customerID", "Contract", "InternetService", "tenure", "MonthlyCharges", "Prob_Churn", "Keputusan", "Risiko"] if c in out.columns]
st.dataframe(out.sort_values("Prob_Churn", ascending=False)[cols].head(50), hide_index=True, width="stretch")
buf = io.StringIO(); out.sort_values("Prob_Churn", ascending=False).to_csv(buf, index=False)
st.download_button("Unduh hasil lengkap (CSV)", buf.getvalue(), "hasil_prediksi_churn.csv", "text/csv", type="primary")

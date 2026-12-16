import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
import utils as U

ui.judul("Prediksi Satu Pelanggan", "Isi profil pelanggan, lalu lihat risiko churn, faktor penyebab, dan saran tindakan")
M = ui.metrik(); d = ui.data_eda(); base = U.baseline_profile(d)
opt = {c: sorted(d[c].unique().tolist()) for c in U.CAT}

top = st.columns([2, 2, 3])
nama = top[0].selectbox("Model", U.MODEL_NAMES, index=U.MODEL_NAMES.index(M["best_model"]))
mode = top[1].radio("Mode threshold", ["Biaya-minimum", "F1-optimal", "Default 0,50", "Manual"], horizontal=False)
mm = M["models"][nama]
thr = {"Biaya-minimum": mm["thr_cost"], "F1-optimal": mm["thr_f1"], "Default 0,50": .5}.get(mode)
if thr is None:
    thr = top[2].slider("Threshold manual", .05, .95, .35, .01)
else:
    top[2].metric("Threshold dipakai", f"{thr:.2f}")

CONTOH = {
    "Pilih contoh...": None,
    "Pelanggan berisiko tinggi (bulanan, fiber, baru)": dict(Contract="Month-to-month", InternetService="Fiber optic", tenure=2,
        MonthlyCharges=85.0, OnlineSecurity="No", TechSupport="No", PaymentMethod="Electronic check", PaperlessBilling="Yes"),
    "Pelanggan loyal (2 tahun, DSL, lama)": dict(Contract="Two year", InternetService="DSL", tenure=60, MonthlyCharges=60.0,
        OnlineSecurity="Yes", TechSupport="Yes", PaymentMethod="Bank transfer (automatic)", PaperlessBilling="No"),
}
ex = st.selectbox("Isi cepat dengan contoh", list(CONTOH))
pre = CONTOH[ex] or {}
def dv(f, default):
    return pre.get(f, default)
def sel(label, f, col):
    v = dv(f, base[f]); i = opt[f].index(v) if v in opt[f] else 0
    return col.selectbox(label, opt[f], index=i, key=f"{f}_{ex}")

st.subheader("Profil pelanggan")
c = st.columns(3); prof = {}
prof["gender"] = sel("Gender", "gender", c[0]); prof["Partner"] = sel("Partner", "Partner", c[1]); prof["Dependents"] = sel("Dependents", "Dependents", c[2])
sc = c[0].selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Ya" if x else "Tidak", key=f"sc_{ex}"); prof["SeniorCitizen"] = sc
prof["tenure"] = c[1].slider("Tenure (bulan)", 0, 72, int(dv("tenure", 12)), key=f"t_{ex}")
prof["MonthlyCharges"] = c[2].number_input("Monthly Charges ($)", 18.0, 120.0, float(dv("MonthlyCharges", 70.0)), 0.5, key=f"m_{ex}")
c = st.columns(3)
for col, f in zip(c * 3, ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                          "TechSupport", "StreamingTV", "StreamingMovies"]):
    prof[f] = sel(f, f, col)
c = st.columns(3)
prof["Contract"] = sel("Contract", "Contract", c[0]); prof["PaperlessBilling"] = sel("Paperless Billing", "PaperlessBilling", c[1])
prof["PaymentMethod"] = sel("Payment Method", "PaymentMethod", c[2])
prof["TotalCharges"] = None

if prof["InternetService"] == "No" and any(prof[f] not in ("No internet service",) for f in
        ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]):
    st.warning("InternetService = No, sebaiknya layanan tambahan diisi *No internet service* agar konsisten dengan data latih.")

if st.button("Prediksi", type="primary", width="stretch"):
    st.session_state["hasil"] = dict(prof=dict(prof), nama=nama, thr=thr)

if "hasil" in st.session_state:
    h = st.session_state["hasil"]; mdl = ui.model(h["nama"])
    prof = h["prof"]; thr = h["thr"]
    proba = float(mdl.predict_proba(U.profile_to_frame(prof))[0, 1])
    st.divider()
    a, b = st.columns([2, 3])
    a.plotly_chart(ui.gauge(proba, thr), width="stretch")
    a.markdown(f"{ui.badge(proba, thr)} &nbsp; Keputusan: **{'Tawarkan retensi' if proba >= thr else 'Tidak perlu'}** "
               f"(threshold {thr:.2f}, model {h['nama']})", unsafe_allow_html=True)
    with b:
        st.markdown("#### Saran tindakan")
        for s in U.rekomendasi(prof, proba, thr):
            st.markdown(f"- {s}")

    st.markdown("#### Mengapa skornya segini? (penjelasan per fitur)")
    ex_df = U.explain_local(mdl, prof, base)
    top = ex_df.head(8).iloc[::-1]
    fig = go.Figure(go.Bar(x=top["Pengaruh"] * 100, y=top["Fitur"], orientation="h",
                           marker_color=[U.KORAL if v > 0 else U.HIJAU for v in top["Pengaruh"]],
                           text=[f"{v*100:+.1f} poin" for v in top["Pengaruh"]], textposition="auto"))
    fig.update_layout(title="Pengaruh fitur terhadap probabilitas churn (poin persen)")
    fig.update_xaxes(title="Merah menaikkan risiko · Hijau menurunkan risiko")
    st.plotly_chart(ui.layout(fig, 380), width="stretch")
    st.caption("Cara hitung: setiap fitur diganti dengan nilai pelanggan 'tipikal' (modus/median data), lalu dilihat seberapa "
               "berubah probabilitasnya. Ini penjelasan lokal yang sederhana (mirip what-if), bukan SHAP.")
    with st.expander("Detail nilai"):
        st.dataframe(ex_df.astype({"Nilai pelanggan": str, "Pembanding": str}), hide_index=True, width="stretch")

    st.markdown("#### Simulasi what-if")
    w1, w2 = st.columns(2)
    k2 = w1.selectbox("Andai kontraknya diubah menjadi", opt["Contract"], index=opt["Contract"].index(prof["Contract"]))
    s2 = w2.selectbox("Andai Tech Support menjadi", opt["TechSupport"], index=opt["TechSupport"].index(prof["TechSupport"]))
    alt = dict(prof); alt["Contract"] = k2; alt["TechSupport"] = s2
    p2 = float(mdl.predict_proba(U.profile_to_frame(alt))[0, 1])
    st.metric("Probabilitas churn setelah perubahan", f"{p2:.1%}", f"{(p2 - proba)*100:+.1f} poin", delta_color="inverse")

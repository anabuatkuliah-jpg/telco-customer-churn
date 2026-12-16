import pandas as pd
import plotly.express as px
import streamlit as st

import ui
import utils as U

ui.judul("Tentang Dataset", "IBM Telco Customer Churn (Kaggle) · klasifikasi biner")
raw = ui.data_raw(); d = ui.data_eda()

vc = d["y"].value_counts()
c = st.columns(4)
c[0].metric("Baris", f"{len(d):,}"); c[1].metric("Kolom", d.shape[1] - 1)
c[2].metric("Pelanggan churn", f"{vc[1]:,}"); c[3].metric("Rasio kelas", f"{vc[0]/vc[1]:.2f} : 1")

t1, t2, t3 = st.tabs(["Kamus data", "Kualitas data", "Pratinjau & filter"])

with t1:
    kamus = pd.DataFrame([(k, *v) for k, v in U.KAMUS.items()],
                         columns=["Kolom", "Tipe", "Keterangan"])
    st.dataframe(kamus, hide_index=True, width="stretch")

with t2:
    blank = (raw["TotalCharges"].astype(str).str.strip() == "")
    audit = pd.DataFrame({
        "Pemeriksaan": ["Baris duplikat (semua kolom)", "Duplikat jika customerID diabaikan",
                        "TotalCharges kosong (berisi spasi)", "Tenure = 0 pada baris kosong tsb",
                        "Imbalance ratio"],
        "Hasil": [str(int(raw.duplicated().sum())),
                  str(int(raw.drop(columns="customerID").duplicated().sum())),
                  str(int(blank.sum())), str(int((raw.loc[blank, "tenure"] == 0).sum())),
                  f"{vc[0]/vc[1]:.2f} : 1"],
        "Makna": ["Tidak perlu hapus duplikat", "Pelanggan berbeda dapat berprofil sama, tidak dihapus",
                  "Terbaca teks (object) sehingga harus dikonversi", "Semuanya pelanggan baru: missing struktural, bukan acak",
                  "Di bawah ambang 4:1, tetapi Accuracy tetap menyesatkan"]})
    st.dataframe(audit, hide_index=True, width="stretch")
    st.warning("**Missing value tersembunyi.** 11 sel `TotalCharges` berisi spasi, bukan NaN, sehingga kolom "
               "terbaca sebagai teks. Semuanya milik pelanggan dengan `tenure = 0` (belum pernah ditagih), "
               "jadi diisi 0 dan ditandai indikator, bukan dihapus.")
    st.dataframe(raw.loc[blank, ["customerID", "tenure", "Contract", "MonthlyCharges",
                                 "TotalCharges", "Churn"]], hide_index=True, width="stretch")

with t3:
    f1, f2, f3 = st.columns(3)
    kon = f1.multiselect("Kontrak", d["Contract"].unique(), default=list(d["Contract"].unique()))
    net = f2.multiselect("Internet", d["InternetService"].unique(), default=list(d["InternetService"].unique()))
    ch = f3.multiselect("Churn", ["Yes", "No"], default=["Yes", "No"])
    sub = d[d["Contract"].isin(kon) & d["InternetService"].isin(net) & d["Churn"].isin(ch)]
    st.caption(f"{len(sub):,} baris cocok dengan filter")
    st.dataframe(sub.drop(columns="y").head(500), hide_index=True, width="stretch", height=360)

col1, col2 = st.columns(2)
cnt = d["Churn"].value_counts().reset_index()
fig = px.bar(cnt, x="Churn", y="count", color="Churn", text="count",
             color_discrete_map={"No": U.BIRU, "Yes": U.KORAL}, title="Jumlah pelanggan")
col1.plotly_chart(ui.layout(fig, 320, showlegend=False), width="stretch")
fig = px.pie(cnt, names="Churn", values="count", hole=.55, color="Churn",
             color_discrete_map={"No": U.BIRU, "Yes": U.KORAL}, title="Proporsi kelas")
col2.plotly_chart(ui.layout(fig, 320), width="stretch")

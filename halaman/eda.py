import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

import ui
import utils as U

ui.judul("Eksplorasi Data (EDA)", "Semua grafik interaktif. Arahkan kursor untuk melihat angka.")
d = ui.data_eda()
CM = {"No": U.BIRU, "Yes": U.KORAL}

t = st.tabs(["Target", "Numerik", "Kategorikal", "Korelasi & VIF", "Outlier", "Fitur paling informatif"])

# ---------------------------------------------------------------- target
with t[0]:
    rate = d["y"].mean()
    st.metric("Tingkat churn keseluruhan", f"{rate:.2%}")
    st.info("Kelas tidak seimbang (2,77 : 1). Model yang selalu menebak *No* sudah akurat 73,5% tetapi "
            "recall churn-nya 0. Karena itu fokus pada **Recall, F1, PR-AUC, ROC-AUC**.")

# --------------------------------------------------------------- numerik
with t[1]:
    f = st.selectbox("Fitur numerik", U.NUM)
    kind = st.radio("Tampilan", ["Histogram", "Box plot", "Violin"], horizontal=True)
    s = d[f].dropna()
    c = st.columns(4)
    c[0].metric("Rata-rata", f"{s.mean():,.2f}"); c[1].metric("Median", f"{s.median():,.2f}")
    c[2].metric("Skewness", f"{stats.skew(s):.2f}"); c[3].metric("Kurtosis", f"{stats.kurtosis(s):.2f}")
    if kind == "Histogram":
        fig = px.histogram(d, x=f, color="Churn", nbins=40, barmode="overlay", opacity=.65,
                           color_discrete_map=CM, marginal="rug")
    elif kind == "Box plot":
        fig = px.box(d, x="Churn", y=f, color="Churn", color_discrete_map=CM)
    else:
        fig = px.violin(d, x="Churn", y=f, color="Churn", box=True, color_discrete_map=CM)
    st.plotly_chart(ui.layout(fig, 400), width="stretch")
    st.caption("`tenure` dan `MonthlyCharges` bimodal (dua puncak), sehingga mean global kurang mewakili. "
               "Pelanggan churn cenderung bertenure pendek (median 10 vs 38 bulan) dan membayar lebih mahal.")

# ------------------------------------------------------------ kategorikal
with t[2]:
    f = st.selectbox("Fitur kategorikal", U.CAT, index=U.CAT.index("Contract"))
    g = d.groupby(f)["y"].agg(["mean", "count"]).reset_index()
    g["mean"] *= 100
    fig = px.bar(g, x=f, y="mean", text=g["mean"].round(1).astype(str) + "%",
                 hover_data={"count": True}, color_discrete_sequence=[U.KORAL])
    fig.add_hline(y=d["y"].mean() * 100, line_dash="dash", line_color=U.ABU,
                  annotation_text="rata-rata 26,5%")
    fig.update_yaxes(title="Churn rate (%)")
    st.plotly_chart(ui.layout(fig, 380), width="stretch")
    with st.expander("Ringkasan temuan utama", expanded=True):
        st.markdown("- **Month-to-month** churn 42,7% vs **Two year** 2,8%\n"
                    "- **Fiber optic** 41,9% vs DSL 19,0%\n"
                    "- **Electronic check** 45,3% vs 15-19% metode lain\n"
                    "- Tanpa **Tech Support** 41,6% vs dengan Tech Support 15,2%")

# --------------------------------------------------------------- korelasi
with t[3]:
    m = st.radio("Metode korelasi", ["pearson", "spearman"], horizontal=True)
    num = d[U.NUM].copy(); num["TotalCharges"] = num["TotalCharges"].fillna(0)
    corr = num.corr(m).round(2)
    fig = px.imshow(corr, text_auto=True, zmin=-1, zmax=1, color_continuous_scale="RdBu_r")
    a, b = st.columns(2)
    a.plotly_chart(ui.layout(fig, 340), width="stretch")
    v = U.vif_table(num).round(2).reset_index(); v.columns = ["Fitur", "VIF"]
    fig = px.bar(v, x="VIF", y="Fitur", orientation="h", text="VIF",
                 color=np.where(v["VIF"] > 5, "VIF > 5", "Aman"),
                 color_discrete_map={"VIF > 5": U.KORAL, "Aman": U.HIJAU})
    fig.add_vline(x=5, line_dash="dash", line_color=U.ORANYE); fig.add_vline(x=10, line_dash="dash", line_color="red")
    b.plotly_chart(ui.layout(fig, 340, title="Variance Inflation Factor"), width="stretch")
    st.warning("`TotalCharges` ≈ `tenure` × `MonthlyCharges` (korelasi 0,9996). Korelasinya dengan `tenure` 0,83 "
               "dan VIF-nya mendekati 10: fitur redundan yang membuat koefisien regresi tidak stabil.")
    v2 = U.vif_table(num[["tenure", "MonthlyCharges"]]).round(2)
    st.caption(f"Setelah TotalCharges dibuang: VIF tenure = {v2['tenure']}, MonthlyCharges = {v2['MonthlyCharges']}.")

# ---------------------------------------------------------------- outlier
with t[4]:
    rows = []
    for f in U.NUM:
        s = d[f].dropna(); q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
        med = s.median(); mad = np.median(np.abs(s - med))
        rows.append({"Fitur": f,
                     "IQR (1,5×)": int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()),
                     "Z-Score (|Z|>3)": int((np.abs(stats.zscore(s)) > 3).sum()),
                     "Modified Z (|M|>3,5)": int((np.abs(0.6745 * (s - med) / mad) > 3.5).sum())})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.info("Tidak ada outlier menurut IQR maupun Z-Score. Modified Z menandai 136 baris pada TotalCharges karena "
            "distribusinya menceng dan MAD kecil. Itu artefak metode, bukan data anomali, sehingga tidak ada data yang dibuang.")
    ekor = d[d["tenure"] <= 2]
    st.markdown(f"**Ekor ekstrem pelanggan baru (tenure ≤ 2 bulan):** {len(ekor):,} pelanggan, churn "
                f"**{ekor['y'].mean():.1%}** (2,2× rata-rata). Ini sinyal asli, jadi tidak boleh dibuang.")

# ------------------------------------------------------------------- MI
with t[5]:
    from sklearn.feature_selection import mutual_info_classif

    @st.cache_data
    def mi():
        X = d[U.FEATURES].copy(); X["TotalCharges"] = X["TotalCharges"].fillna(0)
        for c in U.CAT:
            X[c] = X[c].astype("category").cat.codes
        s = mutual_info_classif(X, d["y"], random_state=0,
                                discrete_features=[c in U.CAT for c in X.columns])
        return pd.Series(s, X.columns).sort_values()
    s = mi()
    fig = px.bar(s, orientation="h", color_discrete_sequence=[U.BIRU], labels={"value": "Mutual Information", "index": ""})
    st.plotly_chart(ui.layout(fig, 520, showlegend=False), width="stretch")
    st.caption("Mutual Information menangkap hubungan non-linear. Teratas: Contract, tenure, OnlineSecurity, "
               "TechSupport. `gender` dan `PhoneService` hampir tidak informatif.")

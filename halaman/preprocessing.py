import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
import utils as U

ui.judul("Preprocessing", "Setiap keputusan berbasis bukti EDA dan dibungkus Pipeline agar bebas kebocoran data")
raw = ui.data_raw(); M = ui.metrik()

with st.expander("1. Pemisahan data lebih dulu (anti-leakage)", expanded=True):
    s = M["split"]
    c = st.columns(4)
    c[0].metric("Data latih", f"{s['n_train']:,}"); c[1].metric("Data uji", f"{s['n_test']:,}")
    c[2].metric("Churn (latih)", f"{s['churn_train']:.2%}"); c[3].metric("Churn (uji)", f"{s['churn_test']:.2%}")
    st.code("train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)", "python")
    st.write("Split 80/20 berstrata dilakukan **sebelum** statistik apa pun dihitung. Semua imputasi, scaling, "
             "dan encoding hanya di-`fit` pada data latih di dalam `Pipeline`.")

with st.expander("2. customerID dibuang"):
    st.write("`customerID` unik untuk setiap baris (uniqueness ratio 1,0) sehingga tidak punya daya prediksi. "
             "Jika ikut di-encode, model pohon menghafalnya dan menyerap ±22-25% feature importance padahal "
             "AUC-nya sendiri ≈ 0,5.")

with st.expander("3. Missing value TotalCharges: aturan domain + indikator", expanded=True):
    blank = raw["TotalCharges"].astype(str).str.strip() == ""
    st.write(f"**{int(blank.sum())} baris** `TotalCharges` kosong, seluruhnya `tenure = 0` (pelanggan baru, belum ditagih). "
             "Ini *missing struktural*, bukan acak (bukan MCAR), sehingga `dropna()` tidak tepat: segmen pelanggan baru "
             "hilang total dan model bisa gagal saat menilai pelanggan baru di produksi.")
    a, b = st.columns(2)
    a.markdown("**Sebelum**"); a.dataframe(raw.loc[blank, ["customerID", "tenure", "TotalCharges"]].head(6), hide_index=True)
    fixed = raw.loc[blank, ["customerID", "tenure"]].copy(); fixed["TotalCharges"] = 0.0
    fixed["TC_is_missing"] = 1
    b.markdown("**Sesudah**"); b.dataframe(fixed.head(6), hide_index=True)
    st.code('D["TC_is_missing"] = D["TotalCharges"].isna().astype(int)\n'
            'D.loc[D["tenure"] == 0, "TotalCharges"] = 0.0', "python")

with st.expander("4. Pipeline: imputasi, scaling, encoding"):
    st.markdown("- **Numerik (3):** imputasi median → `StandardScaler` (wajib untuk KNN & Logistic Regression)\n"
                "- **Kategorikal (16 + indikator):** imputasi modus → `OneHotEncoder(handle_unknown='ignore')` "
                "(aman terhadap kategori baru saat produksi)\n"
                "- **Tanpa transformasi log:** semua |skewness| < 1, dan log1p justru menaikkan skewness.")
    import inspect
    st.code(inspect.getsource(U.make_preprocessor), "python")
    st.metric("Kolom setelah transformasi", f"{M['pca']['n_features']} fitur")

with st.expander("5. Ketidakseimbangan kelas"):
    st.write("Rasio 2,77 : 1 (di bawah ambang 4 : 1) → tidak perlu resampling. Dipakai *stratified split/CV*, metrik PR-AUC/F1/Recall, "
             "dan **pemilihan threshold** berbasis biaya (halaman Modelling).")

st.divider()
st.subheader("Demo interaktif: seberapa berbahaya data leakage?")
st.write("Kami membuat **fitur noise murni** (tanpa informasi apa pun) lalu memilih 20 fitur terbaik berdasarkan label. "
         "Jika seleksi dilakukan *sebelum* split, model tampak bagus padahal seharusnya acak (AUC ≈ 0,5).")
c1, c2 = st.columns(2)
n_noise = c1.slider("Jumlah fitur noise", 200, 2000, 1000, 200)
n_rep = c2.slider("Jumlah split acak", 3, 15, 5)
if st.button("Jalankan simulasi", type="primary"):
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    y = (raw["Churn"] == "Yes").astype(int).values
    rng = np.random.default_rng(0)
    bocor, aman = [], []
    bar = st.progress(0.0)
    for i in range(n_rep):
        Xn = rng.normal(size=(len(y), n_noise))
        Xs = SelectKBest(f_classif, k=20).fit_transform(Xn, y)            # melihat label di seluruh data
        a, b, c, d = train_test_split(Xs, y, test_size=.2, random_state=i, stratify=y)
        bocor.append(roc_auc_score(d, LogisticRegression(max_iter=500).fit(a, c).predict_proba(b)[:, 1]))
        a, b, c, d = train_test_split(Xn, y, test_size=.2, random_state=i, stratify=y)
        pipe = Pipeline([("s", SelectKBest(f_classif, k=20)), ("m", LogisticRegression(max_iter=500))]).fit(a, c)
        aman.append(roc_auc_score(d, pipe.predict_proba(b)[:, 1]))
        bar.progress((i + 1) / n_rep)
    fig = go.Figure(go.Bar(x=["Seleksi di luar Pipeline (BOCOR)", "Seleksi di dalam Pipeline (BENAR)"],
                           y=[np.mean(bocor), np.mean(aman)], marker_color=[U.KORAL, U.HIJAU],
                           text=[f"{np.mean(bocor):.3f}", f"{np.mean(aman):.3f}"], textposition="outside"))
    fig.add_hline(y=.5, line_dash="dash", annotation_text="AUC acak = 0,5")
    fig.update_yaxes(range=[.4, .95], title="AUC data uji")
    st.plotly_chart(ui.layout(fig, 360), width="stretch")
    st.success("Kebocoran menggelembungkan AUC dari ±0,5 menjadi ±0,8 pada data yang sebenarnya tidak punya sinyal. "
               "Karena itu semua langkah yang 'melihat' data wajib berada di dalam Pipeline.")

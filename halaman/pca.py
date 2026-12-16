import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui
import utils as U

ui.judul("Reduksi Dimensi (PCA)", "PCA difit hanya pada data latih setelah standardisasi")
P = ui.metrik()["pca"]
evr, cum = P["evr"], P["cum"]
n = P["n_features"]

k = st.slider("Jumlah komponen utama", 2, 30, P["k90"])
c = st.columns(3)
c[0].metric("Varians dipertahankan", f"{cum[k-1]:.1%}")
c[1].metric("Dimensi", f"{n} → {k}")
c[2].metric("Pengurangan dimensi", f"{1 - k/n:.0%}")

fig = go.Figure()
x = list(range(1, len(evr) + 1))
fig.add_bar(x=x, y=evr, name="Varians individual", marker_color=U.BIRU_MUDA)
fig.add_scatter(x=x, y=cum, name="Kumulatif", line=dict(color=U.BIRU, width=3))
fig.add_hline(y=.9, line_dash="dash", line_color=U.ORANYE, annotation_text=f"90% = {P['k90']} komponen")
fig.add_hline(y=.95, line_dash="dot", line_color=U.KORAL, annotation_text=f"95% = {P['k95']} komponen")
fig.add_vline(x=k, line_color="#1F2A44", line_dash="dot")
fig.update_layout(title="Scree plot"); fig.update_xaxes(title="Komponen", range=[0, 32]); fig.update_yaxes(title="Explained variance ratio")
st.plotly_chart(ui.layout(fig, 400), width="stretch")

a, b = st.columns(2)
with a:
    sc = pd.DataFrame({"PC1": P["scatter"]["pc1"], "PC2": P["scatter"]["pc2"],
                       "Churn": ["Yes" if v else "No" for v in P["scatter"]["y"]]})
    fig = px.scatter(sc, x="PC1", y="PC2", color="Churn", opacity=.5,
                     color_discrete_map={"No": U.BIRU, "Yes": U.KORAL},
                     title=f"Proyeksi data latih (PC1 {evr[0]:.1%}, PC2 {evr[1]:.1%})")
    st.plotly_chart(ui.layout(fig, 400), width="stretch")
with a:
    st.caption("Kelas masih tumpang tindih karena PCA tidak memakai label. Namun pola gradasi churn terlihat di bagian bawah.")
with b:
    pc = st.radio("Muatan (loading) komponen", ["PC1", "PC2", "PC3"], horizontal=True)
    ld = pd.Series(P["loadings"][pc]).sort_values()
    fig = px.bar(ld, orientation="h", color=(ld > 0).map({True: "positif", False: "negatif"}),
                 color_discrete_map={"positif": U.BIRU, "negatif": U.KORAL}, title=f"8 fitur dominan {pc}")
    st.plotly_chart(ui.layout(fig, 340, showlegend=False), width="stretch")

st.subheader("Dampak PCA terhadap performa (Logistic Regression, data uji)")
perf = pd.DataFrame(P["perf"])
fig = go.Figure()
fig.add_scatter(x=perf["k"], y=perf["roc"], name="ROC-AUC", mode="lines+markers", line=dict(color=U.BIRU))
fig.add_scatter(x=perf["k"], y=perf["pr"], name="PR-AUC", mode="lines+markers", line=dict(color=U.KORAL))
fig.add_vline(x=P["k90"], line_dash="dash", line_color=U.ORANYE, annotation_text="90% varians")
fig.update_xaxes(title="Jumlah komponen"); fig.update_yaxes(title="Skor")
st.plotly_chart(ui.layout(fig, 360), width="stretch")
row = perf.iloc[(perf["k"] - k).abs().argmin()]
st.info(f"Pada **{int(row['k'])} komponen**: ROC-AUC {row['roc']:.3f}, PR-AUC {row['pr']:.3f}, F1 {row['f1']:.3f}. "
        f"Model penuh ({n} fitur): ROC-AUC {perf.iloc[-1]['roc']:.3f}.")
st.markdown("**Kesimpulan:** PCA meringkas redundansi hasil one-hot (misalnya enam kolom *No internet service* identik) menjadi "
            f"±{P['k90']} komponen dengan penurunan performa yang kecil. Kekurangannya, komponen sulit ditafsirkan; bila "
            "interpretabilitas lebih penting, model tanpa PCA tetap pilihan wajar.")

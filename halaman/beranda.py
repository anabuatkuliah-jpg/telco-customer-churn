import streamlit as st

import ui

d = ui.data_eda()
M = ui.metrik()
best = M["best_model"]; mb = M["models"][best]

st.markdown(f"""<div class="hero"><h1>Prediksi Customer Churn · Telco</h1>
<p>Aplikasi Machine Learning end-to-end: dari EDA, preprocessing, PCA, perbandingan 5 model,
hingga prediksi pelanggan dengan rekomendasi retensi.</p></div>""", unsafe_allow_html=True)

c = st.columns(4)
c[0].metric("Pelanggan", f"{len(d):,}")
c[1].metric("Tingkat churn", f"{d['y'].mean():.1%}")
c[2].metric(f"ROC-AUC ({best})", f"{mb['test']['ROC-AUC']:.3f}")
c[3].metric("PR-AUC (baseline 0,265)", f"{mb['test']['PR-AUC']:.3f}")

st.subheader("Alur aplikasi")
a, b, c3 = st.columns(3)
with a:
    st.markdown("**1 · Pahami data**\n\nProfil dataset, kualitas data, dan EDA interaktif: distribusi, "
                "korelasi, VIF, dan faktor pemicu churn.")
with b:
    st.markdown("**2 · Siapkan & modelkan**\n\nPipeline anti-leakage, PCA interaktif, lalu 5 algoritma "
                "dibandingkan dengan metrik yang tepat untuk data tidak seimbang.")
with c3:
    st.markdown("**3 · Pakai hasilnya**\n\nPrediksi per pelanggan lengkap dengan penjelasan faktor risiko, "
                "prediksi massal CSV, dan simulator biaya untuk menentukan threshold.")

st.info("**Temuan utama:** churn paling tinggi pada kontrak *Month-to-month* (42,7%), layanan "
        "*Fiber optic* (41,9%) dan pelanggan baru (tenure pendek). Accuracy bukan metrik yang tepat "
        "(model dummy sudah 73,5%), jadi kami memakai ROC-AUC, PR-AUC, Recall, dan biaya bisnis.")

st.subheader(f"Anggota {ui.KELOMPOK}")
cols = st.columns(len(ui.ANGGOTA))
for col, (nama, nim) in zip(cols, ui.ANGGOTA):
    col.markdown(f'<div class="card"><b>{nama}</b><br><small>NIM {nim}</small></div>',
                 unsafe_allow_html=True)
st.caption(f"Kelas {ui.KELAS} · Dosen pengampu: {ui.DOSEN} · Program Studi Teknik Informatika, "
           "Fakultas Ilmu Komputer, Universitas Pamulang")

with st.expander("Mengapa memprediksi churn penting?"):
    st.write("Biaya mempertahankan pelanggan lama umumnya lebih rendah daripada mendapatkan pelanggan "
             "baru. Dengan skor risiko, tim retensi dapat memprioritaskan pelanggan yang paling mungkin pergi "
             "alih-alih menawarkan promo ke semua orang.")

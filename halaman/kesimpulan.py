import pandas as pd
import streamlit as st

import ui
import utils as U

ui.judul("Kesimpulan & Saran")
M = ui.metrik(); best = M["best_model"]; mb = M["models"][best]

st.subheader("Ringkasan hasil model (data uji)")
rows = [{"Model": n, "ROC-AUC": round(M["models"][n]["test"]["ROC-AUC"], 3), "PR-AUC": round(M["models"][n]["test"]["PR-AUC"], 3),
         "Recall @0,50": round(M["models"][n]["test"]["Recall"], 3), "F1 @0,50": round(M["models"][n]["test"]["F1"], 3),
         "Threshold biaya-min": M["models"][n]["thr_cost"]} for n in U.MODEL_NAMES]
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.success(f"**{best}** terpilih berdasarkan CV ROC-AUC (ROC-AUC uji {mb['test']['ROC-AUC']:.3f}, PR-AUC {mb['test']['PR-AUC']:.3f}; "
           "baseline PR-AUC 0,265). Tiga model teratas setara secara statistik, sedangkan KNN dan Decision Tree sedikit tertinggal.")

st.subheader("Saran bisnis")
st.markdown("""
- **Kontrak bulanan** (churn 43%) dan **tenure rendah** adalah target utama retensi: tawarkan promo upgrade ke kontrak 1-2 tahun.
- Pengguna **Fiber optic** (42%) tanpa **Tech Support**: berikan dukungan teknis atau bundling keamanan online.
- Pembayaran **Electronic check** (45%): dorong pembayaran otomatis dengan insentif kecil.
- Gunakan **threshold berbasis biaya**, bukan 0,50. Dengan asumsi FN:FP = 5:1, model menangkap sekitar 85% pelanggan churn.
""")

st.subheader("Keterbatasan")
st.markdown("""
- Biaya FN/FP hanyalah **asumsi ilustratif**; ganti dengan data bisnis nyata.
- Evaluasi memakai **satu pembagian** data uji, sehingga selisih kecil antar model (< 0,01 AUC) tidak boleh dianggap signifikan.
- Data observasional: faktor risiko menunjukkan **asosiasi**, bukan sebab-akibat.
- Penjelasan per pelanggan bersifat what-if sederhana; belum ada pemantauan *data drift*, sehingga model perlu dilatih ulang berkala.
- Hiperparameter memakai konfigurasi hasil tuning pada laporan modeling, bukan tuning ulang di aplikasi.
""")

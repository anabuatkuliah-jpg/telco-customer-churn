# Telco Customer Churn · Aplikasi Streamlit (Kelompok 4)

Aplikasi web ML end-to-end: EDA interaktif, preprocessing anti-leakage, PCA interaktif, perbandingan 5 model,
simulator threshold berbasis biaya, prediksi satu pelanggan (dengan penjelasan faktor & what-if), dan prediksi massal CSV.

## Struktur
```
app.py            navigasi multipage (st.navigation)
ui.py             tema, cache, komponen
utils.py          data, pipeline, metrik, threshold, penjelasan
train_all.py      melatih model -> artifacts/ (jalankan sekali)
halaman/          9 halaman aplikasi
data/telco.csv    dataset
artifacts/        model .joblib, metrics.json, preds.npz (hasil train_all.py)
```

## Jalankan lokal
```
pip install -r requirements.txt
python train_all.py        # opsional, artifacts sudah disertakan
streamlit run app.py
```

## Deploy gratis (Streamlit Community Cloud)
1. Buat repo GitHub publik, unggah seluruh isi folder ini (termasuk `artifacts/` dan `data/`).
2. Buka https://share.streamlit.io → *Create app* → pilih repo, branch `main`, file utama `app.py`.
3. Klik *Deploy*. Tautan `https://<nama-app>.streamlit.app` siap dikumpulkan.

Catatan: versi scikit-learn saat deploy sebaiknya sama dengan saat `train_all.py` dijalankan. Jika muncul error
unpickle, jalankan ulang `python train_all.py`, lalu commit folder `artifacts/` yang baru.

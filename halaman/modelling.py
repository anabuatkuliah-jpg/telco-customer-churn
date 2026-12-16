import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

import ui
import utils as U

ui.judul("Modelling & Evaluasi", "5 algoritma dari 3 paradigma, dievaluasi pada data uji yang tidak dipakai memilih model")
M = ui.metrik(); P = ui.preds(); y = P["y_test"]
best = M["best_model"]

t = st.tabs(["Perbandingan model", "Kurva ROC & PR", "Confusion matrix", "Threshold & biaya bisnis", "Fitur terpenting"])

with t[0]:
    rows = []
    for n in U.MODEL_NAMES:
        m = M["models"][n]
        rows.append({"Model": n + (" ★" if n == best else ""), "CV ROC-AUC": f"{m['cv_roc_mean']:.3f} ± {m['cv_roc_std']:.3f}",
                     **{k: round(v, 3) for k, v in m["test"].items()}})
    rows.append({"Model": "Baseline (Dummy)", "CV ROC-AUC": "0.500", "Accuracy": round(M["baseline"]["Accuracy"], 3),
                 "ROC-AUC": 0.5, "PR-AUC": round(M["baseline"]["PR-AUC"], 3)})
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption("Metrik pada threshold 0,50. ★ = terbaik menurut CV ROC-AUC (dipilih tanpa melihat data uji).")
    pilih = st.multiselect("Metrik di grafik", ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "MCC", "Balanced Acc"],
                           default=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"])
    long = pd.DataFrame([{"Model": n, "Metrik": k, "Skor": M["models"][n]["test"][k]}
                         for n in U.MODEL_NAMES for k in pilih])
    fig = px.bar(long, x="Model", y="Skor", color="Metrik", barmode="group", color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(ui.layout(fig, 400), width="stretch")
    st.warning("Accuracy tampak tinggi (≈ 0,80) karena kelas tidak seimbang. Pada threshold 0,50 semua model hanya menangkap "
               "±50-59% pelanggan churn. Pembeda sebenarnya adalah ROC-AUC/PR-AUC dan pilihan threshold.")
    gap = M["models"][best]["cv_roc_std"]
    st.info(f"Selisih tiga model teratas (±0,003 AUC) lebih kecil daripada simpangan baku antar-fold (±{gap:.3f}), "
            "sehingga secara statistik **setara**. Logistic Regression adalah alternatif yang ringan dan transparan.")

with t[1]:
    sel = st.multiselect("Model", U.MODEL_NAMES, default=["Logistic Regression", "Random Forest", "Gradient Boosting"])
    a, b = st.columns(2)
    f1 = go.Figure(); f2 = go.Figure()
    for n in sel:
        p = P["test_" + n.replace(" ", "_")]
        fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
        f1.add_scatter(x=fpr, y=tpr, name=f"{n} ({M['models'][n]['test']['ROC-AUC']:.3f})", mode="lines")
        f2.add_scatter(x=rc, y=pr, name=f"{n} ({M['models'][n]['test']['PR-AUC']:.3f})", mode="lines")
    f1.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color=U.ABU), name="Acak")
    f2.add_hline(y=y.mean(), line_dash="dash", line_color=U.ABU, annotation_text="baseline 0,265")
    f1.update_layout(title="Kurva ROC", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    f2.update_layout(title="Kurva Precision-Recall", xaxis_title="Recall", yaxis_title="Precision")
    a.plotly_chart(ui.layout(f1, 400, legend=dict(orientation="h", y=-.25)), width="stretch")
    b.plotly_chart(ui.layout(f2, 400, legend=dict(orientation="h", y=-.25)), width="stretch")

with t[2]:
    n = st.selectbox("Model", U.MODEL_NAMES, index=U.MODEL_NAMES.index(best), key="cm_model")
    thr = st.slider("Threshold", 0.05, 0.95, 0.50, 0.01, key="cm_thr")
    tn, fp, fn, tp = U.confusion(y, P["test_" + n.replace(" ", "_")], thr)
    fig = px.imshow([[tn, fp], [fn, tp]], text_auto=True, color_continuous_scale="Blues",
                    x=["Prediksi: Tidak churn", "Prediksi: Churn"], y=["Aktual: Tidak churn", "Aktual: Churn"])
    a, b = st.columns([3, 2])
    a.plotly_chart(ui.layout(fig, 360, coloraxis_showscale=False), width="stretch")
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    b.metric("Recall (churn tertangkap)", f"{rec:.1%}"); b.metric("Precision", f"{prec:.1%}")
    b.metric("Accuracy", f"{(tp + tn) / len(y):.1%}")
    b.caption(f"Pelanggan churn terlewat (FN): {fn} · Penawaran sia-sia (FP): {fp}")

with t[3]:
    st.write("Dataset tidak memuat biaya. Gunakan slider untuk **mensimulasikan** biaya melewatkan pelanggan churn (FN) dan biaya "
             "menawarkan retensi ke pelanggan yang tidak akan pergi (FP). Threshold dipilih dari prediksi *out-of-fold* data latih, "
             "lalu dievaluasi di data uji (tanpa mengintip).")
    n = st.selectbox("Model", U.MODEL_NAMES, index=U.MODEL_NAMES.index(best), key="cost_model")
    c1, c2 = st.columns(2)
    cfn = c1.slider("Biaya melewatkan churn (FN)", 1, 20, 5)
    cfp = c2.slider("Biaya penawaran sia-sia (FP)", 1, 20, 1)
    key = n.replace(" ", "_"); oof = P["oof_" + key]; ptest = P["test_" + key]
    thr_cost = U.best_cost_threshold(P["y_train"], oof, cfn, cfp)
    thr_f1 = M["models"][n]["thr_f1"]
    cur = U.cost_curve(y, ptest, cfn, cfp)
    fig = go.Figure(go.Scatter(x=U.GRID, y=cur, line=dict(color=U.BIRU, width=3), name="Biaya total (data uji)"))
    fig.add_vline(x=0.5, line_dash="dot", line_color=U.ABU, annotation_text="default 0,50")
    fig.add_vline(x=thr_f1, line_dash="dash", line_color=U.HIJAU, annotation_text=f"F1-opt {thr_f1:.2f}", annotation_position="bottom")
    fig.add_vline(x=thr_cost, line_dash="dash", line_color=U.KORAL, annotation_text=f"Biaya-min {thr_cost:.2f}")
    fig.update_xaxes(title="Threshold"); fig.update_yaxes(title="Biaya total (unit relatif)")
    st.plotly_chart(ui.layout(fig, 380), width="stretch")
    pol = []
    for nama, th in [("Default 0,50", .5), ("F1-optimal", thr_f1), ("Biaya-minimum", thr_cost)]:
        tn, fp, fn, tp = U.confusion(y, ptest, th)
        pol.append({"Kebijakan": nama, "Threshold": th, "Recall": round(tp / (tp + fn), 3), "Precision": round(tp / max(tp + fp, 1), 3),
                    "FN": fn, "FP": fp, "Biaya": cfn * fn + cfp * fp})
    pol.append({"Kebijakan": "Tawarkan ke semua", "Threshold": 0, "Recall": 1.0, "Precision": round(y.mean(), 3),
                "FN": 0, "FP": int((y == 0).sum()), "Biaya": cfp * int((y == 0).sum())})
    pol.append({"Kebijakan": "Tidak menawarkan", "Threshold": 1, "Recall": 0.0, "Precision": np.nan,
                "FN": int(y.sum()), "FP": 0, "Biaya": cfn * int(y.sum())})
    st.dataframe(pd.DataFrame(pol), hide_index=True, width="stretch")
    st.caption("Semakin mahal kehilangan pelanggan dibanding biaya promo, semakin rendah threshold optimal dan semakin tinggi recall.")

with t[4]:
    pi = pd.DataFrame(M["perm_importance"]).head(12).iloc[::-1]
    fig = go.Figure(go.Bar(x=pi["mean"], y=pi["fitur"], orientation="h", marker_color=U.BIRU,
                           error_x=dict(type="data", array=pi["std"])))
    fig.update_layout(title=f"Permutation importance ({best}): penurunan ROC-AUC data uji")
    st.plotly_chart(ui.layout(fig, 440), width="stretch")
    st.caption("Fitur paling berpengaruh: tenure, Contract, InternetService, OnlineSecurity, TechSupport. Untuk menjelaskan "
               "pengaruh fitur gunakan permutation importance, bukan koefisien mentah regresi (rentan multikolinearitas).")

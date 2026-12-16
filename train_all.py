"""Jalankan sekali secara lokal: python train_all.py
Menghasilkan folder artifacts/ (model, metrik, prediksi, PCA) yang dibaca aplikasi."""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline

import utils as U

t0 = time.time()
df = U.load_clean_view()
y = df["y"]
X = df.drop(columns=["y", "Churn"])
X["TotalCharges"] = U.load_raw()["TotalCharges"]  # mentah; dibersihkan di dalam pipeline
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=U.SEED, stratify=y)
cv = StratifiedKFold(5, shuffle=True, random_state=U.SEED)

(U.ART / "models").mkdir(parents=True, exist_ok=True)
M = {"split": {"n_train": len(Xtr), "n_test": len(Xte),
               "churn_train": float(ytr.mean()), "churn_test": float(yte.mean())},
     "models": {}, "cost": {"fn": 5, "fp": 1}}
test_p, oof_p = {}, {}

for name in U.MODEL_NAMES:
    pipe = U.make_pipeline(name)
    cvr = cross_validate(pipe, Xtr, ytr, cv=cv, scoring=["roc_auc", "average_precision"], n_jobs=1)
    oof = cross_val_predict(U.make_pipeline(name), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    pipe.fit(Xtr, ytr)
    p = pipe.predict_proba(Xte)[:, 1]
    test_p[name], oof_p[name] = p, oof
    t_f1 = U.best_f1_threshold(ytr.values, oof)
    t_cost = U.best_cost_threshold(ytr.values, oof, 5, 1)
    M["models"][name] = {
        "test": U.eval_at(yte.values, p, 0.5),
        "cv_roc_mean": float(cvr["test_roc_auc"].mean()), "cv_roc_std": float(cvr["test_roc_auc"].std()),
        "cv_pr_mean": float(cvr["test_average_precision"].mean()),
        "cv_pr_std": float(cvr["test_average_precision"].std()),
        "thr_f1": t_f1, "thr_cost": t_cost,
    }
    joblib.dump(pipe, U.ART / "models" / (name.replace(" ", "_") + ".joblib"), compress=3)
    print(f"{name:20s} ROC {M['models'][name]['test']['ROC-AUC']:.4f} "
          f"PR {M['models'][name]['test']['PR-AUC']:.4f}  ({time.time()-t0:.0f}s)")

# Baseline dummy
M["baseline"] = {"Accuracy": float(1 - yte.mean()), "PR-AUC": float(yte.mean()), "ROC-AUC": 0.5}

# Model terbaik menurut CV ROC-AUC (bukan data uji)
best = max(U.MODEL_NAMES, key=lambda n: M["models"][n]["cv_roc_mean"])
M["best_model"] = best

# Permutation importance (model terbaik, data uji)
pipe = joblib.load(U.ART / "models" / (best.replace(" ", "_") + ".joblib"))
pi = permutation_importance(pipe, Xte, yte, scoring="roc_auc", n_repeats=5,
                            random_state=U.SEED, n_jobs=1)
M["perm_importance"] = sorted(
    [{"fitur": f, "mean": float(m), "std": float(s)}
     for f, m, s in zip(Xte.columns, pi.importances_mean, pi.importances_std)
     if f != "customerID"], key=lambda d: -d["mean"])

np.savez_compressed(U.ART / "preds.npz", y_test=yte.values, y_train=ytr.values,
                    **{"test_" + k.replace(" ", "_"): v for k, v in test_p.items()},
                    **{"oof_" + k.replace(" ", "_"): v for k, v in oof_p.items()})

# ---------------------------------------------------------------- PCA
Ztr = Pipeline(U.make_pipeline("Logistic Regression").steps[:2]).fit(Xtr, ytr)
A = Ztr.transform(Xtr); B = Ztr.transform(Xte)
names = [n.split("__", 1)[1] for n in Ztr.named_steps["prep"].get_feature_names_out()]
pca = PCA(random_state=U.SEED).fit(A)
evr = pca.explained_variance_ratio_
cum = np.cumsum(evr)
Ap = pca.transform(A)
ks = [2, 3, 5, 8, 10, 12, 15, 18, 20, 25, 30, A.shape[1]]
perf = []
for k in ks:
    p_k = PCA(n_components=k, random_state=U.SEED).fit(A)
    lr = LogisticRegression(max_iter=2000).fit(p_k.transform(A), ytr)
    pr = lr.predict_proba(p_k.transform(B))[:, 1]
    perf.append({"k": k, "roc": float(roc_auc_score(yte, pr)),
                 "pr": float(average_precision_score(yte, pr)),
                 "f1": float(f1_score(yte, (pr >= .5).astype(int)))})
load = pd.DataFrame(pca.components_[:3].T, index=names, columns=["PC1", "PC2", "PC3"])
M["pca"] = {
    "n_features": int(A.shape[1]), "evr": evr.tolist(), "cum": cum.tolist(),
    "k90": int(np.argmax(cum >= .90) + 1), "k95": int(np.argmax(cum >= .95) + 1),
    "perf": perf,
    "loadings": {c: load[c].reindex(load[c].abs().sort_values(ascending=False).index)
                 .head(8).round(3).to_dict() for c in load.columns},
    "scatter": {"pc1": Ap[:, 0].round(3).tolist(), "pc2": Ap[:, 1].round(3).tolist(),
                "y": ytr.tolist()},
}
(U.ART / "metrics.json").write_text(json.dumps(M))
print("Model terbaik (CV):", best, f"| selesai {time.time()-t0:.0f}s")

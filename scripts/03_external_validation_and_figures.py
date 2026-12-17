"""Fit on all of GSE183795, test on the independent series GSE28735, and make figures."""
import numpy as np, pandas as pd, warnings
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, accuracy_score, f1_score, balanced_accuracy_score, precision_score, recall_score
warnings.filterwarnings("ignore")
K, SEED = 200, 42
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})

def load(acc):
    X = pd.read_csv(f"data/processed/{acc}_gene_expression.csv.gz", index_col=0)
    ss = pd.read_csv(f"data/processed/{acc}_samples.csv").set_index("gsm").loc[X.index]
    return X, ss
Xtr, sstr = load("GSE183795"); Xte, ste = load("GSE28735")
genes = sorted(set(Xtr.columns) & set(Xte.columns))
z = lambda d: (d - d.mean()) / d.std(ddof=0).replace(0, 1)
Xtr, Xte = z(Xtr[genes]), z(Xte[genes])
ytr, yte = sstr["label"].values, ste["label"].values
print("shared genes", len(genes))

sel = lambda: SelectKBest(f_classif, k=K)
models = {
    "Logistic regression (L2)": Pipeline([("s", sel()), ("m", LogisticRegression(C=0.05, max_iter=2000))]),
    "Logistic regression (L1)": Pipeline([("s", sel()), ("m", LogisticRegression(penalty="l1", solver="liblinear", C=0.1))]),
    "SVM (RBF)": Pipeline([("s", sel()), ("m", SVC(C=1.0, gamma="scale", probability=True, random_state=SEED))]),
    "Random forest": Pipeline([("s", sel()), ("m", RandomForestClassifier(n_estimators=500, n_jobs=2, random_state=SEED))]),
    "Gradient boosting": Pipeline([("s", sel()), ("m", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=SEED))]),
}
rng = np.random.default_rng(SEED)
def boot_auc(y, p, n=2000):
    # resample pairs (tumour/non-tumour of one patient are consecutive in GSE28735 only by design; sample-level bootstrap used)
    a = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: a.append(roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5])

rows, probs = [], {}
for name, pipe in models.items():
    pipe.fit(Xtr, ytr)
    p = pipe.predict_proba(Xte)[:, 1]; probs[name] = p
    pred = (p >= .5).astype(int); lo, hi = boot_auc(yte, p)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    rows.append(dict(model=name, auc=roc_auc_score(yte, p), auc_ci_low=lo, auc_ci_high=hi,
                     accuracy=accuracy_score(yte, pred), balanced_accuracy=balanced_accuracy_score(yte, pred),
                     precision=precision_score(yte, pred), sensitivity=recall_score(yte, pred),
                     specificity=tn / (tn + fp), f1=f1_score(yte, pred), TN=tn, FP=fp, FN=fn, TP=tp))
ext = pd.DataFrame(rows).round(3); ext.to_csv("results/external_validation_GSE28735.csv", index=False)
print(ext.to_string())
pd.DataFrame({"gsm": Xte.index, "true_label": yte, **{k: v for k, v in probs.items()}}).to_csv("results/external_predictions.csv", index=False)

# ---- genes behind the logistic model --------------------------------------
lr = models["Logistic regression (L2)"]
selected = Xtr.columns[lr.named_steps["s"].get_support()]
coef = pd.Series(lr.named_steps["m"].coef_[0], index=selected).sort_values()
stab = pd.read_csv("results/gene_selection_stability.csv", index_col=0).iloc[:, 0]
dm = (Xtr[ytr == 1].mean() - Xtr[ytr == 0].mean())               # tumour minus non-tumour, z-score units
dm_te = (Xte[yte == 1].mean() - Xte[yte == 0].mean())
tab = pd.DataFrame({"mean_diff_tumour_minus_nontumour_GSE183795": dm[selected],
                    "mean_diff_tumour_minus_nontumour_GSE28735": dm_te[selected],
                    "model_coefficient": coef,
                    "selected_in_cv_folds_of_25": stab.reindex(coef.index).fillna(0).astype(int)})
tab["direction_in_tumour"] = np.where(tab.iloc[:, 0] > 0, "higher", "lower")
tab = tab.reindex(tab.iloc[:, 0].abs().sort_values(ascending=False).index)
tab.to_csv("results/logistic_model_genes.csv")
print(tab.head(10).round(2).to_string())
# do the model's genes behave the same way in the independent series?
agree = (np.sign(dm[selected]) == np.sign(dm_te[selected])).mean()
print("share of 200 model genes with same direction in GSE28735:", round(agree, 3))

# ---- figures ---------------------------------------------------------------
cv = pd.read_csv("results/cv_fold_metrics.csv"); oof = np.load("results/cv_oof_probabilities.npz", allow_pickle=True)
order = cv.groupby("model").auc.mean().sort_values(ascending=False).index.tolist()
col = "#1f6f8b"; col2 = "#c8553d"

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
pca = PCA(2).fit(Xtr)
for d, (X, ss, t) in enumerate([(Xtr, sstr, "GSE183795 (training)"), (Xte, ste, "GSE28735 (external test)")]):
    pc = PCA(2).fit_transform(X)
    for lab, c, n in [(0, col, "non-tumour"), (1, col2, "tumour")]:
        m = ss["label"].values == lab
        ax[d].scatter(pc[m, 0], pc[m, 1], s=14, c=c, label=n, alpha=.8, lw=0)
    ax[d].set_title(t); ax[d].set_xlabel("PC1"); ax[d].set_ylabel("PC2"); ax[d].legend(frameon=False)
plt.tight_layout(); plt.savefig("figures/fig1_pca.png"); plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
ax.boxplot([cv[cv.model == m].auc for m in order], vert=False, tick_labels=order, patch_artist=True,
           boxprops=dict(facecolor="#cfe3ea"), medianprops=dict(color=col2))
ax.set_xlabel("ROC AUC per fold (5 x repeated 5-fold, patient-grouped)"); ax.invert_yaxis()
plt.tight_layout(); plt.savefig("figures/fig2_model_comparison_cv.png"); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
y = oof["y"]; best = "Logistic_regression_(L2)"
for r in range(oof[best].shape[0]):
    f, t, _ = roc_curve(y, oof[best][r]); ax[0].plot(f, t, c=col, alpha=.35, lw=1)
ax[0].plot([0, 1], [0, 1], "k:", lw=.8); ax[0].set_title("Cross-validation (GSE183795), 5 repeats")
p = probs["Logistic regression (L2)"]; f, t, _ = roc_curve(yte, p)
r = ext[ext.model == "Logistic regression (L2)"].iloc[0]
ax[1].plot(f, t, c=col2, lw=2); ax[1].plot([0, 1], [0, 1], "k:", lw=.8)
ax[1].set_title(f"External test (GSE28735)  AUC {r.auc:.2f} [{r.auc_ci_low:.2f}-{r.auc_ci_high:.2f}]")
for a in ax: a.set_xlabel("1 - specificity"); a.set_ylabel("Sensitivity")
plt.tight_layout(); plt.savefig("figures/fig3_roc.png"); plt.close()

fig, ax = plt.subplots(figsize=(3.8, 3.4))
cm = confusion_matrix(yte, (p >= .5).astype(int)); ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color="w" if cm[i, j] > cm.max() / 2 else "k")
ax.set_xticks([0, 1], ["non-tumour", "tumour"]); ax.set_yticks([0, 1], ["non-tumour", "tumour"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("GSE28735, logistic regression (L2)")
plt.tight_layout(); plt.savefig("figures/fig4_confusion_matrix_external.png"); plt.close()

d1 = tab.iloc[:, 0].sort_values(); top = pd.concat([d1.head(12), d1.tail(12)])
fig, ax = plt.subplots(figsize=(5, 6))
ax.barh(top.index, top.values, color=[col if v < 0 else col2 for v in top.values])
ax.set_xlabel("Mean difference, tumour minus non-tumour\n(z-score units, GSE183795)")
ax.set_title("Largest differences among the 200 genes\nselected for the final model")
plt.tight_layout(); plt.savefig("figures/fig5_top_genes.png"); plt.close()

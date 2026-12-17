"""Model comparison by repeated patient-grouped stratified cross-validation on GSE183795.

Tumour and adjacent tissue from the same patient never appear in different folds.
Feature selection (top-K genes by ANOVA F) happens inside each training fold.
"""
import numpy as np, pandas as pd, warnings
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, balanced_accuracy_score
warnings.filterwarnings("ignore")

K, N_SPLITS, N_REPEATS, SEED = 200, 5, 5, 42
X = pd.read_csv("data/processed/GSE183795_gene_expression.csv.gz", index_col=0)
ss = pd.read_csv("data/processed/GSE183795_samples.csv").set_index("gsm").loc[X.index]
y = ss["label"].values; groups = ss["patient"].values
X = (X - X.mean()) / X.std(ddof=0).replace(0, 1)          # per-gene z-score within the dataset

def models():
    sel = lambda: SelectKBest(f_classif, k=K)
    return {
        "Logistic regression (L2)": Pipeline([("s", sel()), ("m", LogisticRegression(C=0.05, max_iter=2000))]),
        "Logistic regression (L1)": Pipeline([("s", sel()), ("m", LogisticRegression(penalty="l1", solver="liblinear", C=0.1))]),
        "SVM (RBF)": Pipeline([("s", sel()), ("m", SVC(C=1.0, gamma="scale", probability=True, random_state=SEED))]),
        "Random forest": Pipeline([("s", sel()), ("m", RandomForestClassifier(n_estimators=500, n_jobs=2, random_state=SEED))]),
        "Gradient boosting": Pipeline([("s", sel()), ("m", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=SEED))]),
    }

rows, oof = [], {n: np.zeros((N_REPEATS, len(y))) for n in models()}
sel_count = {}
for rep in range(N_REPEATS):
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + rep)
    for fold, (tr, te) in enumerate(cv.split(X, y, groups)):
        for name, pipe in models().items():
            pipe.fit(X.iloc[tr], y[tr])
            p = pipe.predict_proba(X.iloc[te])[:, 1]
            oof[name][rep, te] = p
            pred = (p >= 0.5).astype(int)
            rows.append(dict(model=name, repeat=rep, fold=fold,
                             auc=roc_auc_score(y[te], p), accuracy=accuracy_score(y[te], pred),
                             balanced_accuracy=balanced_accuracy_score(y[te], pred), f1=f1_score(y[te], pred)))
            if name == "Logistic regression (L2)":
                for g in X.columns[pipe.named_steps["s"].get_support()]:
                    sel_count[g] = sel_count.get(g, 0) + 1
    print("repeat", rep + 1, "done", flush=True)

res = pd.DataFrame(rows)
res.to_csv("results/cv_fold_metrics.csv", index=False)
summ = res.groupby("model")[["auc", "accuracy", "balanced_accuracy", "f1"]].agg(["mean", "std"]).round(3)
summ.columns = ["_".join(c) for c in summ.columns]
summ = summ.sort_values("auc_mean", ascending=False)
summ.to_csv("results/cv_summary.csv")
print(summ.to_string())
np.savez_compressed("results/cv_oof_probabilities.npz", y=y, groups=groups, **{k.replace(" ", "_"): v for k, v in oof.items()})
pd.Series(sel_count).sort_values(ascending=False).rename("times_selected_of_25").to_csv("results/gene_selection_stability.csv")

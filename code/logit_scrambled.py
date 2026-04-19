"""Per-receptor AUC using scrambled-POM embedding."""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

DATA = "/workspace/track4/data2"

def cv_auc(X, y, seed=0):
    n_pos = int(y.sum()); n_neg = len(y) - n_pos
    if n_pos < 2 or n_neg < 2: return np.nan
    k = min(5, n_pos, n_neg)
    if k < 3: return np.nan
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    for tr, te in skf.split(X, y):
        m = LogisticRegression(C=1.0, penalty="l2", solver="liblinear",
                               max_iter=500, class_weight="balanced")
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    ok = ~np.isnan(oof)
    return float(roc_auc_score(y[ok], oof[ok]))

def main():
    R = np.load(os.path.join(DATA, "R_bin.npy"))
    receptors = pd.read_csv(os.path.join(DATA, "receptors.csv"))
    X = np.load(os.path.join(DATA, "X_pom_scrambled.npy")).astype(np.float32)
    rows = []
    for j in range(R.shape[1]):
        col = R[:, j]; mask = col != -1; y = col[mask]
        n_pos = int(y.sum()); n_neg = int((y==0).sum())
        if n_pos < 3 or n_neg < 10: continue
        try:
            a = cv_auc(X[mask], y.astype(int))
        except Exception: continue
        rows.append({
            "or_id": receptors.iloc[j]["or_id"],
            "gene_symbol": receptors.iloc[j]["gene_symbol"],
            "n_responders": n_pos,
            "auc_pom_scrambled": a,
        })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA, "per_receptor_auc_scrambled.csv"), index=False)
    print(f"Saved per_receptor_auc_scrambled.csv  n={len(out)}")
    print(f"Mean AUC (scrambled-POM): {out['auc_pom_scrambled'].mean():.4f}")
    # Comparison
    ref = pd.read_csv(os.path.join(DATA, "per_receptor_auc.csv"))
    m = out.merge(ref[["or_id","auc_morgan","auc_pom"]], on="or_id")
    print(f"Ref  Morgan mean AUC:  {m['auc_morgan'].mean():.4f}")
    try:
        dm = pd.read_csv(os.path.join(DATA, "per_receptor_auc_desc_morgan.csv"))
        m2 = m.merge(dm[["or_id","auc_desc_morgan"]], on="or_id")
        print(f"Ref  desc-Morgan:     {m2['auc_desc_morgan'].mean():.4f}")
    except Exception: pass
    print(f"Ref  POM:             {m['auc_pom'].mean():.4f}")

if __name__ == "__main__":
    main()

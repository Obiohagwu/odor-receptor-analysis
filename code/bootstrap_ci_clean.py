"""
Bootstrap 95% CIs on per-receptor AUC and coherence metrics.
Cleaner version for H200 / batch execution. Disables sklearn deprecation warnings.

Run: python bootstrap_ci_clean.py (takes ~15-25 min on a single CPU, faster on multi-core)
"""
import os, warnings
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

DATA = "/home/claude/track4/data2"  # adjust
N_BOOT = 200

def cv_auc(X, y, rng_seed):
    n_pos, n_neg = int(y.sum()), int((y==0).sum())
    if n_pos < 2 or n_neg < 2: return np.nan
    k = min(5, n_pos, n_neg)
    if k < 3: return np.nan
    try:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=rng_seed)
        oof = np.full(len(y), np.nan)
        for tr, te in skf.split(X, y):
            m = LogisticRegression(C=1.0, penalty="l2", solver="liblinear",
                                   max_iter=500, class_weight="balanced")
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        ok = ~np.isnan(oof)
        return roc_auc_score(y[ok], oof[ok])
    except Exception:
        return np.nan

def tanimoto(A, B):
    inter = A @ B.T
    a = A.sum(axis=1, keepdims=True); b = B.sum(axis=1, keepdims=True).T
    return inter / np.maximum(a + b - inter, 1)

def main():
    R = np.load(os.path.join(DATA, "R_bin.npy"))
    receptors = pd.read_csv(os.path.join(DATA, "receptors.csv"))
    X_morgan_raw = np.load(os.path.join(DATA, "X_morgan.npy")).astype(np.int8)
    X_morgan_n = X_morgan_raw.astype(np.float32)
    norms = np.linalg.norm(X_morgan_n, axis=1, keepdims=True); norms[norms==0]=1.0
    X_morgan_n = X_morgan_n / norms
    X_pca = np.load(os.path.join(DATA, "X_pca_morgan.npy"))
    X_pom = np.load(os.path.join(DATA, "X_pom.npy")).astype(np.float32)

    T_m = tanimoto(X_morgan_raw, X_morgan_raw); np.fill_diagonal(T_m, np.nan)
    bg_m = float(np.nanmean(T_m))
    T_p = X_pom @ X_pom.T; np.fill_diagonal(T_p, np.nan)
    bg_p = float(np.nanmean(T_p))

    rng = np.random.default_rng(0)
    records = []
    for j in range(R.shape[1]):
        col = R[:, j]; mask = col != -1
        y = col[mask]
        n_pos = int(y.sum()); n_neg = int((y==0).sum())
        if n_pos < 3 or n_neg < 10: continue
        oid = receptors.iloc[j]["or_id"]; gs = receptors.iloc[j]["gene_symbol"]
        idx = np.where(mask)[0]

        auc_b = {e: [] for e in ["morgan","pca_morgan","pom"]}
        for b in range(N_BOOT):
            r = rng.choice(len(idx), size=len(idx), replace=True)
            yb = y[r]
            if yb.sum() < 2 or (yb==0).sum() < 2: continue
            for emb, Xemb in [("morgan", X_morgan_n[idx][r]),
                              ("pca_morgan", X_pca[idx][r]),
                              ("pom", X_pom[idx][r])]:
                a = cv_auc(Xemb, yb, int(rng.integers(0, 1e9)))
                if not np.isnan(a): auc_b[emb].append(a)

        resp = idx[y == 1]
        sc_b, pc_b = [], []
        if len(resp) >= 2:
            for b in range(N_BOOT):
                sub = rng.choice(resp, size=len(resp), replace=True)
                if len(np.unique(sub)) < 2: continue
                m_sub = T_m[np.ix_(sub, sub)].copy(); np.fill_diagonal(m_sub, np.nan)
                p_sub = T_p[np.ix_(sub, sub)].copy(); np.fill_diagonal(p_sub, np.nan)
                sc_b.append(float(np.nanmean(m_sub)) - bg_m)
                pc_b.append(float(np.nanmean(p_sub)) - bg_p)

        row = {"or_id": oid, "gene_symbol": gs, "n_responders": n_pos}
        for emb in ["morgan","pca_morgan","pom"]:
            v = np.array(auc_b[emb])
            if len(v) > 10:
                row[f"auc_{emb}_lo"] = float(np.percentile(v, 2.5))
                row[f"auc_{emb}_hi"] = float(np.percentile(v, 97.5))
                row[f"auc_{emb}_mean"] = float(v.mean())
            else:
                row[f"auc_{emb}_lo"] = row[f"auc_{emb}_hi"] = row[f"auc_{emb}_mean"] = np.nan
        if len(sc_b) > 10:
            row["struct_coh_lo"]=float(np.percentile(sc_b,2.5))
            row["struct_coh_hi"]=float(np.percentile(sc_b,97.5))
            row["percept_coh_lo"]=float(np.percentile(pc_b,2.5))
            row["percept_coh_hi"]=float(np.percentile(pc_b,97.5))
        records.append(row)
        if len(records) % 10 == 0:
            print(f"{len(records)} ORs done")

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(DATA, "per_receptor_bootstrap_ci.csv"), index=False)
    print(f"\nSaved {len(df)} OR CIs to {DATA}/per_receptor_bootstrap_ci.csv")

if __name__ == "__main__":
    main()

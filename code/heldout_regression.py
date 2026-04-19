"""
Three-way molecule-split robustness check.

POM was trained on 111/187 Mainland molecules (pom_train), held 60/187 out for
validation during training (pom_test, influenced by hyperparameter selection
but no weight updates), and had never seen 16/187 (held_out).

Meaningful robustness test: does the perceptual-coherence mechanism still hold
when we restrict analysis to molecules NOT in POM's training weights-update set?
I.e., pom_test ∪ held_out = 76 molecules.

Rerun per-OR AUC and coherence regression on that subset and compare to full
analysis.
"""
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

DATA = "/home/claude/track4/data2"

def cv_auc(X, y, k_max=5):
    n_pos, n_neg = int(y.sum()), int((y==0).sum())
    if n_pos < 2 or n_neg < 2: return np.nan
    k = min(k_max, n_pos, n_neg)
    if k < 3: return np.nan
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    oof = np.full(len(y), np.nan)
    try:
        for tr, te in skf.split(X, y):
            m = LogisticRegression(C=1.0, penalty="l2", solver="liblinear",
                                   max_iter=500, class_weight="balanced")
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        ok = ~np.isnan(oof)
        return float(roc_auc_score(y[ok], oof[ok]))
    except Exception:
        return np.nan

def tanimoto_matrix(M):
    inter = M @ M.T
    a = M.sum(axis=1, keepdims=True); b = a.T
    return inter / np.maximum(a + b - inter, 1)

def analyze(subset_name, sub_idx, R, X_morgan_raw, X_morgan_n, X_pca, X_pom,
            receptors, min_resp=3, min_non=10):
    print(f"\n===== Subset: {subset_name} (n_molecules = {len(sub_idx)}) =====")
    R_s = R[sub_idx]
    # Morgan Tanimoto + POM cosine on subset for coherence
    M_sub = X_morgan_raw[sub_idx]
    T_m = tanimoto_matrix(M_sub); np.fill_diagonal(T_m, np.nan)
    T_p = X_pom[sub_idx] @ X_pom[sub_idx].T; np.fill_diagonal(T_p, np.nan)
    bg_m = float(np.nanmean(T_m))
    bg_p = float(np.nanmean(T_p))

    rows = []
    for j in range(R_s.shape[1]):
        col = R_s[:, j]; mask = col != -1
        y = col[mask]
        n_pos, n_neg = int(y.sum()), int((y==0).sum())
        if n_pos < min_resp or n_neg < min_non: continue
        row = {"or_id": receptors.iloc[j]["or_id"],
               "gene_symbol": receptors.iloc[j]["gene_symbol"],
               "n_tests": int(mask.sum()), "n_responders": n_pos}
        for nm, Xemb in [("morgan", X_morgan_n[sub_idx][mask]),
                         ("pca_morgan", X_pca[sub_idx][mask]),
                         ("pom", X_pom[sub_idx][mask])]:
            row[f"auc_{nm}"] = cv_auc(Xemb, y)
        # Coherence
        mol_i = np.where(mask)[0]
        resp = mol_i[y==1]
        if len(resp) >= 2:
            row["structural_coherence"] = float(np.nanmean(T_m[np.ix_(resp, resp)])) - bg_m
            row["perceptual_coherence"] = float(np.nanmean(T_p[np.ix_(resp, resp)])) - bg_p
        else:
            row["structural_coherence"] = np.nan
            row["perceptual_coherence"] = np.nan
        row["log_n_responders"] = np.log(n_pos)
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"ORs retained: {len(df)}")

    # AUC summary
    for emb in ["morgan", "pca_morgan", "pom"]:
        v = df[f"auc_{emb}"].dropna()
        print(f"  {emb}: mean={v.mean():.3f}, median={v.median():.3f}")

    # Regression
    print(f"\n  Regression (OLS, per embedding):")
    for emb in ["morgan", "pca_morgan", "pom"]:
        sub = df[["log_n_responders", "structural_coherence",
                  "perceptual_coherence", f"auc_{emb}"]].dropna()
        if len(sub) < 10: continue
        X = sm.add_constant(sub[["log_n_responders", "structural_coherence",
                                 "perceptual_coherence"]])
        fit = sm.OLS(sub[f"auc_{emb}"], X).fit()
        print(f"\n  --- {emb} (n={int(fit.nobs)}, R²={fit.rsquared:.3f}) ---")
        for name in ["log_n_responders", "structural_coherence", "perceptual_coherence"]:
            c = fit.params[name]; p = fit.pvalues[name]; se = fit.bse[name]
            sig = "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else ""
            print(f"    {name:30s} coef={c:+.4f}  SE={se:.4f}  p={p:.3g} {sig}")
    return df

def main():
    R = np.load(os.path.join(DATA, "R_bin.npy"))
    X_morgan_raw = np.load(os.path.join(DATA, "X_morgan.npy")).astype(np.int8)
    X_morgan = X_morgan_raw.astype(np.float32)
    norms = np.linalg.norm(X_morgan, axis=1, keepdims=True); norms[norms==0]=1.0
    X_morgan_n = X_morgan / norms
    X_pca = np.load(os.path.join(DATA, "X_pca_morgan.npy"))
    X_pom = np.load(os.path.join(DATA, "X_pom.npy")).astype(np.float32)
    receptors = pd.read_csv(os.path.join(DATA, "receptors.csv"))
    mols = pd.read_csv(os.path.join(DATA, "molecules_pom_split.csv"))

    # Three subsets
    all_idx = np.arange(len(mols))
    pom_train_idx = np.where(mols["pom_split"].values == "pom_train")[0]
    held_out_union = np.where(mols["pom_split"].values != "pom_train")[0]  # pom_test + held_out

    df_all = analyze("ALL (n=187, unchanged baseline)", all_idx, R, X_morgan_raw,
                     X_morgan_n, X_pca, X_pom, receptors)
    df_train = analyze("POM-TRAIN molecules only (POM's training data)",
                       pom_train_idx, R, X_morgan_raw, X_morgan_n, X_pca, X_pom, receptors)
    df_holdout = analyze("POM-UNSEEN molecules (pom_test ∪ held_out, n=76)",
                         held_out_union, R, X_morgan_raw, X_morgan_n, X_pca, X_pom, receptors)

    # Comparison table
    print(f"\n===== COMPARISON: Does the perceptual-coherence mechanism hold on held-out? =====")
    rows = []
    for name, d in [("all", df_all), ("pom_train_only", df_train),
                    ("pom_unseen", df_holdout)]:
        for emb in ["morgan", "pca_morgan", "pom"]:
            sub = d[["log_n_responders", "structural_coherence",
                     "perceptual_coherence", f"auc_{emb}"]].dropna()
            if len(sub) < 10:
                rows.append({"subset": name, "embedding": emb, "n": len(sub),
                             "r2": np.nan, "beta_struct": np.nan, "beta_percept": np.nan,
                             "p_struct": np.nan, "p_percept": np.nan})
                continue
            X = sm.add_constant(sub[["log_n_responders", "structural_coherence",
                                     "perceptual_coherence"]])
            fit = sm.OLS(sub[f"auc_{emb}"], X).fit()
            rows.append({
                "subset": name, "embedding": emb, "n": int(fit.nobs),
                "r2": fit.rsquared,
                "beta_struct": fit.params["structural_coherence"],
                "beta_percept": fit.params["perceptual_coherence"],
                "p_struct": fit.pvalues["structural_coherence"],
                "p_percept": fit.pvalues["perceptual_coherence"],
            })
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(os.path.join(DATA, "holdout_robustness_table.csv"), index=False)
    df_holdout.to_csv(os.path.join(DATA, "heldout_per_receptor.csv"), index=False)

if __name__ == "__main__":
    main()

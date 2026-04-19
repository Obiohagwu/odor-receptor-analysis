"""
Phase 2: per-receptor binary classifier (logistic regression with ridge penalty).
Per-OR ROC-AUC via stratified K-fold CV, with permutation null for significance.

Outputs:
  data2/per_receptor_auc.csv
  data2/per_receptor_auc_null.csv
"""
import os
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

DATA = "/home/claude/track4/data_mouse"
C_VALUE = 1.0  # fixed regularization; n=187 is small enough that CV for C adds noise
N_FOLDS = 5
N_NULL_SHUFFLES = 50
MIN_RESPONDERS = 3   # at least 3 responders for meaningful CV
MIN_NON = 10         # at least 10 non-responders
RNG = np.random.default_rng(42)

def cv_auc(X, y, rng_seed=0):
    """Stratified K-fold CV, ridge logistic regression (fixed C), out-of-fold AUC."""
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos < 2 or n_neg < 2:
        return np.nan
    k = min(N_FOLDS, n_pos, n_neg)
    if k < 3:
        return np.nan
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=rng_seed)
    oof_proba = np.full(len(y), np.nan)
    for tr, te in skf.split(X, y):
        try:
            model = LogisticRegression(
                C=C_VALUE, penalty="l2", solver="liblinear",
                max_iter=500, class_weight="balanced",
            )
            model.fit(X[tr], y[tr])
            oof_proba[te] = model.predict_proba(X[te])[:, 1]
        except Exception:
            return np.nan
    try:
        ok = ~np.isnan(oof_proba)
        return float(roc_auc_score(y[ok], oof_proba[ok]))
    except Exception:
        return np.nan

def main():
    t0 = time.time()
    R_bin = np.load(os.path.join(DATA, "R_bin.npy"))  # -1=NaN, 0, 1
    receptors = pd.read_csv(os.path.join(DATA, "receptors.csv"))
    X = {}
    X["morgan"] = np.load(os.path.join(DATA, "X_morgan.npy")).astype(np.float32)
    X["pca_morgan"] = np.load(os.path.join(DATA, "X_pca_morgan.npy"))
    pom_path = os.path.join(DATA, "X_pom.npy")
    if os.path.exists(pom_path):
        X["pom"] = np.load(pom_path).astype(np.float32)
        print(f"POM loaded: {X['pom'].shape}")
    else:
        print("POM not found at data2/X_pom.npy (Morgan + PCA-Morgan only)")
    print(f"R_bin: {R_bin.shape}")

    # L2 normalize Morgan for logistic regression
    M = X["morgan"].astype(np.float32)
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X["morgan"] = M / norms

    print("\nPer-receptor ROC-AUC via stratified 5-fold CV...")
    records = []
    n_ors = R_bin.shape[1]
    or_id_to_col = {}
    for j in range(n_ors):
        col = R_bin[:, j]
        mask = col != -1
        y = col[mask]
        n_pos = int(y.sum())
        n_neg = int((y == 0).sum())
        if n_pos < MIN_RESPONDERS or n_neg < MIN_NON:
            continue
        oid = receptors.iloc[j]["or_id"]
        or_id_to_col[oid] = j
        row = {
            "or_id": oid,
            "gene_symbol": receptors.iloc[j]["gene_symbol"],
            "n_tests": int(mask.sum()),
            "n_responders": n_pos,
            "responder_rate": n_pos / mask.sum(),
        }
        for emb, Xemb in X.items():
            row[f"auc_{emb}"] = cv_auc(Xemb[mask], y.astype(int))
        records.append(row)

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(DATA, "per_receptor_auc.csv"), index=False)
    print(f"  {len(df)} ORs analyzed in {time.time() - t0:.1f}s")

    print("\n=== AUC SUMMARY ===")
    for emb in X.keys():
        v = df[f"auc_{emb}"].dropna()
        print(f"{emb} (n={len(v)}): mean={v.mean():.3f}, median={v.median():.3f}, "
              f">0.7: {(v>0.7).sum()}, >0.8: {(v>0.8).sum()}, >0.9: {(v>0.9).sum()}")

    if "morgan" in X and "pca_morgan" in X:
        d = df["auc_morgan"] - df["auc_pca_morgan"]
        print(f"Morgan - PCA-Morgan AUC: mean={d.mean():+.4f}, median={d.median():+.4f}")
    if "pom" in X:
        for base in ["morgan", "pca_morgan"]:
            d = df[f"auc_pom"] - df[f"auc_{base}"]
            print(f"POM - {base} AUC: mean={d.mean():+.4f}, median={d.median():+.4f}, "
                  f"POM wins: {(d > 0).sum()}/{d.notna().sum()}")

    # Null distribution: shuffle y within each OR. 100 shuffles over the TOP-quartile
    # of ORs by n_responders (where CV stability is best).
    print(f"\nNull distribution ({N_NULL_SHUFFLES} shuffles over top-quartile ORs)...")
    t1 = time.time()
    top = df.nlargest(min(60, len(df) // 4 + 1), "n_responders")
    null_rows = []
    for s in range(N_NULL_SHUFFLES):
        perm_rng = np.random.default_rng(42 + s)
        for _, orow in top.iterrows():
            j = or_id_to_col[orow["or_id"]]
            col = R_bin[:, j]
            mask = col != -1
            y = col[mask].astype(int)
            y_sh = perm_rng.permutation(y)
            for emb, Xemb in X.items():
                auc = cv_auc(Xemb[mask], y_sh, rng_seed=s)
                if not np.isnan(auc):
                    null_rows.append({"shuffle": s, "or_id": orow["or_id"],
                                      "embedding": emb, "auc": auc})
    null_df = pd.DataFrame(null_rows)
    null_df.to_csv(os.path.join(DATA, "per_receptor_auc_null.csv"), index=False)
    print(f"  null computed in {time.time() - t1:.1f}s, n={len(null_df)}")

    print("\n=== NULL DISTRIBUTION ===")
    for emb in X.keys():
        v = null_df[null_df["embedding"] == emb]["auc"].values
        if len(v) == 0:
            continue
        print(f"{emb}: mean={v.mean():.3f}, 95th={np.percentile(v,95):.3f}, "
              f"99th={np.percentile(v,99):.3f}, max={v.max():.3f}")

    # FDR correction
    from scipy.stats import false_discovery_control
    print("\n=== FDR-corrected significance ===")
    for emb in X.keys():
        obs = df[f"auc_{emb}"].dropna()
        null_vals = null_df[null_df["embedding"] == emb]["auc"].values
        if len(null_vals) == 0 or len(obs) == 0:
            continue
        pvals = np.array([(null_vals >= v).mean() for v in obs])
        qvals = false_discovery_control(pvals, method="bh")
        df_sub = df.dropna(subset=[f"auc_{emb}"]).copy()
        df_sub[f"p_{emb}"] = pvals
        df_sub[f"q_{emb}"] = qvals
        sig05 = df_sub[df_sub[f"q_{emb}"] < 0.05]
        sig10 = df_sub[df_sub[f"q_{emb}"] < 0.10]
        print(f"{emb}: q<0.05: {len(sig05)}, q<0.10: {len(sig10)}")
        if len(sig05):
            print(sig05.nlargest(10, f"auc_{emb}")[
                ["gene_symbol", "n_responders", "n_tests", f"auc_{emb}", f"q_{emb}"]
            ].to_string(index=False))

    print(f"\nTotal: {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()

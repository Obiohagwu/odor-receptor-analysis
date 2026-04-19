"""
Robustness check: does the paper's central finding survive when we exclude
molecules POM was trained on?

POM was pretrained on GoodScents-Leffingwell. For each Mainland molecule, check
if it's in GS-LF by matching InChIKey (derived from GS-LF's IsomericSMILES).
Retain only the held-out-from-POM subset, rerun the full pipeline:
  - per-receptor AUC
  - coherence features
  - regression

Report whether POM still beats baselines and whether perceptual_coherence
still dominates structural_coherence in the POM regression.
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from rdkit import Chem
import statsmodels.api as sm
from scipy.stats import false_discovery_control, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

DATA = "/home/claude/track4/data2"
GSLF = "/home/claude/track4/pommix/pom-mix/datasets/gs-lf/gs-lf_combined.csv"

def inchikey_from_smiles(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(mol) if mol else None
    except Exception:
        return None

def main():
    print("Loading GS-LF training set...")
    gslf = pd.read_csv(GSLF)
    gslf["inchikey"] = gslf["IsomericSMILES"].apply(inchikey_from_smiles)
    gslf_inchikeys = set(gslf["inchikey"].dropna())
    # Also try connectivity-only match (InChIKey first block) for stereo-insensitive comparison
    gslf_firstblocks = set(ik.split("-")[0] for ik in gslf_inchikeys if isinstance(ik, str))
    print(f"  GS-LF unique InChIKeys: {len(gslf_inchikeys)}")

    mols = pd.read_csv(os.path.join(DATA, "molecules.csv"))
    mols["in_gslf_exact"] = mols["inchikey"].isin(gslf_inchikeys)
    mols["in_gslf_conn"] = mols["inchikey"].apply(
        lambda ik: ik.split("-")[0] in gslf_firstblocks if isinstance(ik, str) else False
    )
    print(f"  Mainland molecules: {len(mols)}")
    print(f"  Matched by exact InChIKey: {mols['in_gslf_exact'].sum()}")
    print(f"  Matched by connectivity (first block): {mols['in_gslf_conn'].sum()}")
    print(f"  Held-out (connectivity mismatch): {(~mols['in_gslf_conn']).sum()}")

    held_out_idx = np.where(~mols["in_gslf_conn"].values)[0]
    print(f"\nRunning robustness check with {len(held_out_idx)} held-out molecules...")
    print(f"Some held-out examples:")
    for i in held_out_idx[:10]:
        print(f"  {mols.iloc[i]['name']}  ({mols.iloc[i]['inchikey']})")

    # Load features and matrix
    R = np.load(os.path.join(DATA, "R_bin.npy"))
    X_morgan = np.load(os.path.join(DATA, "X_morgan.npy")).astype(np.float32)
    norms = np.linalg.norm(X_morgan, axis=1, keepdims=True); norms[norms==0]=1.0
    X_morgan = X_morgan / norms
    X_pca = np.load(os.path.join(DATA, "X_pca_morgan.npy"))
    X_pom = np.load(os.path.join(DATA, "X_pom.npy")).astype(np.float32)

    # Sub-matrix with held-out molecules only
    R_ho = R[held_out_idx]
    X_m_ho = X_morgan[held_out_idx]
    X_p_ho = X_pca[held_out_idx]
    X_pom_ho = X_pom[held_out_idx]

    receptors = pd.read_csv(os.path.join(DATA, "receptors.csv"))

    # Re-filter ORs on held-out subset
    MIN_RESP, MIN_NON = 3, 10
    records = []
    or_col_idx = {}
    for j in range(R_ho.shape[1]):
        col = R_ho[:, j]
        mask = col != -1
        y = col[mask]
        n_pos = int(y.sum()); n_neg = int((y==0).sum())
        if n_pos < MIN_RESP or n_neg < MIN_NON:
            continue
        oid = receptors.iloc[j]["or_id"]
        gs = receptors.iloc[j]["gene_symbol"]
        or_col_idx[oid] = j

        row = {"or_id": oid, "gene_symbol": gs,
               "n_tests": int(mask.sum()), "n_responders": n_pos}
        for emb_name, Xemb in [("morgan", X_m_ho), ("pca_morgan", X_p_ho), ("pom", X_pom_ho)]:
            k = min(5, n_pos, n_neg)
            if k < 3:
                row[f"auc_{emb_name}"] = np.nan
                continue
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
            oof = np.full(len(y), np.nan)
            try:
                for tr, te in skf.split(Xemb[mask], y):
                    m = LogisticRegression(C=1.0, penalty="l2", solver="liblinear",
                                           max_iter=500, class_weight="balanced")
                    m.fit(Xemb[mask][tr], y[tr])
                    oof[te] = m.predict_proba(Xemb[mask][te])[:, 1]
                ok = ~np.isnan(oof)
                row[f"auc_{emb_name}"] = roc_auc_score(y[ok], oof[ok])
            except Exception:
                row[f"auc_{emb_name}"] = np.nan
        records.append(row)

    df = pd.DataFrame(records)
    print(f"\n{len(df)} ORs retained after held-out filtering")
    print(f"\n=== Held-out AUC summary ===")
    for emb in ["morgan", "pca_morgan", "pom"]:
        v = df[f"auc_{emb}"].dropna()
        print(f"{emb}: mean={v.mean():.3f}, median={v.median():.3f}, "
              f">0.7: {(v>0.7).sum()}, >0.8: {(v>0.8).sum()}, >0.9: {(v>0.9).sum()}")

    pom_beats_morgan = (df["auc_pom"] > df["auc_morgan"]).sum()
    total_pair = df[["auc_pom","auc_morgan"]].dropna().shape[0]
    print(f"\nPOM > Morgan: {pom_beats_morgan}/{total_pair}")
    print(f"Mean ΔAUC (POM − Morgan): {(df['auc_pom']-df['auc_morgan']).mean():+.4f}")
    print(f"Mean ΔAUC (POM − PCA-Morgan): {(df['auc_pom']-df['auc_pca_morgan']).mean():+.4f}")

    # Recompute coherence on held-out subset
    print("\n=== Held-out coherence regression ===")
    # Tanimoto on held-out Morgan
    M = np.load(os.path.join(DATA, "X_morgan.npy")).astype(np.int8)[held_out_idx]
    inter = M @ M.T
    a = M.sum(axis=1, keepdims=True); b = a.T
    T_m = inter / np.maximum(a + b - inter, 1)
    np.fill_diagonal(T_m, np.nan)
    T_p = X_pom_ho @ X_pom_ho.T
    np.fill_diagonal(T_p, np.nan)
    bg_m = float(np.nanmean(T_m))
    bg_p = float(np.nanmean(T_p))

    feat_rows = []
    for oid, j in or_col_idx.items():
        col = R_ho[:, j]
        mask = col != -1
        y = col[mask]
        mol_i = np.where(mask)[0]
        resp = mol_i[y == 1]
        if len(resp) < 2:
            feat_rows.append({"or_id": oid, "structural_coherence": np.nan,
                              "perceptual_coherence": np.nan})
            continue
        sc = float(np.nanmean(T_m[np.ix_(resp, resp)])) - bg_m
        pc = float(np.nanmean(T_p[np.ix_(resp, resp)])) - bg_p
        feat_rows.append({"or_id": oid, "structural_coherence": sc,
                          "perceptual_coherence": pc})
    feat_df = pd.DataFrame(feat_rows)
    df = df.merge(feat_df, on="or_id")
    df["log_n_responders"] = np.log(df["n_responders"])

    for emb in ["morgan", "pca_morgan", "pom"]:
        sub = df[["log_n_responders", "structural_coherence",
                  "perceptual_coherence", f"auc_{emb}"]].dropna()
        X = sm.add_constant(sub[["log_n_responders", "structural_coherence",
                                 "perceptual_coherence"]])
        fit = sm.OLS(sub[f"auc_{emb}"], X).fit()
        print(f"\n--- {emb} (n={int(fit.nobs)}, R²={fit.rsquared:.3f}) ---")
        for name in ["log_n_responders", "structural_coherence", "perceptual_coherence"]:
            c = fit.params[name]; p = fit.pvalues[name]; se = fit.bse[name]
            sig = "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else ""
            print(f"  {name:30s} coef={c:+.4f}  SE={se:.4f}  p={p:.3g} {sig}")

    # Save held-out results
    df.to_csv(os.path.join(DATA, "heldout_per_receptor.csv"), index=False)
    mols.to_csv(os.path.join(DATA, "molecules_gslf_flagged.csv"), index=False)
    print(f"\nSaved {DATA}/heldout_per_receptor.csv and molecules_gslf_flagged.csv")

if __name__ == "__main__":
    main()

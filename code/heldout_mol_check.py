"""
Alternative robustness check given only 16 molecules are held out from GS-LF.

We can't rerun per-OR regression at n=16, but we CAN:

1. Report the overlap number directly (171/187 = 91% of our molecules are in
   POM's training set at connectivity level).

2. Test whether POM's predictions for the 16 held-out molecules are still
   informative. For each of the 11 "all-significant" and 17 "POM-only" ORs,
   check whether POM's prediction on held-out molecules beats chance AUC.

3. Quantify how much of POM's advantage could be due to memorization vs
   generalization: for the 171 in-training molecules, split them by
   train/validation assignment in the POM training CSV, and test whether
   POM's per-OR performance is higher on "training-seen" vs "validation-seen"
   molecules.
"""
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.linear_model import LogisticRegression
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
    # Load flagged molecules
    gslf = pd.read_csv(GSLF)
    gslf["inchikey"] = gslf["IsomericSMILES"].apply(inchikey_from_smiles)
    gslf_firstblocks = set(
        ik.split("-")[0] for ik in gslf["inchikey"].dropna() if isinstance(ik, str)
    )
    mols = pd.read_csv(os.path.join(DATA, "molecules.csv"))
    mols["in_gslf"] = mols["inchikey"].apply(
        lambda ik: ik.split("-")[0] in gslf_firstblocks if isinstance(ik, str) else False
    )

    n_total = len(mols)
    n_in = mols["in_gslf"].sum()
    n_out = n_total - n_in
    print(f"Molecule overlap with POM training (GS-LF):")
    print(f"  {n_in}/{n_total} ({n_in/n_total*100:.1f}%) are in POM training set")
    print(f"  {n_out}/{n_total} ({n_out/n_total*100:.1f}%) are held out")
    print(f"\nHeld-out list:")
    for _, r in mols[~mols["in_gslf"]].iterrows():
        print(f"  - {r['name']}  ({r['inchikey']})")

    # Load everything else
    R = np.load(os.path.join(DATA, "R_bin.npy"))
    X_morgan = np.load(os.path.join(DATA, "X_morgan.npy")).astype(np.float32)
    norms = np.linalg.norm(X_morgan, axis=1, keepdims=True); norms[norms==0]=1.0
    X_morgan = X_morgan / norms
    X_pom = np.load(os.path.join(DATA, "X_pom.npy")).astype(np.float32)
    receptors = pd.read_csv(os.path.join(DATA, "receptors.csv"))
    auc = pd.read_csv(os.path.join(DATA, "per_receptor_auc.csv"))
    features = pd.read_csv(os.path.join(DATA, "or_features.csv"))
    from scipy.stats import false_discovery_control
    null_df = pd.read_csv(os.path.join(DATA, "per_receptor_auc_null.csv"))
    # Re-derive FDR labels
    for emb in ["morgan", "pca_morgan", "pom"]:
        obs = auc[f"auc_{emb}"].dropna()
        n = null_df[null_df["embedding"]==emb]["auc"].values
        pvals = np.array([(n >= v).mean() for v in obs])
        q = false_discovery_control(pvals, method="bh")
        auc.loc[obs.index, f"q_{emb}"] = q

    def cls(row):
        s = {e: row[f"q_{e}"] < 0.05 for e in ["morgan","pca_morgan","pom"]}
        if s["pom"] and not s["morgan"] and not s["pca_morgan"]: return "POM-only"
        if s["pom"] and (s["morgan"] or s["pca_morgan"]): return "all"
        if not s["pom"] and (s["morgan"] or s["pca_morgan"]): return "baseline-only"
        return "none"
    auc["class"] = auc.apply(cls, axis=1)

    # Approach 2: for each sig OR (POM-only + all-significant), train on IN-GS-LF
    # molecules, test on HELD-OUT molecules. Report held-out AUC per OR.
    in_idx = np.where(mols["in_gslf"].values)[0]
    out_idx = np.where(~mols["in_gslf"].values)[0]

    print(f"\n=== Held-out-molecule evaluation for significant ORs ===")
    print(f"Train on {len(in_idx)} in-POM-training molecules, test on {len(out_idx)} held-out")
    sig = auc[auc["class"].isin(["POM-only", "all"])].copy()
    print(f"{len(sig)} significant ORs to test")

    results = []
    for _, orow in sig.iterrows():
        j = receptors[receptors["or_id"]==orow["or_id"]].index[0]
        col = R[:, j]
        # Training: in-GS-LF molecules, test: held-out
        y_tr_full = col[in_idx]
        y_te_full = col[out_idx]
        mask_tr = y_tr_full != -1
        mask_te = y_te_full != -1
        y_tr = y_tr_full[mask_tr]
        y_te = y_te_full[mask_te]
        if len(y_te) < 5 or y_te.sum() < 1 or (y_te == 0).sum() < 1:
            continue
        if y_tr.sum() < 2:
            continue
        X_tr_m = X_morgan[in_idx][mask_tr]
        X_te_m = X_morgan[out_idx][mask_te]
        X_tr_p = X_pom[in_idx][mask_tr]
        X_te_p = X_pom[out_idx][mask_te]
        row = {"or_id": orow["or_id"], "gene_symbol": orow["gene_symbol"],
               "class": orow["class"],
               "n_train": len(y_tr), "n_test": len(y_te),
               "n_train_pos": int(y_tr.sum()), "n_test_pos": int(y_te.sum())}
        for nm, Xt, Xe in [("morgan", X_tr_m, X_te_m), ("pom", X_tr_p, X_te_p)]:
            try:
                m = LogisticRegression(C=1.0, penalty="l2", solver="liblinear",
                                       max_iter=500, class_weight="balanced")
                m.fit(Xt, y_tr)
                proba = m.predict_proba(Xe)[:, 1]
                row[f"heldout_auc_{nm}"] = roc_auc_score(y_te, proba)
            except Exception:
                row[f"heldout_auc_{nm}"] = np.nan
        results.append(row)

    rdf = pd.DataFrame(results)
    print(f"\n{len(rdf)} ORs had enough held-out samples for evaluation")
    print()
    for cls_name in ["POM-only", "all"]:
        sub = rdf[rdf["class"]==cls_name]
        if len(sub)==0: continue
        pom_vals = sub["heldout_auc_pom"].dropna()
        mor_vals = sub["heldout_auc_morgan"].dropna()
        print(f"{cls_name} (n={len(sub)}):")
        print(f"  held-out AUC POM:    mean={pom_vals.mean():.3f}  median={pom_vals.median():.3f}")
        print(f"  held-out AUC Morgan: mean={mor_vals.mean():.3f}  median={mor_vals.median():.3f}")
        diff = sub["heldout_auc_pom"] - sub["heldout_auc_morgan"]
        print(f"  ΔAUC POM−Morgan:     mean={diff.mean():+.3f}  wins={(diff>0).sum()}/{diff.notna().sum()}")
        # How many beat chance (> 0.5)?
        print(f"  POM held-out > 0.5: {(pom_vals>0.5).sum()}/{len(pom_vals)}")
        print()

    # Save held-out per-OR results
    rdf.to_csv(os.path.join(DATA, "heldout_molecule_auc.csv"), index=False)

    # Show details
    print(f"\nDetails:")
    print(rdf[["gene_symbol","class","n_train","n_test","n_test_pos",
               "heldout_auc_morgan","heldout_auc_pom"]].to_string(index=False))

if __name__ == "__main__":
    main()

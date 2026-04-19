"""
CONTROL EXPERIMENT 1: descriptor-supervised Morgan embedding.

Tests Reviewer's objection: is POM's advantage "descriptor supervision" rather
than "MPNN architecture"?

Approach:
  1. Train a small MLP (Morgan-2048 -> hidden -> 138 descriptor logits) on GS-LF.
  2. Use the penultimate hidden layer (dim = 196 to match POM) as an embedding.
  3. Apply this embedding to our 187 Mainland molecules.
  4. Rerun per-receptor AUC + coherence regression.

If "descriptor-supervised Morgan" matches POM's per-receptor performance,
the advantage is descriptor supervision (not MPNN architecture).
If POM still wins, architecture matters.
"""
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm

DATA = "/home/claude/track4/data2"
GSLF = "/home/claude/track4/pommix/pom-mix/datasets/gs-lf/gs-lf_combined.csv"
HIDDEN = 196  # match POM output dim
torch.manual_seed(0)
np.random.seed(0)

def morgan_bits(smi, n_bits=2048, radius=2):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    fp = AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=n_bits)
    arr = np.zeros(n_bits, dtype=np.float32)
    from rdkit.DataStructs import ConvertToNumpyArray
    ConvertToNumpyArray(fp, arr)
    return arr

def main():
    print("Loading GS-LF...")
    gslf = pd.read_csv(GSLF)
    descriptor_cols = [c for c in gslf.columns if c not in ("IsomericSMILES","descriptors")]
    print(f"  n={len(gslf)}, descriptors={len(descriptor_cols)}")

    # Compute Morgan for every GS-LF molecule
    print("Computing Morgan fingerprints for GS-LF...")
    X_rows = []
    Y_rows = []
    kept = []
    for i, row in gslf.iterrows():
        m = morgan_bits(row["IsomericSMILES"])
        if m is None:
            continue
        X_rows.append(m)
        Y_rows.append(row[descriptor_cols].values.astype(np.float32))
        kept.append(i)
    X = np.array(X_rows); Y = np.array(Y_rows)
    print(f"  Morgan shape: {X.shape}, Y shape: {Y.shape}")

    # Use the same split as POM: load the .npz
    split_path = "/home/claude/track4/pommix/pom-mix/scripts/pom/gs-lf_models/gs-lf_0.2.npz"
    split = np.load(split_path, allow_pickle=True)
    # The indices are into the original gslf, but some rows had invalid SMILES.
    # Map original index -> kept index
    orig_to_kept = {orig: pos for pos, orig in enumerate(kept)}
    train_orig = split["train_ind"].flatten()
    test_orig = split["test_ind"].flatten()
    train_idx = np.array([orig_to_kept[i] for i in train_orig if i in orig_to_kept])
    test_idx = np.array([orig_to_kept[i] for i in test_orig if i in orig_to_kept])
    print(f"  Train: {len(train_idx)}, test: {len(test_idx)}")

    X_tr, Y_tr = torch.from_numpy(X[train_idx]), torch.from_numpy(Y[train_idx])
    X_te, Y_te = torch.from_numpy(X[test_idx]), torch.from_numpy(Y[test_idx])

    # Small MLP, descriptor-supervised
    model = nn.Sequential(
        nn.Linear(2048, 512), nn.GELU(), nn.Dropout(0.2),
        nn.Linear(512, HIDDEN), nn.GELU(), nn.Dropout(0.2),
        nn.Linear(HIDDEN, Y.shape[1]),
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    # Train
    print("Training descriptor-supervised Morgan MLP...")
    BS = 128
    EPOCHS = 30
    best_val = 1e9
    best_state = None
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(X_tr))
        total = 0.0
        for i in range(0, len(X_tr), BS):
            idx = perm[i:i+BS]
            opt.zero_grad()
            logits = model(X_tr[idx])
            loss = loss_fn(logits, Y_tr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_te), Y_te).item()
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch % 5 == 0:
            print(f"  epoch {epoch}: train={total/len(X_tr):.4f}, val={val_loss:.4f}")
    model.load_state_dict(best_state)
    print(f"  best val loss: {best_val:.4f}")

    # Extract penultimate (HIDDEN-dim) embeddings for our 187 Mainland molecules
    print("Extracting embeddings for Mainland 187...")
    mols = pd.read_csv(os.path.join(DATA, "molecules.csv"))
    X_mainland = []
    for _, r in mols.iterrows():
        m = morgan_bits(r["smiles"])
        if m is None:
            raise RuntimeError(f"Bad SMILES: {r['name']}")
        X_mainland.append(m)
    X_mainland = torch.from_numpy(np.array(X_mainland))

    # Penultimate = second-to-last Linear's output
    penult = nn.Sequential(*list(model.children())[:-1])
    model.eval()
    with torch.no_grad():
        emb = penult(X_mainland).numpy()
    # L2 normalize
    norms = np.linalg.norm(emb, axis=1, keepdims=True); norms[norms==0]=1.0
    emb = emb / norms
    np.save(os.path.join(DATA, "X_desc_morgan.npy"), emb.astype(np.float32))
    print(f"  Embedding shape: {emb.shape}")
    print(f"  Saved {DATA}/X_desc_morgan.npy")

    # Now rerun per-receptor AUC with this new embedding
    print("\nPer-receptor CV AUC with descriptor-supervised Morgan...")
    R = np.load(os.path.join(DATA, "R_bin.npy"))
    receptors = pd.read_csv(os.path.join(DATA, "receptors.csv"))
    results = []
    for j in range(R.shape[1]):
        col = R[:, j]; mask = col != -1
        y = col[mask]
        n_pos, n_neg = int(y.sum()), int((y==0).sum())
        if n_pos < 3 or n_neg < 10: continue
        k = min(5, n_pos, n_neg)
        if k < 3: continue
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
        oof = np.full(len(y), np.nan)
        try:
            for tr, te in skf.split(emb[mask], y):
                clf = LogisticRegression(C=1.0, penalty="l2", solver="liblinear",
                                         max_iter=500, class_weight="balanced")
                clf.fit(emb[mask][tr], y[tr])
                oof[te] = clf.predict_proba(emb[mask][te])[:, 1]
            ok = ~np.isnan(oof)
            results.append({
                "or_id": receptors.iloc[j]["or_id"],
                "gene_symbol": receptors.iloc[j]["gene_symbol"],
                "n_responders": n_pos,
                "auc_desc_morgan": roc_auc_score(y[ok], oof[ok]),
            })
        except Exception:
            continue
    rdf = pd.DataFrame(results)
    rdf.to_csv(os.path.join(DATA, "per_receptor_auc_desc_morgan.csv"), index=False)
    print(f"  {len(rdf)} ORs")

    # Compare
    baseline = pd.read_csv(os.path.join(DATA, "per_receptor_auc.csv"))
    merged = baseline.merge(rdf[["or_id","auc_desc_morgan"]], on="or_id")
    print()
    print("=== SUMMARY: descriptor-supervised Morgan vs POM ===")
    print(f"Mean AUC:")
    print(f"  morgan:           {merged['auc_morgan'].mean():.4f}")
    print(f"  pca_morgan:       {merged['auc_pca_morgan'].mean():.4f}")
    print(f"  desc_morgan:      {merged['auc_desc_morgan'].mean():.4f}  <-- CONTROL")
    print(f"  pom:              {merged['auc_pom'].mean():.4f}")
    for col in ["auc_desc_morgan","auc_pom"]:
        v = merged[col]
        p_wins = (v > merged["auc_morgan"]).sum()
        print(f"  {col} > raw-morgan: {p_wins}/{len(merged)}")
    print(f"\nPOM > desc_morgan: {(merged['auc_pom']>merged['auc_desc_morgan']).sum()}/{len(merged)}")
    print(f"Mean delta (POM - desc_morgan): {(merged['auc_pom']-merged['auc_desc_morgan']).mean():+.4f}")

    # Repeat coherence regression with desc_morgan
    print("\n=== Coherence regression with desc_morgan ===")
    feats = pd.read_csv(os.path.join(DATA, "or_features.csv"))
    ann = pd.read_csv(os.path.join(DATA, "analysis_with_class.csv"))
    df = rdf.merge(feats, on=["or_id","gene_symbol"], suffixes=("","_f"))
    df = df.merge(ann[["or_id","is_class_I"]], on="or_id")
    df["log_n_responders"] = np.log(df["n_responders"])

    # Also compute coherence in desc_morgan space
    T_dm = emb @ emb.T
    np.fill_diagonal(T_dm, np.nan)
    bg_dm = np.nanmean(T_dm)
    desc_coh_rows = []
    for j in range(R.shape[1]):
        col = R[:, j]; mask = col != -1
        y = col[mask]
        if y.sum() < 3 or (y==0).sum() < 10: continue
        mol_i = np.where(mask)[0]
        resp = mol_i[y == 1]
        if len(resp) < 2:
            c = np.nan
        else:
            c = float(np.nanmean(T_dm[np.ix_(resp, resp)])) - bg_dm
        desc_coh_rows.append({"or_id": receptors.iloc[j]["or_id"],
                              "desc_coherence": c})
    dcdf = pd.DataFrame(desc_coh_rows)
    df = df.merge(dcdf, on="or_id")

    # Full regression: log_n + struct + percept + ClassI (base) + desc_coherence (interaction test)
    X_cols = ["log_n_responders", "structural_coherence",
              "perceptual_coherence", "is_class_I"]
    sub = df[X_cols + ["auc_desc_morgan"]].dropna()
    fit = sm.OLS(sub["auc_desc_morgan"], sm.add_constant(sub[X_cols])).fit()
    print(f"desc_morgan regression: R^2 = {fit.rsquared:.4f}")
    for name in fit.params.index:
        c = fit.params[name]; p = fit.pvalues[name]
        sig = "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else ""
        print(f"  {name:25s} {c:+.4f}  p={p:.3g} {sig}")

if __name__ == "__main__":
    main()

"""
Run the full per-receptor AUC + coherence pipeline on single-source panels:
  - Mainland-only human (49 mol, 86 analysis ORs)
  - Jones-only mouse   (148 mol, 13 analysis ORs)

Then compare mean AUC and coherence patterns. If the gap persists with both
using methodologically-homogeneous source data, it's species biology.
"""
import os, sys, warnings, glob
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/track4/pommix/pom-mix/src")
import numpy as np
import pandas as pd
import torch
import json
from pathlib import Path
from ml_collections import ConfigDict
import pom.data, pom.gnn.graphnets
from dataloader.representations import graph_utils
from torch_geometric.loader import DataLoader as pygdl
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.DataStructs import ConvertToNumpyArray
import urllib.request

OUT = "/home/claude/track4/data_single_source"
POM_ROOT = Path("/home/claude/track4/pommix/pom-mix")
POM_CKPT = POM_ROOT / "scripts/pom/gs-lf_models/pretrained_pom"

def morgan(smi, nbits=2048, r=2):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    fp = AllChem.GetMorganFingerprintAsBitVect(m, r, nBits=nbits)
    arr = np.zeros(nbits, dtype=np.int8)
    ConvertToNumpyArray(fp, arr)
    return arr

def get_smiles_from_pool(inchikeys, pool_mols):
    """Try to resolve from existing pool first, then PubChem."""
    pool_map = dict(zip(pool_mols["inchikey"], pool_mols["smiles"]))
    smiles = []
    for ik in inchikeys:
        if ik in pool_map and pd.notna(pool_map[ik]):
            smiles.append(pool_map[ik])
        else:
            # PubChem
            smi = None
            for prop in ["CanonicalSMILES", "ConnectivitySMILES", "IsomericSMILES"]:
                try:
                    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{ik}/property/{prop}/JSON"
                    r = urllib.request.urlopen(url, timeout=10).read()
                    d = json.loads(r)
                    s = d["PropertyTable"]["Properties"][0].get(prop)
                    if s:
                        smi = s
                        break
                except Exception:
                    continue
            smiles.append(smi)
    return smiles

def embed_pom(smiles_list):
    hp = ConfigDict(json.load(open(POM_CKPT / "hparams.json")))
    embedder = pom.gnn.graphnets.GraphNets(
        node_dim=graph_utils.NODE_DIM, edge_dim=graph_utils.EDGE_DIM, **hp,
    )
    embedder.load_state_dict(torch.load(POM_CKPT / "gnn_embedder.pt", map_location="cpu"))
    embedder.eval()
    graphs = []
    for s in smiles_list:
        if s is None:
            graphs.append(None); continue
        try:
            graphs.append(graph_utils.from_smiles(s))
        except Exception:
            graphs.append(None)
    valid = [i for i, g in enumerate(graphs) if g is not None]
    ds = pom.data.GraphDataset([graphs[i] for i in valid], [0.0] * len(valid))
    loader = pygdl(ds, batch_size=len(ds), shuffle=False)
    x, _ = next(iter(loader))
    with torch.no_grad():
        emb = embedder.forward(x).cpu().numpy()
    d = emb.shape[1]
    X = np.zeros((len(smiles_list), d), dtype=np.float32)
    for k, i in enumerate(valid):
        X[i] = emb[k]
    # L2 normalize
    norms = np.linalg.norm(X, axis=1, keepdims=True); norms[norms == 0] = 1.0
    return X / norms

def run_per_receptor_auc(R, X_dict, receptors):
    rows = []
    for j in range(R.shape[1]):
        col = R[:, j]; mask = col != -1
        y = col[mask]
        n_pos = int(y.sum()); n_neg = int((y == 0).sum())
        if n_pos < 3 or n_neg < 10: continue
        row = {"or_id": receptors.iloc[j]["or_id"],
               "gene_symbol": receptors.iloc[j]["gene_symbol"],
               "n_responders": n_pos, "n_tests": int(mask.sum())}
        k = min(5, n_pos, n_neg)
        if k < 3:
            row.update({f"auc_{e}": np.nan for e in X_dict})
        else:
            for emb, X in X_dict.items():
                try:
                    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
                    oof = np.full(len(y), np.nan)
                    Xm = X[mask]
                    for tr, te in skf.split(Xm, y):
                        clf = LogisticRegression(C=1.0, penalty="l2", solver="liblinear",
                                                 max_iter=500, class_weight="balanced")
                        clf.fit(Xm[tr], y[tr])
                        oof[te] = clf.predict_proba(Xm[te])[:, 1]
                    ok = ~np.isnan(oof)
                    row[f"auc_{emb}"] = roc_auc_score(y[ok], oof[ok])
                except Exception:
                    row[f"auc_{emb}"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)

def coherence(X, R, bg_struct, bg_percept=None, T_morgan=None, T_pom=None):
    """Compute per-OR coherence in one embedding space."""
    rows = []
    for j in range(R.shape[1]):
        col = R[:, j]; mask = col != -1
        y = col[mask]
        mol_i = np.where(mask)[0]
        resp = mol_i[y == 1]
        if len(resp) < 2:
            rows.append({"or_idx": j, "struct": np.nan, "percept": np.nan})
            continue
        if T_morgan is not None:
            sub_m = T_morgan[np.ix_(resp, resp)].copy()
            np.fill_diagonal(sub_m, np.nan)
            sc = float(np.nanmean(sub_m)) - bg_struct
        else:
            sc = np.nan
        if T_pom is not None:
            sub_p = T_pom[np.ix_(resp, resp)].copy()
            np.fill_diagonal(sub_p, np.nan)
            pc = float(np.nanmean(sub_p)) - bg_percept
        else:
            pc = np.nan
        rows.append({"or_idx": j, "struct": sc, "percept": pc})
    return pd.DataFrame(rows)

def main():
    # Process each panel
    for panel_name, pool_path in [
        ("mainland_only", "/home/claude/track4/data2/molecules.csv"),
        ("jones_only", None),
    ]:
        d = f"{OUT}/{panel_name}"
        mols = pd.read_csv(f"{d}/molecules.csv")
        print(f"\n=== {panel_name}: {len(mols)} molecules ===")

        # Resolve SMILES
        if pool_path and os.path.exists(pool_path):
            pool = pd.read_csv(pool_path)
            smiles = get_smiles_from_pool(mols["inchikey"].tolist(), pool)
        else:
            smiles = get_smiles_from_pool(mols["inchikey"].tolist(), pd.DataFrame({"inchikey":[],"smiles":[]}))
        n_resolved = sum(s is not None for s in smiles)
        print(f"  SMILES resolved: {n_resolved}/{len(smiles)}")
        mols["smiles"] = smiles
        mols.to_csv(f"{d}/molecules.csv", index=False)

        # Morgan
        X_morgan = []
        for s in smiles:
            m = morgan(s) if s else None
            X_morgan.append(m if m is not None else np.zeros(2048, dtype=np.int8))
        X_morgan = np.array(X_morgan)
        np.save(f"{d}/X_morgan.npy", X_morgan)
        X_morgan_n = X_morgan.astype(np.float32)
        norms = np.linalg.norm(X_morgan_n, axis=1, keepdims=True); norms[norms==0]=1.0
        X_morgan_n = X_morgan_n / norms

        # POM
        X_pom = embed_pom(smiles)
        np.save(f"{d}/X_pom.npy", X_pom)

        # Per-receptor AUC
        R = np.load(f"{d}/R_bin.npy")
        recs = pd.read_csv(f"{d}/receptors.csv")
        results = run_per_receptor_auc(R, {"morgan": X_morgan_n, "pom": X_pom}, recs)
        results.to_csv(f"{d}/per_receptor_auc.csv", index=False)
        print(f"  Panel size: {len(results)} ORs met thresholds")
        for e in ["morgan", "pom"]:
            v = results[f"auc_{e}"].dropna()
            print(f"  Mean AUC {e}: {v.mean():.4f}")

        # Coherence
        inter = X_morgan @ X_morgan.T
        a = X_morgan.sum(axis=1, keepdims=True); b = a.T
        T_morgan = inter / np.maximum(a + b - inter, 1)
        np.fill_diagonal(T_morgan, np.nan)
        bg_m = float(np.nanmean(T_morgan))
        T_pom = X_pom @ X_pom.T
        np.fill_diagonal(T_pom, np.nan)
        bg_p = float(np.nanmean(T_pom))
        coh = coherence(X_morgan, R, bg_m, bg_p, T_morgan, T_pom)
        coh["or_id"] = recs.iloc[coh["or_idx"].values]["or_id"].values
        coh["n_responders"] = recs.iloc[coh["or_idx"].values]["n_responders"].values
        # Filter to analysis panel
        coh_valid = coh[coh["struct"].notna()]
        print(f"  Mean structural coherence: {coh_valid['struct'].mean():+.4f}")
        print(f"  Mean perceptual coherence: {coh_valid['percept'].mean():+.4f}")
        coh.to_csv(f"{d}/or_features.csv", index=False)

if __name__ == "__main__":
    main()

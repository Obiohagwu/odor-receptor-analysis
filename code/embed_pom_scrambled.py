"""Embed Mainland 187 molecules using SCRAMBLED-POM checkpoint.
Mirrors embed_pom.py but points at gs-lf_models/gs-lf_scrambled/."""
import os, sys, json
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

POM_ROOT = Path("/workspace/track4/pommix/pom-mix")
sys.path.insert(0, str(POM_ROOT / "src"))

import numpy as np, pandas as pd, torch
from ml_collections import ConfigDict
import pom.data, pom.gnn.graphnets
from dataloader.representations import graph_utils

DATA = Path("/workspace/track4/data2")
POM_CKPT = POM_ROOT / "scripts/pom/gs-lf_models/gs-lf_scrambled"

def main():
    device = torch.device("cpu")
    hp = ConfigDict(json.load(open(POM_CKPT / "hparams.json")))
    print(f"Hyperparams: {dict(hp)}")
    embedder = pom.gnn.graphnets.GraphNets(
        node_dim=graph_utils.NODE_DIM, edge_dim=graph_utils.EDGE_DIM, **hp
    )
    state = torch.load(POM_CKPT / "gnn_embedder.pt", map_location=device)
    embedder.load_state_dict(state)
    embedder.eval()

    mols = pd.read_csv(DATA / "molecules.csv")
    smiles = mols["smiles"].tolist()
    graphs = []
    for s in smiles:
        try: graphs.append(graph_utils.from_smiles(s))
        except Exception: graphs.append(None)
    valid_idx = [i for i, g in enumerate(graphs) if g is not None]
    print(f"Valid graphs: {len(valid_idx)}/{len(smiles)}")

    ds = pom.data.GraphDataset([graphs[i] for i in valid_idx],
                               [0.0] * len(valid_idx))
    from torch_geometric.loader import DataLoader as pygdl
    loader = pygdl(ds, batch_size=len(ds), shuffle=False)
    x, y = next(iter(loader))
    with torch.no_grad():
        emb = embedder.forward(x).cpu().numpy()
    d = emb.shape[1]
    X = np.zeros((len(smiles), d), dtype=np.float32)
    for k, i in enumerate(valid_idx): X[i] = emb[k]
    norms = np.linalg.norm(X, axis=1, keepdims=True); norms[norms == 0] = 1.0
    X = X / norms
    np.save(DATA / "X_pom_scrambled.npy", X)
    print(f"Saved {DATA}/X_pom_scrambled.npy  shape={X.shape}")

if __name__ == "__main__":
    main()

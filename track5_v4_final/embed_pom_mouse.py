"""Run pretrained POM to embed our 187 molecules. CPU inference."""
import os
import sys
import json
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

POM_ROOT = Path("/home/claude/track4/pommix/pom-mix")
sys.path.insert(0, str(POM_ROOT / "src"))

import numpy as np
import pandas as pd
import torch
from ml_collections import ConfigDict

import pom.data
import pom.gnn.graphnets
from dataloader.representations import graph_utils

DATA = Path("/home/claude/track4/data_mouse")
POM_CKPT = POM_ROOT / "scripts/pom/gs-lf_models/pretrained_pom"

def main():
    device = torch.device("cpu")
    print(f"Device: {device}")

    hp = ConfigDict(json.load(open(POM_CKPT / "hparams.json")))
    print(f"Hyperparams: {dict(hp)}")

    embedder = pom.gnn.graphnets.GraphNets(
        node_dim=graph_utils.NODE_DIM,
        edge_dim=graph_utils.EDGE_DIM,
        **hp,
    )
    state = torch.load(POM_CKPT / "gnn_embedder.pt", map_location=device)
    embedder.load_state_dict(state)
    embedder = embedder.to(device)
    embedder.eval()
    print("Model loaded.")

    mols = pd.read_csv(DATA / "molecules.csv")
    smiles = mols["smiles"].tolist()
    print(f"Embedding {len(smiles)} molecules...")

    # Featurize graphs
    graphs = []
    failed = []
    for i, s in enumerate(smiles):
        try:
            g = graph_utils.from_smiles(s)
            graphs.append(g)
        except Exception as e:
            print(f"  Failed {i} ({s}): {e}")
            failed.append(i)
            graphs.append(None)
    valid_idx = [i for i, g in enumerate(graphs) if g is not None]
    print(f"Valid graphs: {len(valid_idx)}/{len(smiles)}")

    ds = pom.data.GraphDataset([graphs[i] for i in valid_idx],
                               [0.0] * len(valid_idx))
    from torch_geometric.loader import DataLoader as pygdl
    loader = pygdl(ds, batch_size=len(ds), shuffle=False)
    x, y = next(iter(loader))
    with torch.no_grad():
        emb = embedder.forward(x)
    emb = emb.cpu().numpy()
    print(f"POM embeddings: {emb.shape}, dtype={emb.dtype}")

    # Reconstruct full matrix in molecule order; zero-fill any failed
    d = emb.shape[1]
    X_pom = np.zeros((len(smiles), d), dtype=np.float32)
    for k, i in enumerate(valid_idx):
        X_pom[i] = emb[k]

    # L2 normalize
    norms = np.linalg.norm(X_pom, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X_pom = X_pom / norms

    np.save(DATA / "X_pom.npy", X_pom)
    print(f"Saved {DATA}/X_pom.npy {X_pom.shape}")

if __name__ == "__main__":
    main()

"""Featurize the 187-molecule expanded pool with Morgan + PCA-Morgan."""
import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from sklearn.decomposition import PCA

DATA = "/home/claude/track4/data2"

def morgan(smi, n_bits=2048, radius=2):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    arr = np.zeros(n_bits, dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

def main():
    mols = pd.read_csv(os.path.join(DATA, "molecules.csv"))
    N = len(mols)
    M = np.zeros((N, 2048), dtype=np.int8)
    failed = []
    for i, smi in enumerate(mols["smiles"]):
        fp = morgan(smi)
        if fp is None:
            failed.append(i)
        else:
            M[i] = fp
    if failed:
        print(f"  {len(failed)} SMILES failed parsing: {failed}")
    print(f"Morgan: {M.shape}, mean bits on: {M.sum(axis=1).mean():.1f}")

    # PCA-Morgan-256 for dim-matching with typical POM outputs
    n_comp = min(256, N - 1)
    pca = PCA(n_components=n_comp)
    P = pca.fit_transform(M.astype(np.float32))
    print(f"PCA-Morgan-{n_comp}: explained var {pca.explained_variance_ratio_.sum():.3f}")

    # L2 normalize PCA
    norms = np.linalg.norm(P, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    P = (P / norms).astype(np.float32)

    np.save(os.path.join(DATA, "X_morgan.npy"), M)
    np.save(os.path.join(DATA, "X_pca_morgan.npy"), P)
    print(f"\nSaved X_morgan.npy {M.shape} and X_pca_morgan.npy {P.shape}")

if __name__ == "__main__":
    main()

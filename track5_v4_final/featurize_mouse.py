"""Featurize mouse molecules: Morgan, PCA-Morgan."""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.DataStructs import ConvertToNumpyArray
from sklearn.decomposition import PCA

OUT_DIR = "/home/claude/track4/data_mouse"

def morgan(smi, nbits=2048, radius=2):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    fp = AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits)
    arr = np.zeros(nbits, dtype=np.int8)
    ConvertToNumpyArray(fp, arr)
    return arr

mols = pd.read_csv(os.path.join(OUT_DIR, "molecules.csv"))
X = []
keep = []
for i, row in mols.iterrows():
    m = morgan(row["smiles"])
    if m is None:
        print(f"Failed: {row['name']} ({row['smiles']})")
        continue
    X.append(m); keep.append(i)
X = np.array(X)
print(f"Morgan: {X.shape}")
np.save(os.path.join(OUT_DIR, "X_morgan.npy"), X)

# PCA to n_samples-1 components (full rank rotation)
Xf = X.astype(np.float32)
norms = np.linalg.norm(Xf, axis=1, keepdims=True); norms[norms==0]=1.0
Xn = Xf / norms
pca = PCA(n_components=min(X.shape[0]-1, 186))
Xp = pca.fit_transform(Xn)
# Re-normalize
pn = np.linalg.norm(Xp, axis=1, keepdims=True); pn[pn==0]=1.0
Xp = Xp / pn
print(f"PCA-Morgan: {Xp.shape}, explained variance: {pca.explained_variance_ratio_.sum():.3f}")
np.save(os.path.join(OUT_DIR, "X_pca_morgan.npy"), Xp)

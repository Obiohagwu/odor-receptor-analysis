"""
Visualize what makes POM-only ORs distinctive: their responders are diffuse
in Morgan (Tanimoto) space but tight in POM (cosine) space.

Pick exemplar POM-only ORs, show their responders' pairwise similarity matrices
in both spaces side by side.

Also: 2D embedding (PCA) of all 187 molecules in each space, with responders
of selected ORs highlighted.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

DATA = "/home/claude/track4/data2"

def main():
    R = np.load(os.path.join(DATA, "R_bin.npy"))
    mols = pd.read_csv(os.path.join(DATA, "molecules.csv"))
    receptors = pd.read_csv(os.path.join(DATA, "receptors.csv"))
    X_morgan = np.load(os.path.join(DATA, "X_morgan.npy")).astype(np.int8)
    X_pom = np.load(os.path.join(DATA, "X_pom.npy")).astype(np.float32)

    # Tanimoto on Morgan
    inter = X_morgan @ X_morgan.T
    a = X_morgan.sum(axis=1, keepdims=True); b = a.T
    T_morgan = inter / np.maximum(a + b - inter, 1)

    # Cosine on POM (already L2-normalized)
    T_pom = X_pom @ X_pom.T

    # 2D PCA of each space for the bottom-row layout
    pca_morgan = PCA(n_components=2)
    Z_morgan = pca_morgan.fit_transform(X_morgan.astype(np.float32))
    pca_pom = PCA(n_components=2)
    Z_pom = pca_pom.fit_transform(X_pom)

    # Exemplar ORs: three classes
    exemplars = [
        # All-significant (structural + perceptual coherence)
        ("OR5AN1", "all-sig (musk)"),
        ("OR2A7",  "all-sig (fatty acid)"),
        # POM-only (perceptual coherence only)
        ("OR5P2",  "POM-only (aromatic ester)"),
        ("OR3A3",  "POM-only (aromatic)"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(17, 8))

    for col, (gs, label) in enumerate(exemplars):
        j_arr = receptors.index[receptors["gene_symbol"] == gs]
        if len(j_arr) == 0:
            continue
        j = j_arr[0]
        col_vals = R[:, j]
        resp_idx = np.where(col_vals == 1)[0]
        nonresp_idx = np.where(col_vals == 0)[0]

        resp_names = mols.iloc[resp_idx]["name"].tolist()

        # Top row: 2D PCA of Morgan space, responders highlighted
        ax = axes[0, col]
        ax.scatter(Z_morgan[nonresp_idx, 0], Z_morgan[nonresp_idx, 1],
                   c="#dddddd", s=14, alpha=0.6, edgecolor="none")
        ax.scatter(Z_morgan[resp_idx, 0], Z_morgan[resp_idx, 1],
                   c="#d55e00", s=90, alpha=0.95, edgecolor="black", linewidth=0.7,
                   zorder=5, label=f"{len(resp_idx)} responders")
        # Responder mean pairwise Tanimoto
        rr = T_morgan[np.ix_(resp_idx, resp_idx)].copy()
        np.fill_diagonal(rr, np.nan)
        mean_tan = np.nanmean(rr)
        ax.set_title(f"{gs} in Morgan PCA space\n{label}\nresponder Tanimotō = {mean_tan:.2f}",
                     fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_xlabel("Morgan PC1", fontsize=9)
        ax.set_ylabel("Morgan PC2" if col == 0 else "", fontsize=9)
        # Annotate responders
        for ri in resp_idx:
            nm = mols.iloc[ri]["name"][:14]
            ax.annotate(nm, (Z_morgan[ri, 0], Z_morgan[ri, 1]),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")

        # Bottom row: 2D PCA of POM space, responders highlighted
        ax = axes[1, col]
        ax.scatter(Z_pom[nonresp_idx, 0], Z_pom[nonresp_idx, 1],
                   c="#dddddd", s=14, alpha=0.6, edgecolor="none")
        ax.scatter(Z_pom[resp_idx, 0], Z_pom[resp_idx, 1],
                   c="#009e73", s=90, alpha=0.95, edgecolor="black", linewidth=0.7,
                   zorder=5, label=f"{len(resp_idx)} responders")
        rr = T_pom[np.ix_(resp_idx, resp_idx)].copy()
        np.fill_diagonal(rr, np.nan)
        mean_cos = np.nanmean(rr)
        ax.set_title(f"{gs} in POM PCA space\nresponder POM-cos̄ = {mean_cos:.2f}",
                     fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_xlabel("POM PC1", fontsize=9)
        ax.set_ylabel("POM PC2" if col == 0 else "", fontsize=9)
        for ri in resp_idx:
            nm = mols.iloc[ri]["name"][:14]
            ax.annotate(nm, (Z_pom[ri, 0], Z_pom[ri, 1]),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")

    plt.suptitle(
        "All-significant vs POM-only receptors, responders projected into Morgan and POM embedding spaces.\n"
        "POM-only receptors (right two columns) have responders that are diffuse in Morgan but tight in POM.",
        fontsize=11, y=1.00)
    plt.tight_layout()
    out = os.path.join(DATA, "track4_responders_2D.png")
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"Saved {out}")
    print()
    for gs, label in exemplars:
        j_arr = receptors.index[receptors["gene_symbol"] == gs]
        if len(j_arr) == 0: continue
        j = j_arr[0]
        resp = np.where(R[:, j] == 1)[0]
        print(f"{gs} ({label}) responders:")
        for ri in resp:
            print(f"  - {mols.iloc[ri]['name']}")
        print()

if __name__ == "__main__":
    main()

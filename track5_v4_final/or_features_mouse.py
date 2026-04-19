"""
Option C, Analysis 1: compute per-OR responder coherence metrics.

For each OR with enough responders, compute:
  - structural_coherence: mean pairwise Tanimoto of responders, minus mean background
  - perceptual_coherence: mean pairwise cosine similarity of responders in POM space,
                          minus mean background cosine
  - tuning_breadth: n_responders / n_tested
  - response_entropy: Shannon entropy of the binary response vector

Background is computed over random molecule pairs (excluding responders).

Output: data2/or_features.csv
"""
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

DATA = "/home/claude/track4/data_mouse"

def main():
    R = np.load(os.path.join(DATA, "R_bin.npy"))   # -1, 0, 1
    receptors = pd.read_csv(os.path.join(DATA, "receptors.csv"))
    X_morgan = np.load(os.path.join(DATA, "X_morgan.npy")).astype(np.float32)
    X_pom = np.load(os.path.join(DATA, "X_pom.npy")).astype(np.float32)

    # Tanimoto on binary Morgan
    def tanimoto(A, B):
        # A, B are binary arrays (N, D)
        inter = A @ B.T
        a_sum = A.sum(axis=1, keepdims=True)
        b_sum = B.sum(axis=1, keepdims=True).T
        union = a_sum + b_sum - inter
        return inter / np.maximum(union, 1)

    # POM is already L2-normalized, cosine = dot product
    T_morgan = tanimoto(X_morgan, X_morgan)  # N x N
    T_pom = X_pom @ X_pom.T                  # N x N cosine

    np.fill_diagonal(T_morgan, np.nan)
    np.fill_diagonal(T_pom, np.nan)

    # Background: mean over all non-self pairs
    bg_morgan = np.nanmean(T_morgan)
    bg_pom = np.nanmean(T_pom)
    print(f"Background Tanimoto (Morgan): {bg_morgan:.4f}")
    print(f"Background cosine (POM):     {bg_pom:.4f}")

    rows = []
    for j in range(R.shape[1]):
        col = R[:, j]
        mask = col != -1
        y = col[mask]
        n = int(mask.sum())
        n_pos = int(y.sum())
        n_neg = int((y == 0).sum())
        if n_pos < 3 or n_neg < 10:
            continue

        # Indices of responders in the original molecule space
        mol_idx = np.where(mask)[0]
        resp_idx = mol_idx[y == 1]
        nonresp_idx = mol_idx[y == 0]

        # Pairwise mean among responders, Morgan
        if len(resp_idx) >= 2:
            sub = T_morgan[np.ix_(resp_idx, resp_idx)]
            resp_morgan = np.nanmean(sub)
        else:
            resp_morgan = np.nan

        # Pairwise mean among responders, POM
        if len(resp_idx) >= 2:
            sub = T_pom[np.ix_(resp_idx, resp_idx)]
            resp_pom = np.nanmean(sub)
        else:
            resp_pom = np.nan

        # Non-responders (for control coherence)
        if len(nonresp_idx) >= 2:
            sub = T_morgan[np.ix_(nonresp_idx, nonresp_idx)]
            nonresp_morgan = np.nanmean(sub)
            sub = T_pom[np.ix_(nonresp_idx, nonresp_idx)]
            nonresp_pom = np.nanmean(sub)
        else:
            nonresp_morgan = np.nan
            nonresp_pom = np.nan

        # Coherence = responder similarity minus background
        struct_coh = resp_morgan - bg_morgan
        percept_coh = resp_pom - bg_pom

        # Dissociation: POM coherence minus Morgan coherence (normalized)
        # Positive = responders are perceptually tighter than structurally
        dissoc = percept_coh - struct_coh

        # Tuning breadth
        responder_rate = n_pos / n
        response_entropy = -(
            (n_pos / n) * np.log2(max(n_pos / n, 1e-9)) +
            (n_neg / n) * np.log2(max(n_neg / n, 1e-9))
        )

        rows.append({
            "or_id": receptors.iloc[j]["or_id"],
            "gene_symbol": receptors.iloc[j]["gene_symbol"],
            "n_tests": n,
            "n_responders": n_pos,
            "responder_rate": responder_rate,
            "response_entropy": response_entropy,
            "resp_tanimoto_mean": resp_morgan,
            "nonresp_tanimoto_mean": nonresp_morgan,
            "structural_coherence": struct_coh,
            "resp_pom_cos_mean": resp_pom,
            "nonresp_pom_cos_mean": nonresp_pom,
            "perceptual_coherence": percept_coh,
            "struct_percept_dissociation": dissoc,
        })

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA, "or_features.csv"), index=False)
    print(f"\nSaved {DATA}/or_features.csv ({len(out)} ORs)")
    print()
    print("Coherence summary:")
    print(out[["structural_coherence", "perceptual_coherence",
               "struct_percept_dissociation"]].describe())

    # Top ORs by each coherence type
    print("\nTop 10 by structural coherence (tight structural cluster):")
    print(out.nlargest(10, "structural_coherence")[
        ["gene_symbol", "n_responders", "structural_coherence", "perceptual_coherence"]
    ].to_string(index=False))

    print("\nTop 10 by perceptual-minus-structural dissociation:")
    print(out.nlargest(10, "struct_percept_dissociation")[
        ["gene_symbol", "n_responders", "structural_coherence",
         "perceptual_coherence", "struct_percept_dissociation"]
    ].to_string(index=False))

if __name__ == "__main__":
    main()

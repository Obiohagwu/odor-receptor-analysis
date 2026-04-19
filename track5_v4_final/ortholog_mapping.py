"""
Compute pairwise sequence identity between human and mouse ORs.
Identify candidate ortholog pairs via reciprocal best hit (RBH):
  - For each human OR, its best mouse partner
  - For each mouse OR, its best human partner
  - RBH pair = mutual best

ORs that RBH at >= 60% identity are treated as confident orthologs.
ORs that RBH at 40-60% are treated as candidate orthologs.
Below 40%, the relationship is likely paralogous/lineage-specific.
"""
import os
import numpy as np
import pandas as pd
import parasail

OUT = "/home/claude/track4/data_ortholog"

def identity(seq1, seq2):
    """Global alignment identity via parasail (Needleman-Wunsch style)."""
    result = parasail.nw_stats_striped_16(seq1, seq2, 10, 1, parasail.blosum62)
    # matches / alignment_length
    if result.length == 0: return 0.0
    return result.matches / result.length

def main():
    seqs = pd.read_csv(f"{OUT}/or_sequences.csv")
    seq_map = dict(zip(seqs["uniprot"], seqs["sequence"]))

    h_recs = pd.read_csv("/home/claude/track4/data2/receptors.csv")
    m_recs = pd.read_csv("/home/claude/track4/data_mouse/receptors.csv")
    h_recs = h_recs[h_recs["uniprot"].isin(seq_map)].reset_index(drop=True)
    m_recs = m_recs[m_recs["uniprot"].isin(seq_map)].reset_index(drop=True)

    print(f"Human ORs with sequences: {len(h_recs)}")
    print(f"Mouse ORs with sequences: {len(m_recs)}")
    print(f"Total pairs to align: {len(h_recs) * len(m_recs)}")

    # Full identity matrix
    I = np.zeros((len(h_recs), len(m_recs)), dtype=np.float32)
    h_seqs = [seq_map[u] for u in h_recs["uniprot"]]
    m_seqs = [seq_map[u] for u in m_recs["uniprot"]]

    for i, hs in enumerate(h_seqs):
        for j, ms in enumerate(m_seqs):
            I[i, j] = identity(hs, ms)
        if (i+1) % 20 == 0:
            print(f"  {i+1}/{len(h_seqs)} human ORs aligned")

    np.save(f"{OUT}/identity_matrix.npy", I)
    print(f"Saved identity matrix {I.shape}")

    # Reciprocal best hits
    h_best = np.argmax(I, axis=1)  # for each human OR, best mouse partner
    m_best = np.argmax(I, axis=0)  # for each mouse OR, best human partner

    rbh_rows = []
    for i in range(len(h_recs)):
        j = int(h_best[i])
        if m_best[j] == i:
            rbh_rows.append({
                "human_or": h_recs.iloc[i]["gene_symbol"],
                "human_uniprot": h_recs.iloc[i]["uniprot"],
                "mouse_or": m_recs.iloc[j]["gene_symbol"],
                "mouse_uniprot": m_recs.iloc[j]["uniprot"],
                "identity": float(I[i, j]),
                "human_n_resp": int(h_recs.iloc[i]["n_responders"]),
                "mouse_n_resp": int(m_recs.iloc[j]["n_responders"]),
            })
    rbh = pd.DataFrame(rbh_rows).sort_values("identity", ascending=False)
    rbh.to_csv(f"{OUT}/reciprocal_best_hits.csv", index=False)

    print(f"\n=== Reciprocal best hits ===")
    print(f"Total RBH pairs: {len(rbh)}")
    print(f"  >=80% identity (confident ortholog):  {(rbh['identity']>=0.80).sum()}")
    print(f"  60-80% identity (likely ortholog):    {((rbh['identity']>=0.60)&(rbh['identity']<0.80)).sum()}")
    print(f"  40-60% identity (candidate):          {((rbh['identity']>=0.40)&(rbh['identity']<0.60)).sum()}")
    print(f"  <40% (likely paralog/none):           {(rbh['identity']<0.40).sum()}")

    print(f"\nTop 15 RBH pairs by identity:")
    print(rbh.head(15).to_string(index=False))

    print(f"\nRBH pairs where both partners are in analysis panels:")
    h_analysis = set(h_recs[(h_recs['n_responders']>=3)]['uniprot'])  # rough proxy
    analysis_rbh = rbh[
        (rbh['human_n_resp'] >= 3) & (rbh['mouse_n_resp'] >= 3) &
        (rbh['identity'] >= 0.60)
    ]
    print(f"  RBH>=60% identity + both ORs analysis-panel-eligible: {len(analysis_rbh)}")
    print(analysis_rbh.to_string(index=False))

if __name__ == "__main__":
    main()

"""
Source-restricted cross-species comparison.

To test whether the mouse/human predictability gap is data-heterogeneity-driven
or species-driven, we restrict BOTH panels to their largest single source:
  - Human: Mainland et al. 2014 (24,579 rows, ~27k total)
  - Mouse: Jones et al. 2023 (17,312 rows, ~18k total)

Both sources used methodologically homogeneous screens. If the predictability
gap persists, it's species biology. If it collapses, it's data heterogeneity.
"""
import os, re
import numpy as np
import pandas as pd

M2OR = "/home/claude/track4/M2OR/M2OR_20230428.csv"
OUT = "/home/claude/track4/data_single_source"
os.makedirs(OUT, exist_ok=True)

def harmonize(df, species, source_pattern, min_tests=20, min_resp=2, min_mol=5):
    sub = df[df["species"].str.lower().str.contains(species, na=False)].copy()
    sub = sub[sub["Reference"].str.contains(source_pattern, na=False)]
    mono = sub[sub["Mixture"].fillna("").str.lower() == "mono"]
    wt = mono[mono["Mutation"].isna()].copy()
    mut_pat = re.compile(r"_([A-Z]\d+[A-Z]|Indel|del|ins)", re.IGNORECASE)
    wt = wt[~wt["Gene ID"].fillna("").apply(lambda g: bool(mut_pat.search(g)))]
    wt = wt.dropna(subset=["Gene ID", "InChI Key"])
    wt["Responsive"] = pd.to_numeric(wt["Responsive"], errors="coerce")
    wt = wt.dropna(subset=["Responsive"])
    wt["Responsive"] = wt["Responsive"].astype(int)

    agg = wt.groupby(["InChI Key", "Gene ID"])["Responsive"].max().reset_index()
    R = agg.pivot(index="InChI Key", columns="Gene ID", values="Responsive")

    prev = None
    while R.shape != prev:
        prev = R.shape
        tor = R.notna().sum(axis=0); rr = (R == 1).sum(axis=0)
        R = R.loc[:, (tor >= min_tests) & (rr >= min_resp)]
        tmol = R.notna().sum(axis=1)
        R = R.loc[tmol >= min_mol, :]

    return R, wt

def summary_stats(R, label):
    n_mol, n_or = R.shape
    density = R.notna().sum().sum() / R.size * 100
    resp = (R == 1).sum().sum()
    resp_per_or = (R == 1).sum(axis=0)
    analysis = ((resp_per_or >= 3) & ((R == 0).sum(axis=0) >= 10)).sum()
    print(f"\n{label}:")
    print(f"  Matrix: {n_mol} mol × {n_or} OR")
    print(f"  Density: {density:.1f}%")
    print(f"  Responsive: {resp}")
    print(f"  Analysis panel: {analysis} ORs")
    print(f"  Responders/OR: median={resp_per_or.median():.0f}, max={resp_per_or.max()}")
    return analysis

def main():
    df = pd.read_csv(M2OR, sep=";", index_col=0, low_memory=False)

    R_mainland, _ = harmonize(df, "homo sapiens", "Mainland, J., Li, Y., Zhou, T.")
    summary_stats(R_mainland, "HUMAN (Mainland 2014 only)")

    R_jones, _ = harmonize(df, "mus musculus", "Jones EM")
    summary_stats(R_jones, "MOUSE (Jones 2023 only)")

    # For comparison, the pooled versions
    R_h_all, _ = harmonize(df, "homo sapiens", "")
    summary_stats(R_h_all, "HUMAN (all sources, pooled)")

    R_m_all, _ = harmonize(df, "mus musculus", "")
    summary_stats(R_m_all, "MOUSE (all sources, pooled)")

    # Save the single-source matrices for downstream analysis
    for name, R in [("mainland_only", R_mainland), ("jones_only", R_jones)]:
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        R_arr = R.values.astype(float)
        R_int = np.where(np.isnan(R_arr), -1, R_arr).astype(np.int8)
        np.save(f"{d}/R_bin.npy", R_int)
        R.to_csv(f"{d}/R_bin.csv")
        recs = pd.DataFrame({
            "or_id": R.columns, "gene_symbol": R.columns,
            "n_tests": R.notna().sum(axis=0).values,
            "n_responders": (R == 1).sum(axis=0).values,
        })
        recs.to_csv(f"{d}/receptors.csv", index=False)
        mols = pd.DataFrame({"inchikey": R.index})
        mols.to_csv(f"{d}/molecules.csv", index=False)
        print(f"  Saved to {d}/")

if __name__ == "__main__":
    main()

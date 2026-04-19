"""
Track 4, Phase 2: pool all WT human mono M2OR data into a binary responder matrix.

Rationale: continuous response values are lab-specific (luciferase vs cAMP vs Ca2+,
arbitrary normalizations). The binary "Responsive" column is harmonized by M2OR
across all sources. Going binary trades response magnitude for sample size, which
is the bottleneck at n=49.

Aggregation rule: (OR, molecule) pair is labeled responsive=1 if ANY source in
M2OR labels it 1. Else 0. "OR as silent" is more conservative; OR-as-agonist is
standard in olfaction.

Outputs:
  data2/R_bin.npy       (N_mol, N_OR) int8 binary matrix, -1 for untested
  data2/molecules.csv   molecule metadata + SMILES
  data2/receptors.csv   OR metadata + responder counts
"""
import os
import pandas as pd
import numpy as np

M2OR_PATH = "/home/claude/track4/M2OR/M2OR_20230428.csv"
OUT_DIR = "/home/claude/track4/data2"
os.makedirs(OUT_DIR, exist_ok=True)

MIN_TESTS_PER_OR = 20      # OR must have been tested against >=20 molecules
MIN_RESPONDERS_PER_OR = 2  # OR must have >=2 responders
MIN_TESTS_PER_MOL = 5      # molecule must have been tested against >=5 ORs

def load_and_filter():
    df = pd.read_csv(M2OR_PATH, sep=";", index_col=0, low_memory=False)
    human = df[df["species"].str.lower().str.contains("homo sapiens", na=False)].copy()
    mono = human[human["Mixture"].fillna("").str.lower() == "mono"]
    wt = mono[mono["Mutation"].isna()].copy()
    # Also exclude Gene IDs with mutation suffixes embedded (e.g., hOR8K3_L122R).
    # Pattern: _[A-Z]\d+[A-Z] or _Indel, _del, etc.
    import re
    mut_pattern = re.compile(r"_([A-Z]\d+[A-Z]|Indel|del|ins)", re.IGNORECASE)
    wt = wt[~wt["Gene ID"].fillna("").apply(lambda g: bool(mut_pattern.search(g)))]
    wt = wt.dropna(subset=["Gene ID", "InChI Key"])
    wt["Responsive"] = pd.to_numeric(wt["Responsive"], errors="coerce")
    wt = wt.dropna(subset=["Responsive"])
    wt["Responsive"] = wt["Responsive"].astype(int)
    print(f"WT human mono rows (with valid Responsive, no mutations): {len(wt):,}")
    print(f"  ORs: {wt['Gene ID'].nunique()}, molecules: {wt['InChI Key'].nunique()}")
    print(f"  Responsive=1: {(wt['Responsive']==1).sum():,}")
    return wt

def build_binary_matrix(df):
    """For each (OR, molecule) pair, responsive=max over all measurements."""
    agg = df.groupby(["InChI Key", "Gene ID"]).agg(
        responsive=("Responsive", "max"),
        n_sources=("Reference", "nunique"),
    ).reset_index()
    R = agg.pivot(index="InChI Key", columns="Gene ID", values="responsive")
    return R, agg

def filter_matrix(R, min_tests_or=MIN_TESTS_PER_OR, min_resp_or=MIN_RESPONDERS_PER_OR,
                  min_tests_mol=MIN_TESTS_PER_MOL):
    prev = None
    while R.shape != prev:
        prev = R.shape
        # OR filters
        tests_per_or = R.notna().sum(axis=0)
        resp_per_or = (R == 1).sum(axis=0)
        or_mask = (tests_per_or >= min_tests_or) & (resp_per_or >= min_resp_or)
        R = R.loc[:, or_mask]
        # molecule filter
        tests_per_mol = R.notna().sum(axis=1)
        R = R.loc[tests_per_mol >= min_tests_mol, :]
    return R

def main():
    df = load_and_filter()
    R, agg = build_binary_matrix(df)
    print(f"\nFull binary matrix (molecules x ORs): {R.shape}")
    print(f"  Density (non-NaN cells): {R.notna().sum().sum() / R.size * 100:.2f}%")
    print(f"  Responsive cells: {(R == 1).sum().sum():,}")

    R_f = filter_matrix(R)
    print(f"\nFiltered matrix: {R_f.shape}")
    print(f"  Density: {R_f.notna().sum().sum() / R_f.size * 100:.2f}%")
    print(f"  Total responsive: {(R_f == 1).sum().sum():,}")
    print(f"  Tests per OR: median={R_f.notna().sum(axis=0).median():.0f}, "
          f"max={R_f.notna().sum(axis=0).max()}")
    print(f"  Responders per OR: median={(R_f == 1).sum(axis=0).median():.0f}, "
          f"max={(R_f == 1).sum(axis=0).max()}")
    print(f"  Tests per molecule: median={R_f.notna().sum(axis=1).median():.0f}, "
          f"max={R_f.notna().sum(axis=1).max()}")

    # Receptor metadata
    receptors = pd.DataFrame({
        "or_id": R_f.columns,
        "gene_symbol": [g[1:] if g.startswith("h") else g for g in R_f.columns],
        "n_tests": R_f.notna().sum(axis=0).values,
        "n_responders": (R_f == 1).sum(axis=0).values,
    })
    receptors["responder_rate"] = receptors["n_responders"] / receptors["n_tests"]

    # Molecule metadata: pull SMILES/name from M2OR
    mol_meta = df.groupby("InChI Key").agg(
        name=("Name", "first"),
        smiles_m2or=("canonicalSMILES", "first"),
        cas=("CAS", "first"),
    ).reset_index()
    molecules = pd.DataFrame({"inchikey": R_f.index})
    molecules = molecules.merge(mol_meta, left_on="inchikey",
                                right_on="InChI Key", how="left").drop(columns="InChI Key")

    # Save, use -1 for NaN to fit int8
    R_arr = R_f.values.astype(float)
    R_int = np.where(np.isnan(R_arr), -1, R_arr).astype(np.int8)
    np.save(os.path.join(OUT_DIR, "R_bin.npy"), R_int)
    receptors.to_csv(os.path.join(OUT_DIR, "receptors.csv"), index=False)
    molecules.to_csv(os.path.join(OUT_DIR, "molecules.csv"), index=False)
    R_f.to_csv(os.path.join(OUT_DIR, "R_bin.csv"))

    # Source attribution: how many labs contributed
    in_matrix = df[df["Gene ID"].isin(R_f.columns) & df["InChI Key"].isin(R_f.index)]
    sources_per_or = in_matrix.groupby("Gene ID")["Reference"].nunique()
    print(f"\n  Mean sources contributing per OR: {sources_per_or.mean():.2f}")
    print(f"  ORs with >=2 sources: {(sources_per_or >= 2).sum()}")

    # Top contributing references
    ref_summary = in_matrix.groupby(in_matrix["Reference"].fillna("UNK").str.slice(0, 60)).agg(
        rows=("Gene ID", "size"),
        ors=("Gene ID", "nunique"),
        mols=("InChI Key", "nunique"),
        responsive=("Responsive", "sum"),
    ).sort_values("rows", ascending=False)
    print("\nContributing sources (top 10):")
    print(ref_summary.head(10).to_string())

if __name__ == "__main__":
    main()

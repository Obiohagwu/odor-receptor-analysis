"""
Harmonize mouse (M. musculus) M2OR data using the same logic as harmonize2.py.
Output: data_mouse/R_bin.npy, molecules.csv, receptors.csv
"""
import os
import re
import pandas as pd
import numpy as np

M2OR_PATH = "/home/claude/track4/M2OR/M2OR_20230428.csv"
OUT_DIR = "/home/claude/track4/data_mouse"
SPECIES = "mus musculus"
os.makedirs(OUT_DIR, exist_ok=True)

MIN_TESTS_PER_OR = 20
MIN_RESPONDERS_PER_OR = 2
MIN_TESTS_PER_MOL = 5

def main():
    df = pd.read_csv(M2OR_PATH, sep=";", index_col=0, low_memory=False)
    sub = df[df["species"].str.lower().str.contains(SPECIES, na=False)].copy()
    mono = sub[sub["Mixture"].fillna("").str.lower() == "mono"]
    wt = mono[mono["Mutation"].isna()].copy()
    mut_pat = re.compile(r"_([A-Z]\d+[A-Z]|Indel|del|ins)", re.IGNORECASE)
    wt = wt[~wt["Gene ID"].fillna("").apply(lambda g: bool(mut_pat.search(g)))]
    wt = wt.dropna(subset=["Gene ID", "InChI Key"])
    wt["Responsive"] = pd.to_numeric(wt["Responsive"], errors="coerce")
    wt = wt.dropna(subset=["Responsive"])
    wt["Responsive"] = wt["Responsive"].astype(int)
    print(f"WT {SPECIES} mono rows: {len(wt):,}")
    print(f"  ORs (Gene ID): {wt['Gene ID'].nunique()}, mols: {wt['InChI Key'].nunique()}")

    agg = wt.groupby(["InChI Key", "Gene ID"]).agg(
        responsive=("Responsive", "max"),
        n_sources=("Reference", "nunique"),
    ).reset_index()
    R = agg.pivot(index="InChI Key", columns="Gene ID", values="responsive")

    prev = None
    while R.shape != prev:
        prev = R.shape
        tor = R.notna().sum(axis=0)
        rr = (R == 1).sum(axis=0)
        R = R.loc[:, (tor >= MIN_TESTS_PER_OR) & (rr >= MIN_RESPONDERS_PER_OR)]
        tmol = R.notna().sum(axis=1)
        R = R.loc[tmol >= MIN_TESTS_PER_MOL, :]

    print(f"Filtered: {R.shape}")
    print(f"  Density: {R.notna().sum().sum() / R.size * 100:.2f}%")
    print(f"  Responsive cells: {(R==1).sum().sum()}")

    receptors = pd.DataFrame({
        "or_id": R.columns,
        "gene_symbol": [g[1:] if g.startswith("m") and g.lower().startswith("m") and len(g) > 1 else g for g in R.columns],
        "n_tests": R.notna().sum(axis=0).values,
        "n_responders": (R == 1).sum(axis=0).values,
    })
    receptors["responder_rate"] = receptors["n_responders"] / receptors["n_tests"]

    mol_meta = wt.groupby("InChI Key").agg(
        name=("Name", "first"),
        smiles_m2or=("canonicalSMILES", "first"),
        cas=("CAS", "first"),
    ).reset_index()
    molecules = pd.DataFrame({"inchikey": R.index})
    molecules = molecules.merge(mol_meta, left_on="inchikey", right_on="InChI Key",
                                how="left").drop(columns="InChI Key")

    R_arr = R.values.astype(float)
    R_int = np.where(np.isnan(R_arr), -1, R_arr).astype(np.int8)
    np.save(os.path.join(OUT_DIR, "R_bin.npy"), R_int)
    receptors.to_csv(os.path.join(OUT_DIR, "receptors.csv"), index=False)
    molecules.to_csv(os.path.join(OUT_DIR, "molecules.csv"), index=False)
    R.to_csv(os.path.join(OUT_DIR, "R_bin.csv"))

    print(f"\nSaved to {OUT_DIR}/")
    print(f"  Analysis panel (>=3 resp, >=10 non-resp): "
          f"{(((R==1).sum(axis=0) >= 3) & ((R==0).sum(axis=0) >= 10)).sum()} ORs")

if __name__ == "__main__":
    main()

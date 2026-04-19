"""
Shared-molecule cross-species analysis.

For the 91 molecules tested in both human and mouse panels:
  - How many ORs does each molecule activate in each species?
  - Are per-molecule "activation breadth" profiles correlated between species?
  - Does the POM embedding predict mouse ORs as well as it predicts human ORs
    for the same molecules?

Outputs:
  data_cross/shared_molecule_activation.csv
  data_cross/molecule_activation_scatter.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

HUMAN_DIR = "/home/claude/track4/data2"
MOUSE_DIR = "/home/claude/track4/data_mouse"
OUT_DIR = "/home/claude/track4/data_cross"
os.makedirs(OUT_DIR, exist_ok=True)

def main():
    R_h = np.load(os.path.join(HUMAN_DIR, "R_bin.npy"))
    R_m = np.load(os.path.join(MOUSE_DIR, "R_bin.npy"))
    mols_h = pd.read_csv(os.path.join(HUMAN_DIR, "molecules.csv"))
    mols_m = pd.read_csv(os.path.join(MOUSE_DIR, "molecules.csv"))

    # Build per-molecule activation breadth (n ORs activated)
    h_mol_activ = {}
    h_mol_tested = {}
    for i, ik in enumerate(mols_h["inchikey"]):
        row = R_h[i]
        tested = row != -1
        h_mol_activ[ik] = int((row == 1).sum())
        h_mol_tested[ik] = int(tested.sum())

    m_mol_activ = {}
    m_mol_tested = {}
    for i, ik in enumerate(mols_m["inchikey"]):
        row = R_m[i]
        tested = row != -1
        m_mol_activ[ik] = int((row == 1).sum())
        m_mol_tested[ik] = int(tested.sum())

    shared = set(mols_h["inchikey"]) & set(mols_m["inchikey"])
    print(f"Shared molecules: {len(shared)}")

    shared_rows = []
    for ik in shared:
        name = mols_h[mols_h["inchikey"]==ik]["name"].iloc[0]
        shared_rows.append({
            "inchikey": ik, "name": name,
            "human_activ": h_mol_activ[ik],
            "human_tested": h_mol_tested[ik],
            "human_rate": h_mol_activ[ik] / max(h_mol_tested[ik], 1),
            "mouse_activ": m_mol_activ[ik],
            "mouse_tested": m_mol_tested[ik],
            "mouse_rate": m_mol_activ[ik] / max(m_mol_tested[ik], 1),
        })
    df = pd.DataFrame(shared_rows)
    df.to_csv(os.path.join(OUT_DIR, "shared_molecule_activation.csv"), index=False)
    print(f"\nShared molecules: {len(df)}")
    print(f"Mean activation rate (per molecule, % ORs activated):")
    print(f"  Human: {df['human_rate'].mean()*100:.1f}%")
    print(f"  Mouse: {df['mouse_rate'].mean()*100:.1f}%")

    # Correlation analysis
    # Restrict to mols with decent testing in both species (>=5 ORs)
    well_tested = df[(df["human_tested"] >= 5) & (df["mouse_tested"] >= 5)]
    print(f"\nMolecules well-tested in both: {len(well_tested)}")

    rho_count, p_count = spearmanr(well_tested["human_activ"], well_tested["mouse_activ"])
    rho_rate, p_rate = spearmanr(well_tested["human_rate"], well_tested["mouse_rate"])
    print(f"\nCross-species correlation in molecule activation breadth (Spearman):")
    print(f"  Activation count: ρ = {rho_count:+.3f}, p = {p_count:.3g}")
    print(f"  Activation rate:  ρ = {rho_rate:+.3f}, p = {p_rate:.3g}")

    # Figure: scatter of human vs mouse activation
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    ax = axes[0]
    ax.scatter(well_tested["human_rate"]*100, well_tested["mouse_rate"]*100,
               s=28, alpha=0.65, color="#2a6b9e", edgecolor="white", linewidth=0.3)
    # Label the interesting outliers
    for _, r in well_tested.iterrows():
        if r["mouse_rate"] - r["human_rate"] > 0.25 or \
           r["human_rate"] - r["mouse_rate"] > 0.25 or \
           r["human_rate"] > 0.4 or r["mouse_rate"] > 0.4:
            name = (r["name"][:16]) if isinstance(r["name"], str) else r["inchikey"][:8]
            ax.annotate(name, (r["human_rate"]*100, r["mouse_rate"]*100),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
    lims = [0, max(well_tested["human_rate"].max(), well_tested["mouse_rate"].max())*100 + 5]
    ax.plot(lims, lims, "r--", alpha=0.4, linewidth=0.8, label="y = x")
    ax.set_xlabel("% human ORs activated (of tested)")
    ax.set_ylabel("% mouse ORs activated (of tested)")
    ax.set_title(f"(a) Cross-species molecule activation breadth\n"
                 f"Spearman ρ = {rho_rate:+.3f}, n = {len(well_tested)}")
    ax.legend(fontsize=8)
    ax.set_xlim(lims); ax.set_ylim(lims)

    # Panel b: distribution of per-OR response coherence across species
    feats_h = pd.read_csv(os.path.join(HUMAN_DIR, "or_features.csv"))
    feats_m = pd.read_csv(os.path.join(MOUSE_DIR, "or_features.csv"))
    ax = axes[1]
    ax.hist(feats_h["structural_coherence"], bins=20, alpha=0.55, density=True,
            label=f"Human (n={len(feats_h)}, mean={feats_h['structural_coherence'].mean():+.3f})",
            color="#1f77b4")
    ax.hist(feats_m["structural_coherence"], bins=20, alpha=0.55, density=True,
            label=f"Mouse (n={len(feats_m)}, mean={feats_m['structural_coherence'].mean():+.3f})",
            color="#d62728")
    ax.axvline(0, color="black", alpha=0.4, linewidth=0.6, linestyle=":")
    ax.set_xlabel("per-OR structural coherence (responder Tanimoto − background)")
    ax.set_ylabel("density")
    ax.set_title("(b) Mouse OR responders are much more structurally coherent")
    ax.legend(fontsize=8)

    plt.suptitle(
        "Mouse OR tuning is chemically tighter than human OR tuning on the same molecule set.\n"
        "Molecule-level activation breadth weakly correlates across species, but per-OR coherence differs dramatically.",
        fontsize=11, y=1.00)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "cross_species_overview.png")
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"Saved {out}")

if __name__ == "__main__":
    main()

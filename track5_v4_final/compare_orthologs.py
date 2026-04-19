"""
For orthologous human-mouse OR pairs (RBH >= 60% identity, both in analysis panels),
compare:
  - per-receptor AUC (do orthologs have correlated learnability?)
  - structural coherence (do orthologs have coherence correlated across species?)
  - perceptual coherence
  - responder-set Jaccard overlap on shared molecules
  - class assignment (POM-only / POM+baseline / none)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

OUT = "/home/claude/track4/data_ortholog"

def main():
    rbh = pd.read_csv(f"{OUT}/reciprocal_best_hits.csv")
    # Restrict to high-confidence pairs
    rbh = rbh[rbh["identity"] >= 0.60].copy()

    auc_h = pd.read_csv("/home/claude/track4/data2/per_receptor_auc.csv")
    auc_m = pd.read_csv("/home/claude/track4/data_mouse/per_receptor_auc.csv")
    feats_h = pd.read_csv("/home/claude/track4/data2/or_features.csv")
    feats_m = pd.read_csv("/home/claude/track4/data_mouse/or_features.csv")

    # Merge gene_symbol->auc/features for both species
    h_data = auc_h.merge(feats_h, on=["or_id","gene_symbol"], suffixes=("","_f"))
    m_data = auc_m.merge(feats_m, on=["or_id","gene_symbol"], suffixes=("","_f"))

    rbh = rbh.merge(
        h_data[["gene_symbol","auc_morgan","auc_pom","structural_coherence",
                "perceptual_coherence","n_responders","class"]],
        left_on="human_or", right_on="gene_symbol", how="left"
    ).rename(columns={
        "auc_morgan":"h_auc_morgan", "auc_pom":"h_auc_pom",
        "structural_coherence":"h_struct_coh", "perceptual_coherence":"h_percept_coh",
        "n_responders":"h_n_resp", "class":"h_class",
    }).drop(columns=["gene_symbol"])

    rbh = rbh.merge(
        m_data[["gene_symbol","auc_morgan","auc_pom","structural_coherence",
                "perceptual_coherence","n_responders","class"]],
        left_on="mouse_or", right_on="gene_symbol", how="left"
    ).rename(columns={
        "auc_morgan":"m_auc_morgan", "auc_pom":"m_auc_pom",
        "structural_coherence":"m_struct_coh", "perceptual_coherence":"m_percept_coh",
        "n_responders":"m_n_resp", "class":"m_class",
    }).drop(columns=["gene_symbol"])

    # Keep only pairs where both partners are in the analysis panel
    analysis = rbh[rbh["h_auc_pom"].notna() & rbh["m_auc_pom"].notna()].copy()
    analysis.to_csv(f"{OUT}/orthologous_pair_comparison.csv", index=False)

    print(f"Orthologous pairs with both partners in analysis panels: {len(analysis)}\n")
    print(analysis[["human_or","mouse_or","identity",
                    "h_n_resp","m_n_resp",
                    "h_auc_pom","m_auc_pom",
                    "h_struct_coh","m_struct_coh",
                    "h_percept_coh","m_percept_coh",
                    "h_class","m_class"]].to_string(index=False))

    # Key question 1: are orthologous pairs' per-receptor AUCs correlated?
    if len(analysis) >= 5:
        rho_auc_pom, p_auc_pom = spearmanr(analysis["h_auc_pom"], analysis["m_auc_pom"])
        rho_struct, p_struct = spearmanr(analysis["h_struct_coh"], analysis["m_struct_coh"])
        rho_percept, p_percept = spearmanr(analysis["h_percept_coh"], analysis["m_percept_coh"])

        print(f"\n=== Cross-species correlation across orthologous pairs (n={len(analysis)}) ===")
        print(f"POM AUC:          Spearman ρ = {rho_auc_pom:+.3f}, p = {p_auc_pom:.3g}")
        print(f"Structural coh:   Spearman ρ = {rho_struct:+.3f}, p = {p_struct:.3g}")
        print(f"Perceptual coh:   Spearman ρ = {rho_percept:+.3f}, p = {p_percept:.3g}")

        # Class concordance
        same_class = (analysis["h_class"] == analysis["m_class"]).sum()
        print(f"\nClass concordance: {same_class}/{len(analysis)} pairs in same class")
        print("Class transition matrix:")
        print(pd.crosstab(analysis["h_class"], analysis["m_class"],
                          margins=True, margins_name="total"))

        # Cross-species AUC gap at ortholog level
        print(f"\nOrtholog-level AUC: mean human {analysis['h_auc_pom'].mean():.3f}, "
              f"mean mouse {analysis['m_auc_pom'].mean():.3f}")
        print(f"  Mean Δ(mouse − human): {(analysis['m_auc_pom'] - analysis['h_auc_pom']).mean():+.3f}")
        print(f"  Pairs where mouse > human: {(analysis['m_auc_pom'] > analysis['h_auc_pom']).sum()}/{len(analysis)}")

    # Figure
    if len(analysis) >= 5:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        # AUC scatter
        ax = axes[0]
        ax.scatter(analysis["h_auc_pom"], analysis["m_auc_pom"], s=50, alpha=0.7,
                   color="#2a6b9e", edgecolor="white", linewidth=0.5)
        for _, r in analysis.iterrows():
            ax.annotate(f"{r['human_or']}/{r['mouse_or']}",
                        (r["h_auc_pom"], r["m_auc_pom"]),
                        fontsize=6.5, xytext=(3, 3), textcoords="offset points", alpha=0.75)
        ax.plot([0.4, 1.02], [0.4, 1.02], "k--", alpha=0.3, linewidth=0.6)
        ax.set_xlabel("human POM AUC")
        ax.set_ylabel("mouse POM AUC")
        ax.set_title(f"(a) Orthologous-pair POM AUC\nSpearman ρ = {rho_auc_pom:+.2f}, n={len(analysis)}")

        # Structural coherence
        ax = axes[1]
        ax.scatter(analysis["h_struct_coh"], analysis["m_struct_coh"], s=50, alpha=0.7,
                   color="#d62728", edgecolor="white", linewidth=0.5)
        ax.axhline(0, color="black", alpha=0.3, linewidth=0.4)
        ax.axvline(0, color="black", alpha=0.3, linewidth=0.4)
        ax.plot([-0.2, 0.9], [-0.2, 0.9], "k--", alpha=0.3, linewidth=0.6)
        ax.set_xlabel("human structural coherence")
        ax.set_ylabel("mouse structural coherence")
        ax.set_title(f"(b) Structural coherence\nSpearman ρ = {rho_struct:+.2f}, p = {p_struct:.2g}")

        # Perceptual coherence
        ax = axes[2]
        ax.scatter(analysis["h_percept_coh"], analysis["m_percept_coh"], s=50, alpha=0.7,
                   color="#009e73", edgecolor="white", linewidth=0.5)
        ax.axhline(0, color="black", alpha=0.3, linewidth=0.4)
        ax.axvline(0, color="black", alpha=0.3, linewidth=0.4)
        ax.plot([-0.2, 0.5], [-0.2, 0.5], "k--", alpha=0.3, linewidth=0.6)
        ax.set_xlabel("human perceptual coherence")
        ax.set_ylabel("mouse perceptual coherence")
        ax.set_title(f"(c) Perceptual coherence\nSpearman ρ = {rho_percept:+.2f}, p = {p_percept:.2g}")

        plt.suptitle(
            "Cross-species orthologous OR pair comparison (reciprocal best hits, sequence identity ≥ 60%)",
            fontsize=11, y=1.01)
        plt.tight_layout()
        out_path = f"{OUT}/ortholog_comparison.png"
        plt.savefig(out_path, dpi=140, bbox_inches="tight")
        print(f"\nSaved {out_path}")

if __name__ == "__main__":
    main()

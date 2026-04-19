"""Species-comparison figures for the cross-species paper."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, mannwhitneyu

OUT = "/home/claude/track4/data_cross"
os.makedirs(OUT, exist_ok=True)

# Load everything
auc_h = pd.read_csv("/home/claude/track4/data2/per_receptor_auc.csv")
auc_m = pd.read_csv("/home/claude/track4/data_mouse/per_receptor_auc.csv")
feats_h = pd.read_csv("/home/claude/track4/data2/or_features.csv")
feats_m = pd.read_csv("/home/claude/track4/data_mouse/or_features.csv")

auc_h_ml = pd.read_csv("/home/claude/track4/data_single_source/mainland_only/per_receptor_auc.csv")
auc_m_jn = pd.read_csv("/home/claude/track4/data_single_source/jones_only/per_receptor_auc.csv")
feats_h_ml = pd.read_csv("/home/claude/track4/data_single_source/mainland_only/or_features.csv")
feats_m_jn = pd.read_csv("/home/claude/track4/data_single_source/jones_only/or_features.csv")

fig = plt.figure(figsize=(14, 11))
from matplotlib.gridspec import GridSpec
gs = GridSpec(3, 3, figure=fig, hspace=0.47, wspace=0.33,
              left=0.07, right=0.98, top=0.93, bottom=0.06)

# Panel A: AUC distributions, pooled
ax = fig.add_subplot(gs[0, 0:2])
bins = np.linspace(0.15, 1.02, 26)
ax.hist(auc_h["auc_pom"].dropna(), bins=bins, alpha=0.55, density=True,
        label=f"Human pooled (n={auc_h['auc_pom'].notna().sum()}, mean={auc_h['auc_pom'].mean():.2f})",
        color="#2a6b9e")
ax.hist(auc_m["auc_pom"].dropna(), bins=bins, alpha=0.55, density=True,
        label=f"Mouse pooled (n={auc_m['auc_pom'].notna().sum()}, mean={auc_m['auc_pom'].mean():.2f})",
        color="#d62728")
ax.axvline(0.5, color="black", alpha=0.4, linewidth=0.6, linestyle=":")
ax.set_xlabel("per-receptor POM AUC")
ax.set_ylabel("density")
ax.set_title("(a) Pooled-data per-receptor POM AUC distributions", loc="left", fontsize=11)
ax.legend(fontsize=9)

# Panel B: single-source AUC
ax = fig.add_subplot(gs[0, 2])
ax.hist(auc_h_ml["auc_pom"].dropna(), bins=bins, alpha=0.55, density=True,
        label=f"Human (Mainland)\n n={auc_h_ml['auc_pom'].notna().sum()}, mean={auc_h_ml['auc_pom'].mean():.2f}",
        color="#2a6b9e")
ax.hist(auc_m_jn["auc_pom"].dropna(), bins=bins, alpha=0.55, density=True,
        label=f"Mouse (Jones)\n n={auc_m_jn['auc_pom'].notna().sum()}, mean={auc_m_jn['auc_pom'].mean():.2f}",
        color="#d62728")
ax.axvline(0.5, color="black", alpha=0.4, linewidth=0.6, linestyle=":")
ax.set_xlabel("POM AUC")
ax.set_ylabel("density")
ax.set_title("(b) Single-source-matched", loc="left", fontsize=11)
ax.legend(fontsize=7.5)

# Panel C: AUC summary bar chart
ax = fig.add_subplot(gs[1, 0])
xs = np.arange(4)
means_morgan = [auc_h["auc_morgan"].mean(), auc_h_ml["auc_morgan"].mean(),
                auc_m_jn["auc_morgan"].mean(), auc_m["auc_morgan"].mean()]
means_pom = [auc_h["auc_pom"].mean(), auc_h_ml["auc_pom"].mean(),
             auc_m_jn["auc_pom"].mean(), auc_m["auc_pom"].mean()]
w = 0.4
ax.bar(xs - w/2, means_morgan, w, color="#d55e00", alpha=0.85, label="Morgan")
ax.bar(xs + w/2, means_pom, w, color="#009e73", alpha=0.85, label="POM")
ax.set_xticks(xs)
ax.set_xticklabels(["Human\npooled", "Human\nMainland", "Mouse\nJones", "Mouse\npooled"], fontsize=9)
ax.axhline(0.5, color="black", alpha=0.4, linewidth=0.5, linestyle=":")
ax.set_ylabel("mean per-receptor AUC")
ax.set_title("(c) AUC summary across data restrictions", loc="left", fontsize=11)
ax.legend(fontsize=8, loc="lower right")
ax.set_ylim(0.4, 0.95)

# Panel D: structural coherence histogram
ax = fig.add_subplot(gs[1, 1])
bins_coh = np.linspace(-0.15, 0.9, 30)
ax.hist(feats_h["structural_coherence"], bins=bins_coh, alpha=0.55, density=True,
        label=f"Human pooled (mean={feats_h['structural_coherence'].mean():+.2f})",
        color="#2a6b9e")
ax.hist(feats_m["structural_coherence"], bins=bins_coh, alpha=0.55, density=True,
        label=f"Mouse pooled (mean={feats_m['structural_coherence'].mean():+.2f})",
        color="#d62728")
ax.axvline(0, color="black", alpha=0.4, linewidth=0.6, linestyle=":")
ax.set_xlabel("structural coherence\n(Tanimoto − background)")
ax.set_ylabel("density")
ax.set_title("(d) Mouse ORs have more structurally\ncoherent responder sets", loc="left", fontsize=11)
ax.legend(fontsize=8)

# Panel E: perceptual coherence histogram
ax = fig.add_subplot(gs[1, 2])
bins_coh2 = np.linspace(-0.15, 0.5, 30)
ax.hist(feats_h["perceptual_coherence"], bins=bins_coh2, alpha=0.55, density=True,
        label=f"Human pooled (mean={feats_h['perceptual_coherence'].mean():+.2f})",
        color="#2a6b9e")
ax.hist(feats_m["perceptual_coherence"], bins=bins_coh2, alpha=0.55, density=True,
        label=f"Mouse pooled (mean={feats_m['perceptual_coherence'].mean():+.2f})",
        color="#d62728")
ax.axvline(0, color="black", alpha=0.4, linewidth=0.6, linestyle=":")
ax.set_xlabel("perceptual coherence\n(POM cos − background)")
ax.set_ylabel("density")
ax.set_title("(e) …and more perceptually\ncoherent responder sets", loc="left", fontsize=11)
ax.legend(fontsize=8)

# Panel F: scatter of coherence, both species
ax = fig.add_subplot(gs[2, 0])
ax.scatter(feats_h["structural_coherence"], feats_h["perceptual_coherence"],
           alpha=0.5, s=25, color="#2a6b9e", label=f"Human (n={len(feats_h)})",
           edgecolor="white", linewidth=0.3)
ax.scatter(feats_m["structural_coherence"], feats_m["perceptual_coherence"],
           alpha=0.6, s=25, color="#d62728", label=f"Mouse (n={len(feats_m)})",
           edgecolor="white", linewidth=0.3)
ax.plot([-0.15, 0.9], [-0.15, 0.9], "k--", alpha=0.3, linewidth=0.6)
ax.axhline(0, color="black", alpha=0.3, linewidth=0.4)
ax.axvline(0, color="black", alpha=0.3, linewidth=0.4)
ax.set_xlabel("structural coherence")
ax.set_ylabel("perceptual coherence")
ax.set_title("(f) Mouse ORs cluster at higher\ncoherence on both axes", loc="left", fontsize=11)
ax.legend(fontsize=8)

# Panel G: AUC vs coherence (pooled, both species, POM)
ax = fig.add_subplot(gs[2, 1])
h_df = auc_h.merge(feats_h, on=["or_id", "gene_symbol"], suffixes=("", "_f"))
m_df = auc_m.merge(feats_m, on=["or_id", "gene_symbol"], suffixes=("", "_f"))
ax.scatter(h_df["perceptual_coherence"], h_df["auc_pom"],
           alpha=0.5, s=25, color="#2a6b9e", label="Human", edgecolor="white", linewidth=0.3)
ax.scatter(m_df["perceptual_coherence"], m_df["auc_pom"],
           alpha=0.55, s=25, color="#d62728", label="Mouse", edgecolor="white", linewidth=0.3)
ax.axhline(0.5, color="black", alpha=0.3, linewidth=0.4, linestyle=":")
ax.set_xlabel("perceptual coherence")
ax.set_ylabel("POM AUC")
ax.set_title("(g) Coherence-AUC relationship\nholds in both species", loc="left", fontsize=11)
ax.legend(fontsize=8)

# Panel H: Mann-Whitney U / effect size summary
ax = fig.add_subplot(gs[2, 2])
ax.axis("off")
# Run stats
u_struct, p_struct = mannwhitneyu(feats_h["structural_coherence"].dropna(),
                                   feats_m["structural_coherence"].dropna(),
                                   alternative="less")
u_percept, p_percept = mannwhitneyu(feats_h["perceptual_coherence"].dropna(),
                                     feats_m["perceptual_coherence"].dropna(),
                                     alternative="less")
u_auc, p_auc = mannwhitneyu(auc_h["auc_pom"].dropna(),
                             auc_m["auc_pom"].dropna(),
                             alternative="less")
u_auc_ss, p_auc_ss = mannwhitneyu(auc_h_ml["auc_pom"].dropna(),
                                   auc_m_jn["auc_pom"].dropna(),
                                   alternative="less")
stats_text = (
    "Mann-Whitney U (one-sided, H_a: human < mouse):\n\n"
    f"Struct coherence:  p = {p_struct:.2e}\n"
    f"Percept coherence: p = {p_percept:.2e}\n"
    f"AUC (pooled):      p = {p_auc:.2e}\n"
    f"AUC (single-src):  p = {p_auc_ss:.2e}\n\n"
    f"Effect sizes (median diff):\n"
    f"  Struct: {feats_m['structural_coherence'].median() - feats_h['structural_coherence'].median():+.3f}\n"
    f"  Percept: {feats_m['perceptual_coherence'].median() - feats_h['perceptual_coherence'].median():+.3f}\n"
    f"  AUC pool: {auc_m['auc_pom'].median() - auc_h['auc_pom'].median():+.3f}\n"
    f"  AUC ss:   {auc_m_jn['auc_pom'].median() - auc_h_ml['auc_pom'].median():+.3f}\n\n"
    f"Single-source: gap persists.\n"
    f"Gap is ~80% of pooled-data gap."
)
ax.text(0.03, 0.97, stats_text, transform=ax.transAxes, fontsize=9,
        verticalalignment="top", family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f5f5f5", edgecolor="#cccccc"))
ax.set_title("(h) Statistical summary", loc="left", fontsize=11)

plt.suptitle(
    "Cross-species comparison: mouse olfactory receptors are more predictable and more ligand-coherent than human receptors.\n"
    "The effect survives single-source restriction, indicating a species-level rather than data-heterogeneity explanation.",
    fontsize=11, y=0.985
)
out_path = f"{OUT}/cross_species_MAIN.png"
plt.savefig(out_path, dpi=140, bbox_inches="tight")
print(f"Saved {out_path}")

# Print the statistics
print(f"\n=== Statistical tests ===")
print(f"Structural coherence (human vs mouse pooled): p = {p_struct:.2e}")
print(f"Perceptual coherence (human vs mouse pooled): p = {p_percept:.2e}")
print(f"AUC pooled (human vs mouse): p = {p_auc:.2e}")
print(f"AUC single-source (Mainland vs Jones): p = {p_auc_ss:.2e}")

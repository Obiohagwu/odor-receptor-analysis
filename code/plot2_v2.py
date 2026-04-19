"""Revised figure v2: POM vs baselines, per-receptor benchmark."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import false_discovery_control

DATA = "/home/claude/track4/data2"
df = pd.read_csv(os.path.join(DATA, "per_receptor_auc.csv"))
null_df = pd.read_csv(os.path.join(DATA, "per_receptor_auc_null.csv"))

COLORS = {"morgan": "#d55e00", "pca_morgan": "#0072b2", "pom": "#009e73"}
LABELS = {"morgan": "Morgan", "pca_morgan": "PCA-Morgan", "pom": "POM"}
EMBS = ["morgan", "pca_morgan", "pom"]

# Attach q-values per embedding
for emb in EMBS:
    col = f"auc_{emb}"
    obs = df[col].dropna()
    null_vals = null_df[null_df["embedding"] == emb]["auc"].values
    pvals = np.array([(null_vals >= v).mean() for v in obs])
    q = false_discovery_control(pvals, method="bh")
    df.loc[obs.index, f"q_{emb}"] = q

# Ligand-class annotations (curated from responder inspection + literature)
class_map = {
    "OR5AN1": ("musk", "#8a2be2"),
    "OR51E1": ("short fatty acid", "#e55e00"),
    "OR51E2": ("short fatty acid", "#e55e00"),
    "OR2A7":  ("fatty acid", "#d55e00"),
    "OR2W3":  ("fatty acid", "#d55e00"),
    "OR52B2": ("fatty acid", "#d55e00"),
    "OR7D4":  ("steroid", "#cc79a7"),
    "OR5P2":  ("aromatic ester", "#56b4e9"),
    "OR5P3":  ("aromatic ester", "#56b4e9"),
    "OR1A1":  ("terpenoid", "#2ca02c"),
    "OR2C1":  ("thiol/aldehyde", "#009e73"),
    "OR11H4": ("phenolic", "#f0c64a"),
    "OR2W1":  ("broadly tuned", "#888888"),
    "OR3A3":  ("aromatic", "#56b4e9"),
    "OR1D2":  ("steroid-like", "#cc79a7"),
    "OR51I2": ("short fatty acid", "#e55e00"),
}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# (a) AUC distribution per embedding, overlaid with null
ax = axes[0, 0]
for emb in EMBS:
    vals = df[f"auc_{emb}"].dropna()
    nulls = null_df[null_df["embedding"] == emb]["auc"].values
    ax.hist(vals, bins=25, alpha=0.5, density=True,
            color=COLORS[emb], label=f"{LABELS[emb]} (mean={vals.mean():.3f})",
            range=(0.15, 1.02))
    ax.hist(nulls, bins=25, alpha=0.35, density=True,
            color=COLORS[emb], histtype="step", linewidth=1.2, linestyle="--",
            range=(0.15, 1.02))
ax.axvline(0.5, color="black", alpha=0.4, linewidth=0.7, linestyle=":")
ax.set_xlabel("per-receptor ROC-AUC")
ax.set_ylabel("density")
ax.set_title("(a) Observed vs null AUC distribution (dashed = null)")
ax.legend(fontsize=9, loc="upper right")

# (b) POM vs Morgan scatter, annotated
ax = axes[0, 1]
ax.scatter(df["auc_morgan"], df["auc_pom"], alpha=0.45, s=28,
           color="#555555", edgecolor="white", linewidth=0.3)
lims = [0.15, 1.02]
ax.plot(lims, lims, "r--", alpha=0.5, linewidth=1, label="POM = Morgan")
ax.set_xlim(lims); ax.set_ylim(lims)
ax.axhline(0.5, color="black", alpha=0.25, linewidth=0.5)
ax.axvline(0.5, color="black", alpha=0.25, linewidth=0.5)
# annotate the named receptors
for gs, (cls, col) in class_map.items():
    m = df[df["gene_symbol"] == gs]
    if len(m) == 0:
        continue
    r = m.iloc[0]
    if np.isnan(r.get("auc_pom", np.nan)) or np.isnan(r.get("auc_morgan", np.nan)):
        continue
    ax.scatter(r["auc_morgan"], r["auc_pom"], s=90, color=col,
               edgecolor="black", linewidth=0.7, zorder=5)
    ax.annotate(gs, (r["auc_morgan"], r["auc_pom"]),
                xytext=(5, 4), textcoords="offset points", fontsize=8)
n_better = (df["auc_pom"] > df["auc_morgan"]).sum()
n_total = df[["auc_pom", "auc_morgan"]].dropna().shape[0]
mean_delta = (df["auc_pom"] - df["auc_morgan"]).mean()
ax.set_xlabel("Morgan AUC")
ax.set_ylabel("POM AUC")
ax.set_title(f"(b) POM vs Morgan per-receptor AUC\n"
             f"POM > Morgan in {n_better}/{n_total} ORs, Δ̄={mean_delta:+.3f}")
ax.legend(fontsize=9, loc="lower right")

# (c) Top 15 ORs, all three embeddings side by side
ax = axes[1, 0]
top15 = df.nlargest(15, "auc_pom").iloc[::-1]
y = np.arange(len(top15))
w = 0.27
for i, emb in enumerate(EMBS):
    ax.barh(y + (i - 1) * w, top15[f"auc_{emb}"], w,
            label=LABELS[emb], color=COLORS[emb], alpha=0.92)
ax.set_yticks(y)
ax.set_yticklabels([f"{r.gene_symbol} (n_r={r.n_responders})"
                    for _, r in top15.iterrows()], fontsize=9)
null_p99 = null_df[null_df["embedding"] == "pom"]["auc"].quantile(0.99)
ax.axvline(0.5, color="black", alpha=0.3, linewidth=0.6, linestyle=":")
ax.axvline(null_p99, color="red", alpha=0.55, linewidth=0.9, linestyle="--",
           label=f"null 99th = {null_p99:.2f}")
ax.set_xlim(0.45, 1.02)
ax.set_xlabel("AUC")
ax.set_title("(c) Top 15 receptors by POM AUC")
ax.legend(fontsize=8, loc="lower right")

# (d) Count of FDR-significant ORs by embedding
ax = axes[1, 1]
thresholds = [0.01, 0.05, 0.10]
counts = {emb: [(df[f"q_{emb}"] < t).sum() for t in thresholds] for emb in EMBS}
x = np.arange(len(thresholds))
w = 0.27
for i, emb in enumerate(EMBS):
    bars = ax.bar(x + (i - 1) * w, counts[emb], w,
                  label=LABELS[emb], color=COLORS[emb], alpha=0.92)
    for b, v in zip(bars, counts[emb]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, str(v),
                ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([f"q<{t}" for t in thresholds])
ax.set_ylabel("N FDR-significant ORs")
ax.set_title(f"(d) FDR-significant receptors by embedding (N={len(df)} ORs total)")
ax.legend(fontsize=9)

plt.suptitle(
    "Perceptual molecular embeddings (POM) recover more human olfactory receptors than structural baselines\n"
    f"{len(df)} WT human ORs × 187 molecules, pooled M2OR data, 5-fold CV logistic regression",
    fontsize=11, y=1.00)
plt.tight_layout()
out = os.path.join(DATA, "track4_phase2_v2.png")
plt.savefig(out, dpi=140, bbox_inches="tight")
print(f"Saved {out}")

"""Figure for Option C: the predictability landscape of the human OR panel."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import false_discovery_control

DATA = "/home/claude/track4/data2"
auc = pd.read_csv(os.path.join(DATA, "per_receptor_auc.csv"))
feats = pd.read_csv(os.path.join(DATA, "or_features.csv"))
null_df = pd.read_csv(os.path.join(DATA, "per_receptor_auc_null.csv"))

df = auc.merge(feats, on=["or_id", "gene_symbol"], suffixes=("", "_f"))
df["best_auc"] = df[["auc_morgan", "auc_pca_morgan", "auc_pom"]].max(axis=1)

# Attach FDR q for each embedding
for emb in ["morgan", "pca_morgan", "pom"]:
    col = f"auc_{emb}"
    obs = df[col].dropna()
    nulls = null_df[null_df["embedding"] == emb]["auc"].values
    pvals = np.array([(nulls >= v).mean() for v in obs])
    q = false_discovery_control(pvals, method="bh")
    df.loc[obs.index, f"q_{emb}"] = q

df["min_q"] = df[[f"q_morgan", "q_pca_morgan", "q_pom"]].min(axis=1)

# Four classes based on which embedding(s) reach q < 0.05
def classify(row):
    sig = {e: row[f"q_{e}"] < 0.05 for e in ["morgan", "pca_morgan", "pom"]}
    if sig["pom"] and not sig["morgan"] and not sig["pca_morgan"]:
        return "POM-only"
    if sig["pom"] and (sig["morgan"] or sig["pca_morgan"]):
        return "all-significant"
    if not sig["pom"] and (sig["morgan"] or sig["pca_morgan"]):
        return "baseline-only"
    return "none-significant"

df["class"] = df.apply(classify, axis=1)

CLASS_COLORS = {
    "POM-only": "#009e73",
    "all-significant": "#d55e00",
    "baseline-only": "#0072b2",
    "none-significant": "#cccccc",
}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# (a) Rank-ordered predictability: best-AUC across embeddings
ax = axes[0, 0]
ranked = df.sort_values("best_auc", ascending=True).reset_index(drop=True)
for cls, color in CLASS_COLORS.items():
    sub = ranked[ranked["class"] == cls]
    ax.scatter(sub.index, sub["best_auc"], s=18, color=color, label=f"{cls} (n={len(sub)})",
               alpha=0.9, edgecolor="white", linewidth=0.3)
ax.axhline(0.5, color="black", alpha=0.4, linewidth=0.7, linestyle=":")
ax.set_xlabel("OR rank (ascending)")
ax.set_ylabel("best AUC across embeddings")
ax.set_title("(a) The predictability landscape of 116 human ORs")
ax.legend(fontsize=9, loc="lower right")

# (b) Perceptual coherence vs best AUC (the key mechanistic plot)
ax = axes[0, 1]
for cls, color in CLASS_COLORS.items():
    sub = df[df["class"] == cls]
    ax.scatter(sub["perceptual_coherence"], sub["best_auc"], s=35, color=color,
               label=cls, alpha=0.85, edgecolor="white", linewidth=0.4)
ax.axhline(0.5, color="black", alpha=0.3, linewidth=0.5)
ax.axvline(0, color="black", alpha=0.3, linewidth=0.5)
# annotate a few exemplar ORs
for gs in ["OR5AN1", "OR51E1", "OR5P2", "OR2W3", "OR7D4", "OR1A1", "OR2W1"]:
    m = df[df["gene_symbol"] == gs]
    if len(m) == 0: continue
    r = m.iloc[0]
    ax.annotate(gs, (r["perceptual_coherence"], r["best_auc"]),
                fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("perceptual coherence (responder POM-cos − background)")
ax.set_ylabel("best AUC")
ax.set_title("(b) Perceptual coherence is the strongest predictor")
ax.legend(fontsize=9)

# (c) Per-embedding OLS coefficients: the mechanism
ax = axes[1, 0]
coef_data = {
    "Morgan": {"structural": 0.06, "perceptual": 1.03},
    "PCA-Morgan": {"structural": -0.01, "perceptual": 1.07},
    "POM": {"structural": -0.42, "perceptual": 1.68},
}
x = np.arange(3)
w = 0.4
ax.bar(x - w/2, [coef_data[e]["structural"] for e in ["Morgan", "PCA-Morgan", "POM"]],
       w, color="#d55e00", alpha=0.85, label="coef(structural coherence)")
ax.bar(x + w/2, [coef_data[e]["perceptual"] for e in ["Morgan", "PCA-Morgan", "POM"]],
       w, color="#009e73", alpha=0.85, label="coef(perceptual coherence)")
ax.axhline(0, color="black", linewidth=0.7)
ax.set_xticks(x)
ax.set_xticklabels(["Morgan", "PCA-Morgan", "POM"])
ax.set_ylabel("OLS coefficient on per-receptor AUC")
ax.set_title("(c) POM's advantage comes from perceptual coherence\nand POM actively discounts structural coherence")
ax.legend(fontsize=9)
for i, e in enumerate(["Morgan", "PCA-Morgan", "POM"]):
    for off, key, sig in [(-w/2, "structural", ""),
                          (+w/2, "perceptual", "***")]:
        v = coef_data[e][key]
        ax.text(i + off, v + (0.05 if v >= 0 else -0.12),
                f"{v:+.2f}{sig if e=='POM' or key=='perceptual' else ''}",
                ha="center", fontsize=8)

# (d) Structural vs perceptual coherence, ORs colored by class
ax = axes[1, 1]
for cls, color in CLASS_COLORS.items():
    sub = df[df["class"] == cls]
    ax.scatter(sub["structural_coherence"], sub["perceptual_coherence"],
               s=35, color=color, label=cls, alpha=0.85,
               edgecolor="white", linewidth=0.4)
ax.axhline(0, color="black", alpha=0.3, linewidth=0.5)
ax.axvline(0, color="black", alpha=0.3, linewidth=0.5)
ax.plot([-0.2, 0.9], [-0.2, 0.9], "k--", alpha=0.3, linewidth=0.7, label="y = x")
for gs in ["OR5AN1", "OR51E1", "OR5P2", "OR2W3", "OR2A7", "OR52B2",
          "OR3A3", "OR7D4", "OR1A1"]:
    m = df[df["gene_symbol"] == gs]
    if len(m) == 0: continue
    r = m.iloc[0]
    ax.annotate(gs, (r["structural_coherence"], r["perceptual_coherence"]),
                fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("structural coherence (responder Tanimoto − background)")
ax.set_ylabel("perceptual coherence (responder POM-cos − background)")
ax.set_title("(d) Receptor coherence axes: POM-only ORs cluster above the diagonal")
ax.legend(fontsize=9, loc="lower right")

plt.suptitle(
    "The predictability landscape of human olfactory receptors is shaped by responder coherence,\n"
    "and perceptual-but-not-structural coherence is what perceptual embeddings uniquely capture.",
    fontsize=11, y=1.00
)
plt.tight_layout()
out = os.path.join(DATA, "track4_optionC.png")
plt.savefig(out, dpi=140, bbox_inches="tight")
print(f"Saved {out}")
print(f"\nClass breakdown:")
print(df["class"].value_counts())

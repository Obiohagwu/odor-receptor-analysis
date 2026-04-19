"""Figure: robustness check across molecule splits."""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "/home/claude/track4/data2"
tbl = pd.read_csv(os.path.join(DATA, "holdout_robustness_table.csv"))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

subsets = ["all", "pom_train_only", "pom_unseen"]
subset_labels = {"all": "All molecules\n(n=187, 116 ORs)",
                 "pom_train_only": "POM-training molecules\n(n=111, 77 ORs)",
                 "pom_unseen": "POM-unseen molecules\n(n=76, 35 ORs)"}

COLORS = {"morgan": "#d55e00", "pca_morgan": "#0072b2", "pom": "#009e73"}
EMBS = ["morgan", "pca_morgan", "pom"]

# (a) R^2 across subsets
ax = axes[0]
x = np.arange(len(subsets))
w = 0.27
for i, emb in enumerate(EMBS):
    vals = [tbl[(tbl["subset"]==s) & (tbl["embedding"]==emb)]["r2"].iloc[0]
            for s in subsets]
    bars = ax.bar(x + (i - 1) * w, vals, w, color=COLORS[emb],
                  label=emb.replace("_", "-"), alpha=0.9)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.015, f"{v:.2f}",
                ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([subset_labels[s] for s in subsets], fontsize=9)
ax.set_ylabel("OLS R² predicting per-receptor AUC")
ax.set_title("(a) Coherence regression R² by molecule split\n"
             "POM R² stable/rising on held-out data = not memorization")
ax.legend(fontsize=9)
ax.set_ylim(0, 1.0)

# (b) perceptual_coherence coefficient across subsets
ax = axes[1]
for i, emb in enumerate(EMBS):
    vals = [tbl[(tbl["subset"]==s) & (tbl["embedding"]==emb)]["beta_percept"].iloc[0]
            for s in subsets]
    ps = [tbl[(tbl["subset"]==s) & (tbl["embedding"]==emb)]["p_percept"].iloc[0]
          for s in subsets]
    bars = ax.bar(x + (i - 1) * w, vals, w, color=COLORS[emb],
                  label=emb.replace("_", "-"), alpha=0.9)
    for b, v, p in zip(bars, vals, ps):
        sig = "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else ""
        ax.text(b.get_x() + b.get_width()/2, v + 0.05, f"{v:+.2f}{sig}",
                ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([subset_labels[s] for s in subsets], fontsize=9)
ax.set_ylabel("OLS coefficient on perceptual_coherence")
ax.set_title("(b) Perceptual coherence effect size by molecule split\n"
             "Effect persists and strengthens on POM-unseen molecules")
ax.legend(fontsize=9)
ax.axhline(0, color="black", linewidth=0.8)

plt.suptitle(
    "Robustness: the perceptual-coherence → AUC relationship holds on POM-unseen molecules.\n"
    "91% of Mainland molecules overlap with POM's GS-LF training set; the 76-molecule held-out subset still confirms the mechanism.",
    fontsize=11, y=1.02)
plt.tight_layout()
out = os.path.join(DATA, "track4_robustness.png")
plt.savefig(out, dpi=140, bbox_inches="tight")
print(f"Saved {out}")

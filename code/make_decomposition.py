"""Task 4: five-way (actually six-way) decomposition bar chart.

Plots mean per-receptor AUC for each of six embeddings laid out as a
2 x 3 grid:   rows = {unsupervised, descriptor-supervised}
              cols = {fingerprint, GNN, transformer}

  Fingerprint                GNN                     Transformer
  -----------                ---                     -----------
  Morgan, PCA-Morgan         scrambled-POM           (none)
  desc-Morgan                POM                     ChemBERTa
"""
import os, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "/workspace/track4/data2"

def load_col(csv, col):
    return pd.read_csv(os.path.join(DATA, csv))[["or_id","gene_symbol","n_responders",col]]

base   = pd.read_csv(os.path.join(DATA,"per_receptor_auc.csv"))
desc_m = load_col("per_receptor_auc_desc_morgan.csv","auc_desc_morgan")
cb     = load_col("per_receptor_auc_chemberta.csv","auc_chemberta")
scr    = load_col("per_receptor_auc_scrambled.csv","auc_pom_scrambled")

# Merge on or_id
df = base.merge(desc_m[["or_id","auc_desc_morgan"]], on="or_id")
df = df.merge(cb[["or_id","auc_chemberta"]], on="or_id")
df = df.merge(scr[["or_id","auc_pom_scrambled"]], on="or_id")
print(f"merged {len(df)} ORs")

embs = {
    "Morgan":        ("auc_morgan",        "fingerprint", "unsup"),
    "PCA-Morgan":    ("auc_pca_morgan",    "fingerprint", "unsup"),
    "scrambled-POM": ("auc_pom_scrambled", "GNN",         "unsup"),
    "desc-Morgan":   ("auc_desc_morgan",   "fingerprint", "desc"),
    "POM":           ("auc_pom",           "GNN",         "desc"),
    "ChemBERTa":     ("auc_chemberta",     "transformer", "desc"),
}
rows=[]
for name,(col,arch,sup) in embs.items():
    v = df[col].dropna()
    rows.append({"embedding":name,"arch":arch,"sup":sup,
                 "mean_auc":float(v.mean()),
                 "sem":float(v.std(ddof=1)/np.sqrt(len(v))),
                 "n":len(v)})
summary = pd.DataFrame(rows)
print(summary.to_string(index=False))
summary.to_csv(os.path.join(DATA,"track4_decomposition_summary.csv"),index=False)

# Bar chart: 3 arch groups (cols), 2 supervisions (colors)
fig, ax = plt.subplots(figsize=(9,5))
arch_order = ["fingerprint","GNN","transformer"]
sup_order  = ["unsup","desc"]
sup_colors = {"unsup":"#9ca3af","desc":"#2563eb"}
sup_labels = {"unsup":"unsupervised / scrambled","desc":"descriptor-supervised"}
BW = 0.38
xpos = np.arange(len(arch_order))

for si,sup in enumerate(sup_order):
    heights=[]; sems=[]; labels=[]
    for ai,arch in enumerate(arch_order):
        sub = summary[(summary["arch"]==arch)&(summary["sup"]==sup)]
        if len(sub)==0:
            heights.append(np.nan); sems.append(0); labels.append("")
        else:
            heights.append(sub["mean_auc"].mean())
            sems.append(sub["sem"].mean())
            labels.append(" + ".join(sub["embedding"]))
    offs = (si-0.5)*BW
    bars = ax.bar(xpos+offs, heights, BW, yerr=sems, capsize=4,
                  color=sup_colors[sup], label=sup_labels[sup],
                  edgecolor="black", linewidth=0.6)
    for b,lab,h in zip(bars,labels,heights):
        if lab and not np.isnan(h):
            ax.text(b.get_x()+b.get_width()/2, h+0.005, lab,
                    ha="center", va="bottom", fontsize=8, rotation=0)

ax.set_xticks(xpos)
ax.set_xticklabels(arch_order)
ax.set_ylabel("Mean per-receptor AUC (n=116 ORs)")
ax.set_title("POM's advantage is descriptor supervision, not architecture",
             fontsize=12)
ax.axhline(0.5, color="k", linestyle=":", linewidth=0.8, alpha=0.5)
ax.set_ylim(0.48, 0.72)
ax.legend(loc="upper left", frameon=False)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(True, axis="y", linestyle="--", alpha=0.3)
plt.tight_layout()
out = os.path.join(DATA,"track4_decomposition.png")
plt.savefig(out, dpi=200, bbox_inches="tight")
print(f"saved {out}")

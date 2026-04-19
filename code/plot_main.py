"""Final composite figure for the paper."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import false_discovery_control

DATA = "/home/claude/track4/data2"
auc = pd.read_csv(os.path.join(DATA, "per_receptor_auc.csv"))
feats = pd.read_csv(os.path.join(DATA, "or_features.csv"))
null_df = pd.read_csv(os.path.join(DATA, "per_receptor_auc_null.csv"))
tbl = pd.read_csv(os.path.join(DATA, "holdout_robustness_table.csv"))

df = auc.merge(feats, on=["or_id", "gene_symbol"], suffixes=("", "_f"))
df["best_auc"] = df[["auc_morgan", "auc_pca_morgan", "auc_pom"]].max(axis=1)
for emb in ["morgan", "pca_morgan", "pom"]:
    obs = df[f"auc_{emb}"].dropna()
    nulls = null_df[null_df["embedding"] == emb]["auc"].values
    pvals = np.array([(nulls >= v).mean() for v in obs])
    q = false_discovery_control(pvals, method="bh")
    df.loc[obs.index, f"q_{emb}"] = q

def classify(row):
    s = {e: row[f"q_{e}"] < 0.05 for e in ["morgan", "pca_morgan", "pom"]}
    if s["pom"] and not s["morgan"] and not s["pca_morgan"]: return "POM-only"
    if s["pom"] and (s["morgan"] or s["pca_morgan"]): return "all-significant"
    if not s["pom"] and (s["morgan"] or s["pca_morgan"]): return "baseline-only"
    return "none-significant"
df["class"] = df.apply(classify, axis=1)

COLORS = {"morgan": "#d55e00", "pca_morgan": "#0072b2", "pom": "#009e73"}
LABELS = {"morgan": "Morgan", "pca_morgan": "PCA-Morgan", "pom": "POM"}
CLASS_COLORS = {
    "POM-only": "#009e73",
    "all-significant": "#d55e00",
    "baseline-only": "#0072b2",
    "none-significant": "#cccccc",
}
EMBS = ["morgan", "pca_morgan", "pom"]

fig = plt.figure(figsize=(16, 18))
gs = GridSpec(4, 4, figure=fig, hspace=0.48, wspace=0.34,
              left=0.06, right=0.98, top=0.955, bottom=0.04)

# ---------- Row 1 ----------
# (a) AUC distribution obs vs null
ax = fig.add_subplot(gs[0, 0:2])
for emb in EMBS:
    vals = df[f"auc_{emb}"].dropna()
    nulls = null_df[null_df["embedding"] == emb]["auc"].values
    ax.hist(vals, bins=25, alpha=0.5, density=True, color=COLORS[emb],
            label=f"{LABELS[emb]} (mean={vals.mean():.3f})", range=(0.15, 1.02))
    ax.hist(nulls, bins=25, alpha=0.35, density=True, color=COLORS[emb],
            histtype="step", linewidth=1.2, linestyle="--", range=(0.15, 1.02))
ax.axvline(0.5, color="black", alpha=0.4, linewidth=0.7, linestyle=":")
ax.set_xlabel("per-receptor ROC-AUC")
ax.set_ylabel("density")
ax.set_title("A  |  Per-receptor prediction, observed vs permutation null", loc="left", fontsize=12)
ax.legend(fontsize=9, loc="upper right")

# (b) FDR-significant counts
ax = fig.add_subplot(gs[0, 2])
thresholds = [0.01, 0.05, 0.10]
counts = {emb: [(df[f"q_{emb}"] < t).sum() for t in thresholds] for emb in EMBS}
x = np.arange(len(thresholds)); w = 0.27
for i, emb in enumerate(EMBS):
    bars = ax.bar(x + (i - 1) * w, counts[emb], w, label=LABELS[emb],
                  color=COLORS[emb], alpha=0.9)
    for b, v in zip(bars, counts[emb]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, str(v),
                ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels([f"q<{t}" for t in thresholds])
ax.set_ylabel("N FDR-significant ORs")
ax.set_title("B  |  POM > baselines at every threshold", loc="left", fontsize=12)
ax.legend(fontsize=8)

# (c) Predictability classes as pie
ax = fig.add_subplot(gs[0, 3])
cls_order = ["POM-only", "all-significant", "baseline-only", "none-significant"]
cls_counts = [(df["class"] == c).sum() for c in cls_order]
colors = [CLASS_COLORS[c] for c in cls_order]
wedges, texts, autotexts = ax.pie(
    cls_counts, labels=cls_order, colors=colors, autopct="%d",
    startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 1},
    textprops={"fontsize": 9})
ax.set_title(f"C  |  116 ORs partitioned by significance class", loc="left", fontsize=12)

# ---------- Row 2 ----------
# (d) Predictability landscape rank-ordered
ax = fig.add_subplot(gs[1, 0:2])
ranked = df.sort_values("best_auc").reset_index(drop=True)
for cls, color in CLASS_COLORS.items():
    sub = ranked[ranked["class"] == cls]
    ax.scatter(sub.index, sub["best_auc"], s=22, color=color,
               label=f"{cls} (n={len(sub)})", alpha=0.9,
               edgecolor="white", linewidth=0.3)
ax.axhline(0.5, color="black", alpha=0.4, linewidth=0.7, linestyle=":")
ax.set_xlabel("OR rank (ascending best AUC)")
ax.set_ylabel("best AUC across embeddings")
ax.set_title("D  |  Predictability landscape of 116 human ORs", loc="left", fontsize=12)
ax.legend(fontsize=9, loc="upper left")

# (e) Structural vs perceptual coherence, colored by class
ax = fig.add_subplot(gs[1, 2:4])
for cls, color in CLASS_COLORS.items():
    sub = df[df["class"] == cls]
    ax.scatter(sub["structural_coherence"], sub["perceptual_coherence"],
               s=42, color=color, label=cls, alpha=0.85,
               edgecolor="white", linewidth=0.4)
ax.plot([-0.2, 0.9], [-0.2, 0.9], "k--", alpha=0.3, linewidth=0.7, label="y=x")
ax.axhline(0, color="black", alpha=0.3, linewidth=0.5)
ax.axvline(0, color="black", alpha=0.3, linewidth=0.5)
# Annotate exemplars
for gs_label in ["OR5AN1", "OR51E1", "OR5P2", "OR5P3", "OR2W3", "OR2A7",
                 "OR52B2", "OR3A3", "OR7D4", "OR1A1", "OR2W1", "OR1D2"]:
    m = df[df["gene_symbol"] == gs_label]
    if len(m) == 0: continue
    r = m.iloc[0]
    ax.annotate(gs_label, (r["structural_coherence"], r["perceptual_coherence"]),
                fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("structural coherence  (responder Tanimoto − background)")
ax.set_ylabel("perceptual coherence  (responder POM-cos − background)")
ax.set_title("E  |  POM-only ORs cluster above the diagonal", loc="left", fontsize=12)
ax.legend(fontsize=9, loc="lower right")

# ---------- Row 3: mechanism (coefficients + robustness) ----------
# (f) OLS coefficients per embedding, full panel
ax = fig.add_subplot(gs[2, 0:2])
coef_data = {
    "Morgan": {"struct": 0.057, "percept": 1.030},
    "PCA-Morgan": {"struct": -0.009, "percept": 1.067},
    "POM": {"struct": -0.418, "percept": 1.684},
}
pvals = {
    "Morgan": {"struct": 0.72, "percept": 7.9e-5},
    "PCA-Morgan": {"struct": 0.96, "percept": 4.1e-5},
    "POM": {"struct": 0.003, "percept": 1.3e-12},
}
x = np.arange(3); w = 0.38
for i, (lab, key) in enumerate([("coef(structural)", "struct"),
                                 ("coef(perceptual)", "percept")]):
    vals = [coef_data[e][key] for e in ["Morgan", "PCA-Morgan", "POM"]]
    ps = [pvals[e][key] for e in ["Morgan", "PCA-Morgan", "POM"]]
    color = "#d55e00" if key == "struct" else "#009e73"
    bars = ax.bar(x + (i - 0.5) * w, vals, w, color=color, alpha=0.85, label=lab)
    for b, v, p in zip(bars, vals, ps):
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        offset = 0.05 if v >= 0 else -0.15
        ax.text(b.get_x() + b.get_width() / 2, v + offset,
                f"{v:+.2f}{sig}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(["Morgan", "PCA-Morgan", "POM"])
ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylabel("OLS coefficient on per-receptor AUC")
ax.set_title("F  |  POM regressions: perceptual coherence dominates", loc="left", fontsize=12)
ax.legend(fontsize=9)

# (g) robustness: β(perceptual) across subsets
ax = fig.add_subplot(gs[2, 2:4])
subsets = ["all", "pom_train_only", "pom_unseen"]
subset_labels = ["All (n=187)", "POM-train (n=111)", "POM-unseen (n=76)"]
xs = np.arange(3); w = 0.27
for i, emb in enumerate(EMBS):
    vals = [tbl[(tbl["subset"] == s) & (tbl["embedding"] == emb)]["beta_percept"].iloc[0]
            for s in subsets]
    ps = [tbl[(tbl["subset"] == s) & (tbl["embedding"] == emb)]["p_percept"].iloc[0]
          for s in subsets]
    bars = ax.bar(xs + (i - 1) * w, vals, w, color=COLORS[emb], alpha=0.9,
                  label=LABELS[emb])
    for b, v, p in zip(bars, vals, ps):
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:+.2f}{sig}",
                ha="center", fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels(subset_labels, fontsize=9)
ax.set_ylabel("β(perceptual coherence)")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("G  |  Effect size persists on POM-unseen molecules (not memorization)",
             loc="left", fontsize=12)
ax.legend(fontsize=8)

# ---------- Row 4: responder visualization (4 ORs x 2 spaces) ----------
from sklearn.decomposition import PCA
R = np.load(os.path.join(DATA, "R_bin.npy"))
mols = pd.read_csv(os.path.join(DATA, "molecules.csv"))
receptors = pd.read_csv(os.path.join(DATA, "receptors.csv"))
X_morgan = np.load(os.path.join(DATA, "X_morgan.npy")).astype(np.int8)
X_pom = np.load(os.path.join(DATA, "X_pom.npy")).astype(np.float32)
inter = X_morgan @ X_morgan.T
a = X_morgan.sum(axis=1, keepdims=True); b = a.T
T_morgan = inter / np.maximum(a + b - inter, 1)
T_pom = X_pom @ X_pom.T
Z_morgan = PCA(n_components=2).fit_transform(X_morgan.astype(np.float32))
Z_pom = PCA(n_components=2).fit_transform(X_pom)

exemplars = [
    ("OR5AN1", "all-sig (musk)"),
    ("OR2A7",  "all-sig (fatty acid)"),
    ("OR5P3",  "POM-only (aromatic esters)"),
    ("OR3A3",  "POM-only (aromatics)"),
]

for col_i, (gs_name, label) in enumerate(exemplars):
    j = receptors.index[receptors["gene_symbol"] == gs_name][0]
    col_vals = R[:, j]
    resp = np.where(col_vals == 1)[0]
    nonresp = np.where(col_vals == 0)[0]
    rr_m = T_morgan[np.ix_(resp, resp)].copy(); np.fill_diagonal(rr_m, np.nan)
    rr_p = T_pom[np.ix_(resp, resp)].copy(); np.fill_diagonal(rr_p, np.nan)
    mean_m = np.nanmean(rr_m); mean_p = np.nanmean(rr_p)

    # Combine both spaces side-by-side inside one gridspec cell
    ax = fig.add_subplot(gs[3, col_i])
    # Split into two halves horizontally using twin axes approach: just show POM view
    # for compactness in the composite; full 2-space figure saved separately.
    ax.scatter(Z_pom[nonresp, 0], Z_pom[nonresp, 1], c="#dddddd", s=12, alpha=0.6)
    ax.scatter(Z_pom[resp, 0], Z_pom[resp, 1], c="#009e73", s=80,
               edgecolor="black", linewidth=0.6, zorder=5)
    for ri in resp:
        nm = mols.iloc[ri]["name"][:14]
        ax.annotate(nm, (Z_pom[ri, 0], Z_pom[ri, 1]),
                    fontsize=6.5, xytext=(3, 3), textcoords="offset points")
    ax.set_title(f"{gs_name}  —  {label}\nTan̄={mean_m:.2f}  POM-cos̄={mean_p:.2f}",
                 fontsize=9.5)
    ax.set_xlabel("POM PC1", fontsize=8)
    if col_i == 0:
        ax.set_ylabel("POM PC2", fontsize=8)
        # Put row H label as super-title on the row
        ax.text(-0.15, 1.25,
                "H  |  Responder sets in POM PCA space. POM-only ORs (right) have responders with low Tanimoto but high POM-cosine.",
                transform=ax.transAxes, fontsize=11, ha="left", va="bottom",
                fontweight="normal")

# Title bar for row 4 - put title on the leftmost subplot instead
# (removed overlapping caption)

plt.suptitle(
    "The predictability landscape of the human olfactory receptor panel is shaped by responder coherence,\n"
    "and perceptual coherence is the dominant factor captured uniquely by perception-trained embeddings.",
    fontsize=12, y=0.995)

out = os.path.join(DATA, "track4_MAIN.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved {out}")

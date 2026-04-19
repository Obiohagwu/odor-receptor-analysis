"""
FINAL AUDIT: rebuild every numerical claim in both papers from raw data.
Reports PASS/FAIL for each check. Also surfaces methodological inconsistencies.
"""
import os, warnings, re
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu, wilcoxon, spearmanr
import statsmodels.api as sm

BASE = "/home/claude/track4"

def check(label, claimed, actual, tol=0.01):
    """Tol in absolute units."""
    if isinstance(claimed, (int,)):
        ok = (claimed == actual)
    else:
        ok = abs(claimed - actual) <= tol
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {label}: claim={claimed}, actual={actual}")
    return ok

print("="*78)
print("SECTION 1: PAPER 1 (TRACK 4, HUMAN) AUDIT")
print("="*78)

# Reload human matrix to verify from source
df_raw = pd.read_csv(f"{BASE}/M2OR/M2OR_20230428.csv", sep=";", index_col=0, low_memory=False)
human = df_raw[df_raw["species"].str.lower().str.contains("homo sapiens", na=False)].copy()
mono = human[human["Mixture"].fillna("").str.lower() == "mono"]
wt = mono[mono["Mutation"].isna()].copy()
mut_pat = re.compile(r"_([A-Z]\d+[A-Z]|Indel|del|ins)", re.IGNORECASE)
wt = wt[~wt["Gene ID"].fillna("").apply(lambda g: bool(mut_pat.search(g)))]
wt = wt.dropna(subset=["Gene ID","InChI Key"])
wt["Responsive"] = pd.to_numeric(wt["Responsive"], errors="coerce")
wt = wt.dropna(subset=["Responsive"])
wt["Responsive"] = wt["Responsive"].astype(int)

R_h = np.load(f"{BASE}/data2/R_bin.npy")
auc_h = pd.read_csv(f"{BASE}/data2/per_receptor_auc.csv")
feats_h = pd.read_csv(f"{BASE}/data2/or_features.csv")
null_h = pd.read_csv(f"{BASE}/data2/per_receptor_auc_null.csv")

# Recompute human q-values from null
for e in ["morgan","pca_morgan","pom"]:
    obs = auc_h[f"auc_{e}"].dropna()
    n = null_h[null_h["embedding"]==e]["auc"].values
    p = np.array([(n>=v).mean() for v in obs])
    q = false_discovery_control(p, method="bh")
    auc_h.loc[obs.index, f"q_{e}"] = q

print("\n--- Matrix and panel counts ---")
check("Human WT mono rows", 26201, len(wt))  # claim from paper 1
check("Human matrix mols", 187, R_h.shape[0])
check("Human matrix ORs", 168, R_h.shape[1])
check("Human analysis panel (>=3 resp, >=10 non-resp)", 116, 
      (((R_h==1).sum(axis=0) >= 3) & ((R_h==0).sum(axis=0) >= 10)).sum())
check("Human measured pairs (density claim 29.9%)", 9405, int((R_h != -1).sum()))
density = (R_h != -1).sum() / R_h.size * 100
check("Human density %", 29.9, density, tol=0.1)
check("Human responsive cells", 942, int((R_h==1).sum()))
base_rate = (R_h==1).sum() / (R_h!=-1).sum() * 100
check("Human responsive base rate %", 10.0, base_rate, tol=0.1)

print("\n--- FDR counts (q<0.05) ---")
for e in ["morgan","pca_morgan","pom"]:
    n_sig = (auc_h[f"q_{e}"] < 0.05).sum()
    claim = {"morgan":11, "pca_morgan":13, "pom":28}[e]
    check(f"Human {e} q<0.05", claim, n_sig)

print("\n--- Class partition ---")
cond_pom = auc_h["q_pom"] < 0.05
cond_base = (auc_h["q_morgan"]<0.05) | (auc_h["q_pca_morgan"]<0.05)
check("POM+baseline", 11, int((cond_pom & cond_base).sum()))
check("POM-only", 17, int((cond_pom & ~cond_base).sum()))
check("baseline-only", 3, int((~cond_pom & cond_base).sum()))
check("none-significant", 85, int((~cond_pom & ~cond_base).sum()))

print("\n--- Mean AUCs ---")
for e in ["morgan","pca_morgan","pom"]:
    m = auc_h[f"auc_{e}"].mean()
    claim = {"morgan":0.564, "pca_morgan":0.588, "pom":0.629}[e]
    check(f"Human mean {e} AUC", claim, m, tol=0.002)

print("\n--- Coherence backgrounds ---")
X_h_morgan = np.load(f"{BASE}/data2/X_morgan.npy").astype(np.int8)
inter_h = X_h_morgan @ X_h_morgan.T
a_h = X_h_morgan.sum(axis=1, keepdims=True); b_h = a_h.T
T_h = inter_h / np.maximum(a_h+b_h-inter_h, 1).astype(float)
np.fill_diagonal(T_h, np.nan)
check("Human Morgan Tanimoto background", 0.148, float(np.nanmean(T_h)), tol=0.003)

X_h_pom = np.load(f"{BASE}/data2/X_pom.npy").astype(np.float32)
T_p_h = X_h_pom @ X_h_pom.T
np.fill_diagonal(T_p_h, np.nan)
check("Human POM cosine background", 0.544, float(np.nanmean(T_p_h)), tol=0.005)

print("\n--- Mean coherences ---")
check("Human mean structural coherence", 0.021, feats_h["structural_coherence"].mean(), tol=0.002)
check("Human mean perceptual coherence", 0.034, feats_h["perceptual_coherence"].mean(), tol=0.002)

print("\n--- Regression (paper 1) ---")
ann = pd.read_csv(f"{BASE}/data2/analysis_with_class.csv") if os.path.exists(f"{BASE}/data2/analysis_with_class.csv") else None
if ann is not None:
    df = auc_h.merge(feats_h, on=["or_id","gene_symbol"], suffixes=("","_f")).merge(
        ann[["or_id","is_class_I"]], on="or_id")
    df["log_n_responders"] = np.log(df["n_responders"])
    X_cols = ["log_n_responders","structural_coherence","perceptual_coherence","is_class_I"]
    sub = df[X_cols + ["auc_pom"]].dropna()
    fit = sm.OLS(sub["auc_pom"], sm.add_constant(sub[X_cols])).fit()
    check("Human POM OLS R²", 0.53, fit.rsquared, tol=0.01)
    check("Human β(perceptual)", 1.70, fit.params["perceptual_coherence"], tol=0.05)
    check("Human β(structural)", -0.39, fit.params["structural_coherence"], tol=0.05)

print("\n--- Descriptor-supervised Morgan ---")
auc_desc = pd.read_csv(f"{BASE}/data2/per_receptor_auc_desc_morgan.csv")
check("Descriptor-Morgan mean AUC", 0.614, auc_desc["auc_desc_morgan"].mean(), tol=0.003)

print()
print("="*78)
print("SECTION 2: PAPER 2 (TRACK 5, CROSS-SPECIES) AUDIT")
print("="*78)

# Rebuild mouse from source
mouse = df_raw[df_raw["species"].str.lower().str.contains("mus musculus", na=False)].copy()
m_mono = mouse[mouse["Mixture"].fillna("").str.lower() == "mono"]
m_wt = m_mono[m_mono["Mutation"].isna()].copy()
m_wt = m_wt[~m_wt["Gene ID"].fillna("").apply(lambda g: bool(mut_pat.search(g)))]
m_wt = m_wt.dropna(subset=["Gene ID","InChI Key"])
m_wt["Responsive"] = pd.to_numeric(m_wt["Responsive"], errors="coerce")
m_wt = m_wt.dropna(subset=["Responsive"])
m_wt["Responsive"] = m_wt["Responsive"].astype(int)

R_m = np.load(f"{BASE}/data_mouse/R_bin.npy")
auc_m = pd.read_csv(f"{BASE}/data_mouse/per_receptor_auc.csv")
feats_m = pd.read_csv(f"{BASE}/data_mouse/or_features.csv")
null_m = pd.read_csv(f"{BASE}/data_mouse/per_receptor_auc_null.csv")

print("\n--- Mouse matrix and panel ---")
check("Mouse WT mono rows", 21995, len(m_wt))
check("Mouse matrix mols", 166, R_m.shape[0])
check("Mouse matrix ORs", 68, R_m.shape[1])
check("Mouse analysis panel", 52,
      (((R_m==1).sum(axis=0) >= 3) & ((R_m==0).sum(axis=0) >= 10)).sum())
check("Mouse measured pairs", 5594, int((R_m != -1).sum()))
m_density = (R_m != -1).sum() / R_m.size * 100
check("Mouse density %", 49.6, m_density, tol=0.1)
check("Mouse responsive cells", 390, int((R_m==1).sum()))
m_base = (R_m==1).sum() / (R_m!=-1).sum() * 100
check("Mouse base rate %", 7.0, m_base, tol=0.1)

print("\n--- Mouse FDR counts ---")
for e in ["morgan","pca_morgan","pom"]:
    obs = auc_m[f"auc_{e}"].dropna()
    n = null_m[null_m["embedding"]==e]["auc"].values
    p = np.array([(n>=v).mean() for v in obs])
    q = false_discovery_control(p, method="bh")
    auc_m.loc[obs.index, f"q_{e}"] = q
check("Mouse morgan q<0.05", 39, (auc_m["q_morgan"]<0.05).sum())
check("Mouse pca_morgan q<0.05", 41, (auc_m["q_pca_morgan"]<0.05).sum())
check("Mouse pom q<0.05", 47, (auc_m["q_pom"]<0.05).sum())

pct_human = (auc_h["q_pom"]<0.05).mean()*100
pct_mouse = (auc_m["q_pom"]<0.05).mean()*100
check("% human POM-sig", 24, int(round(pct_human)))
check("% mouse POM-sig", 90, int(round(pct_mouse)))

print("\n--- Mouse mean AUCs ---")
check("Mouse mean Morgan AUC", 0.800, auc_m["auc_morgan"].mean(), tol=0.003)
check("Mouse mean POM AUC", 0.850, auc_m["auc_pom"].mean(), tol=0.003)

print("\n--- Mouse class partition ---")
cond_pom_m = auc_m["q_pom"] < 0.05
cond_base_m = (auc_m["q_morgan"]<0.05) | (auc_m["q_pca_morgan"]<0.05)
check("Mouse POM+baseline", 41, int((cond_pom_m & cond_base_m).sum()))
check("Mouse POM-only", 6, int((cond_pom_m & ~cond_base_m).sum()))
check("Mouse baseline-only", 0, int((~cond_pom_m & cond_base_m).sum()))
check("Mouse none-significant", 5, int((~cond_pom_m & ~cond_base_m).sum()))

print("\n--- Mouse coherence backgrounds ---")
X_m_morgan = np.load(f"{BASE}/data_mouse/X_morgan.npy").astype(np.int8)
inter_m = X_m_morgan @ X_m_morgan.T
a_m = X_m_morgan.sum(axis=1, keepdims=True); b_m = a_m.T
T_m = inter_m / np.maximum(a_m+b_m-inter_m, 1).astype(float)
np.fill_diagonal(T_m, np.nan)
check("Mouse Morgan Tanimoto background", 0.130, float(np.nanmean(T_m)), tol=0.003)

X_m_pom = np.load(f"{BASE}/data_mouse/X_pom.npy").astype(np.float32)
T_p_m = X_m_pom @ X_m_pom.T
np.fill_diagonal(T_p_m, np.nan)
check("Mouse POM cosine background", 0.541, float(np.nanmean(T_p_m)), tol=0.005)

print("\n--- Mouse mean coherences ---")
check("Mouse mean structural coherence", 0.226, feats_m["structural_coherence"].mean(), tol=0.002)
check("Mouse mean perceptual coherence", 0.191, feats_m["perceptual_coherence"].mean(), tol=0.002)

print("\n--- Mouse regression ---")
dfm = auc_m.merge(feats_m, on=["or_id","gene_symbol"], suffixes=("","_f"))
dfm["log_n_responders"] = np.log(dfm["n_responders"])
X_cols = ["log_n_responders","structural_coherence","perceptual_coherence"]
sub_m = dfm[X_cols + ["auc_pom"]].dropna()
fit_m = sm.OLS(sub_m["auc_pom"], sm.add_constant(sub_m[X_cols])).fit()
check("Mouse POM OLS R²", 0.62, fit_m.rsquared, tol=0.01)
check("Mouse β(structural)", -0.18, fit_m.params["structural_coherence"], tol=0.05)
check("Mouse β(perceptual)", +1.02, fit_m.params["perceptual_coherence"], tol=0.05)

print("\n--- Mann-Whitney tests ---")
_, p_struct = mannwhitneyu(feats_h["structural_coherence"].dropna(),
                            feats_m["structural_coherence"].dropna(),
                            alternative="less")
_, p_percept = mannwhitneyu(feats_h["perceptual_coherence"].dropna(),
                             feats_m["perceptual_coherence"].dropna(),
                             alternative="less")
_, p_auc_pool = mannwhitneyu(auc_h["auc_pom"].dropna(),
                              auc_m["auc_pom"].dropna(),
                              alternative="less")
print(f"  MW structural coherence: p = {p_struct:.2e} (claim < 3e-14)")
print(f"  MW perceptual coherence: p = {p_percept:.2e} (claim < 3e-14)")
print(f"  MW AUC pooled:           p = {p_auc_pool:.2e} (claim 8e-14)")

print("\n--- Single-source ---")
auc_hml = pd.read_csv(f"{BASE}/data_single_source/mainland_only/per_receptor_auc.csv")
auc_mjn = pd.read_csv(f"{BASE}/data_single_source/jones_only/per_receptor_auc.csv")
check("Mainland-only analysis panel size", 86, len(auc_hml))
check("Jones-only analysis panel size", 13, len(auc_mjn))
check("Mainland-only mean POM AUC", 0.595, auc_hml["auc_pom"].mean(), tol=0.003)
check("Jones-only mean POM AUC", 0.761, auc_mjn["auc_pom"].mean(), tol=0.003)
_, p_ss = mannwhitneyu(auc_hml["auc_pom"].dropna(), auc_mjn["auc_pom"].dropna(), alternative="less")
print(f"  MW AUC single-source: p = {p_ss:.2e} (claim 5e-4)")

print("\n--- Cross-species shared molecules ---")
mols_h = pd.read_csv(f"{BASE}/data2/molecules.csv")
mols_m = pd.read_csv(f"{BASE}/data_mouse/molecules.csv")
shared = set(mols_h["inchikey"]) & set(mols_m["inchikey"])
check("Shared molecule count", 91, len(shared))

print("\n--- Orthologs ---")
rbh = pd.read_csv(f"{BASE}/data_ortholog/reciprocal_best_hits.csv")
check("Total RBH pairs", 35, len(rbh))
check("RBH >=80% identity", 12, int((rbh["identity"]>=0.80).sum()))
check("RBH 60-80% identity", 16, int(((rbh["identity"]>=0.60)&(rbh["identity"]<0.80)).sum()))
check("RBH 40-60% identity", 7, int(((rbh["identity"]>=0.40)&(rbh["identity"]<0.60)).sum()))
check("RBH <40% identity", 0, int((rbh["identity"]<0.40).sum()))

ortho = pd.read_csv(f"{BASE}/data_ortholog/orthologous_pair_comparison.csv")
ortho = ortho[ortho["h_auc_pom"].notna() & ortho["m_auc_pom"].notna()]
check("Analysis-panel orthologous pairs", 18, len(ortho))
check("Mouse>human pairs", 15, int((ortho["m_auc_pom"] > ortho["h_auc_pom"]).sum()))

_, p_w = wilcoxon(ortho["m_auc_pom"], ortho["h_auc_pom"], alternative="greater")
print(f"  Wilcoxon paired p-value: {p_w:.3e} (claim 4e-4)")

auc_diff = ortho["m_auc_pom"] - ortho["h_auc_pom"]
struct_diff = ortho["m_struct_coh"] - ortho["h_struct_coh"]
percept_diff = ortho["m_percept_coh"] - ortho["h_percept_coh"]
resp_diff = ortho["m_n_resp"] - ortho["h_n_resp"]
rho_s, ps = spearmanr(struct_diff, auc_diff)
rho_p, pp = spearmanr(percept_diff, auc_diff)
rho_r, pr = spearmanr(resp_diff, auc_diff)
check("AUC-vs-struct-gap ρ", 0.54, rho_s, tol=0.01)
check("AUC-vs-percept-gap ρ", 0.55, rho_p, tol=0.01)
check("AUC-vs-resp-count-gap ρ", -0.21, rho_r, tol=0.01)

# Class transitions
n_h_none_to_m_pbmb = ((ortho["h_class"]=="none") & (ortho["m_class"]=="POM+baseline")).sum()
n_h_none = (ortho["h_class"]=="none").sum()
check("Human-none orthologs count", 12, int(n_h_none))
check("Human-none → mouse POM+baseline", 10, int(n_h_none_to_m_pbmb))

print("\n--- Session 1 → 2 → 3 consistency (paper 1 to paper 2) ---")
# Does paper 1's "mean POM AUC = 0.629" match the human mean in paper 2's table?
check("Human POM AUC consistency between papers", 0.629, auc_h["auc_pom"].mean(), tol=0.002)

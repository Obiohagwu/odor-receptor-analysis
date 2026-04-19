"""Recompute per-receptor AUCs, null distribution, coherence features,
and class assignment using the deduped R_bin.

Embeddings are unchanged (per-molecule) — only R_bin changed.
"""
import os, warnings, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import false_discovery_control

DATA = "/workspace/track4/data2"
C, N_FOLDS, N_NULL = 1.0, 5, 50
MIN_POS, MIN_NEG = 3, 10
RNG = np.random.default_rng(42)

def cv_auc(X, y, seed=0):
    n_pos = int(y.sum()); n_neg = len(y) - n_pos
    if n_pos < 2 or n_neg < 2: return np.nan
    k = min(N_FOLDS, n_pos, n_neg)
    if k < 3: return np.nan
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    for tr, te in skf.split(X, y):
        m = LogisticRegression(C=C, penalty="l2", solver="liblinear",
                               max_iter=500, class_weight="balanced")
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    ok = ~np.isnan(oof)
    return float(roc_auc_score(y[ok], oof[ok]))

print("Loading...")
R = np.load(f"{DATA}/R_bin.npy")
rec = pd.read_csv(f"{DATA}/receptors.csv")
rec_ann = pd.read_csv(f"{DATA}/receptors_annotated.csv")
mols = pd.read_csv(f"{DATA}/molecules.csv")

# Load + normalize embeddings
embeddings = {}
for key, fn in [("morgan","X_morgan.npy"),("pca_morgan","X_pca_morgan.npy"),
                ("pom","X_pom.npy"),("desc_morgan","X_desc_morgan.npy"),
                ("pom_scrambled","X_pom_scrambled.npy"),("chemberta","X_chemberta.npy")]:
    X = np.load(f"{DATA}/{fn}").astype(np.float32)
    if key == "morgan":
        n = np.linalg.norm(X, axis=1, keepdims=True); n[n==0]=1.0
        X = X / n
    embeddings[key] = X
print(f"R_bin: {R.shape}  receptors: {len(rec)}  embeddings: {list(embeddings.keys())}")

# ---------- 1. Per-receptor AUC (all embeddings) ----------
print("\n[1] Per-receptor AUC, all embeddings")
t0 = time.time()
records = []
or_id_to_col = {}
for j in range(R.shape[1]):
    col = R[:, j]; mask = col != -1
    y = col[mask].astype(int)
    n_pos = int(y.sum()); n_neg = int((y==0).sum())
    if n_pos < MIN_POS or n_neg < MIN_NEG: continue
    oid = rec.iloc[j]["or_id"]
    or_id_to_col[oid] = j
    row = {"or_id": oid, "gene_symbol": rec.iloc[j]["gene_symbol"],
           "n_tests": int(mask.sum()), "n_responders": n_pos,
           "responder_rate": n_pos/mask.sum()}
    for key, X in embeddings.items():
        row[f"auc_{key}"] = cv_auc(X[mask], y)
    records.append(row)
df = pd.DataFrame(records)
print(f"  n={len(df)}  time={time.time()-t0:.1f}s")

# Primary 3-embedding file (matches original schema)
df[["or_id","gene_symbol","n_tests","n_responders","responder_rate",
    "auc_morgan","auc_pca_morgan","auc_pom"]].to_csv(
    f"{DATA}/per_receptor_auc.csv", index=False)
df[["or_id","gene_symbol","n_responders","auc_desc_morgan"]].to_csv(
    f"{DATA}/per_receptor_auc_desc_morgan.csv", index=False)
df[["or_id","gene_symbol","n_responders","auc_chemberta"]].to_csv(
    f"{DATA}/per_receptor_auc_chemberta.csv", index=False)
df[["or_id","gene_symbol","n_responders"]].assign(
    auc_pom_scrambled=df["auc_pom_scrambled"]).to_csv(
    f"{DATA}/per_receptor_auc_scrambled.csv", index=False)

# ---------- 2. Null distribution (Morgan/PCA/POM on top-quartile n_responders) ----------
print("\n[2] Null distribution (50 shuffles × top-quartile ORs)")
t1 = time.time()
top = df.nlargest(min(60, len(df)//4 + 1), "n_responders")
null_rows = []
for s in range(N_NULL):
    perm = np.random.default_rng(42+s)
    for _, orow in top.iterrows():
        j = or_id_to_col[orow["or_id"]]
        col = R[:, j]; mask = col != -1
        y = col[mask].astype(int)
        y_sh = perm.permutation(y)
        for key in ["morgan","pca_morgan","pom"]:
            auc = cv_auc(embeddings[key][mask], y_sh, seed=s)
            if not np.isnan(auc):
                null_rows.append({"shuffle":s,"or_id":orow["or_id"],
                                  "embedding":key,"auc":auc})
null_df = pd.DataFrame(null_rows)
null_df.to_csv(f"{DATA}/per_receptor_auc_null.csv", index=False)
print(f"  n={len(null_df)}  per-emb={dict(null_df.groupby('embedding').size())}  time={time.time()-t1:.1f}s")

# ---------- 3. FDR, class partition ----------
print("\n[3] FDR-corrected significance + 4-class partition")
for emb in ["morgan","pca_morgan","pom"]:
    vnull = null_df[null_df["embedding"]==emb]["auc"].values
    pvals = np.array([(vnull >= v).mean() for v in df[f"auc_{emb}"]])
    df[f"q_{emb}"] = false_discovery_control(pvals, method="bh")
pom_sig = df.q_pom<0.05
base_sig = (df.q_morgan<0.05)|(df.q_pca_morgan<0.05)
df["sig_class"] = np.select([pom_sig&base_sig, pom_sig, base_sig],
                            ["POM+baseline","POM-only","baseline-only"], default="none")
print(f"  q<0.05: morgan={(df.q_morgan<0.05).sum()}  pca={(df.q_pca_morgan<0.05).sum()}  pom={(df.q_pom<0.05).sum()}")
print(f"  POM+baseline={(df['sig_class']=='POM+baseline').sum()}  "
      f"POM-only={(df['sig_class']=='POM-only').sum()}  "
      f"baseline-only={(df['sig_class']=='baseline-only').sum()}  "
      f"none={(df['sig_class']=='none').sum()}")

# ---------- 4. Coherence features ----------
print("\n[4] Coherence features")
X_m_raw = np.load(f"{DATA}/X_morgan.npy").astype(np.int8)
X_pom_n = embeddings["pom"]
def tanimoto(A,B):
    inter = A @ B.T
    a = A.sum(axis=1,keepdims=True); b = B.sum(axis=1,keepdims=True).T
    return inter / np.maximum(a+b-inter, 1)
T_m = tanimoto(X_m_raw, X_m_raw); np.fill_diagonal(T_m, np.nan)
T_p = X_pom_n @ X_pom_n.T; np.fill_diagonal(T_p, np.nan)
bg_m = float(np.nanmean(T_m)); bg_p = float(np.nanmean(T_p))
print(f"  background Morgan Tanimoto={bg_m:.4f}   POM cosine={bg_p:.4f}")

feat_rows = []
for _, r in df.iterrows():
    j = or_id_to_col[r["or_id"]]
    col = R[:, j]; mask = col != -1
    y = col[mask].astype(int)
    mol_i = np.where(mask)[0]
    resp = mol_i[y == 1]
    nonresp = mol_i[y == 0]
    if len(resp) >= 2:
        rt = T_m[np.ix_(resp, resp)].copy(); np.fill_diagonal(rt, np.nan)
        rp = T_p[np.ix_(resp, resp)].copy(); np.fill_diagonal(rp, np.nan)
        rt_mean = float(np.nanmean(rt)); rp_mean = float(np.nanmean(rp))
    else:
        rt_mean = rp_mean = np.nan
    if len(nonresp) >= 2:
        nr = T_m[np.ix_(nonresp, nonresp)].copy(); np.fill_diagonal(nr, np.nan)
        np_mean = float(np.nanmean(nr))
        npp = T_p[np.ix_(nonresp, nonresp)].copy(); np.fill_diagonal(npp, np.nan)
        np_pom = float(np.nanmean(npp))
    else:
        np_mean = np_pom = np.nan
    sc = rt_mean - bg_m if not np.isnan(rt_mean) else np.nan
    pc = rp_mean - bg_p if not np.isnan(rp_mean) else np.nan
    H = 0.0
    p = (y==1).mean()
    if 0 < p < 1:
        H = float(-p*np.log(p) - (1-p)*np.log(1-p))
    feat_rows.append({
        "or_id": r["or_id"], "gene_symbol": r["gene_symbol"],
        "n_tests": int(r["n_tests"]), "n_responders": int(r["n_responders"]),
        "responder_rate": r["responder_rate"], "response_entropy": H,
        "resp_tanimoto_mean": rt_mean, "nonresp_tanimoto_mean": np_mean,
        "structural_coherence": sc,
        "resp_pom_cos_mean": rp_mean, "nonresp_pom_cos_mean": np_pom,
        "perceptual_coherence": pc,
        "struct_percept_dissociation": (pc - sc) if not np.isnan(sc) and not np.isnan(pc) else np.nan,
    })
feats = pd.DataFrame(feat_rows)
feats.to_csv(f"{DATA}/or_features.csv", index=False)
print(f"  saved or_features.csv  n={len(feats)}")

# ---------- 5. analysis_with_class.csv ----------
print("\n[5] analysis_with_class.csv")
# Merge AUC, features, class info (I/II from annotated)
mer = df.merge(feats, on=["or_id","gene_symbol","n_tests","n_responders","responder_rate"],
               how="left", suffixes=("","_f"))
mer = mer.merge(rec_ann[["or_id","family","class"]].rename(columns={"class":"or_class"}),
                on="or_id", how="left")
mer["log_n_responders"] = np.log(mer["n_responders"])
mer["is_class_I"] = (mer["or_class"]=="I").astype(int)
mer.to_csv(f"{DATA}/analysis_with_class.csv", index=False)
print(f"  saved analysis_with_class.csv  Class-I rows: {mer.is_class_I.sum()}  total: {len(mer)}")

# ---------- 6. Summary AUCs for comparison ----------
print("\n[6] Mean AUC summary (new deduped panel)")
for key in embeddings.keys():
    v = df[f"auc_{key}"].dropna()
    print(f"  {key:18s}  n={len(v):3d}  mean={v.mean():.4f}  median={v.median():.4f}")

print("\nDone.")

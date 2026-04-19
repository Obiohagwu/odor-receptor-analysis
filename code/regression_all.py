"""Rerun coherence regression across all six embeddings.
Output: data2/predictability_regression_all.csv (β, SE, p per embedding x feature)."""
import os, numpy as np, pandas as pd
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore")

DATA = "/workspace/track4/data2"
feats = pd.read_csv(os.path.join(DATA,"or_features.csv"))
ann   = pd.read_csv(os.path.join(DATA,"analysis_with_class.csv"))

# Collect AUC columns from the four source files
base   = pd.read_csv(os.path.join(DATA,"per_receptor_auc.csv"))
dm     = pd.read_csv(os.path.join(DATA,"per_receptor_auc_desc_morgan.csv"))[["or_id","auc_desc_morgan"]]
cb     = pd.read_csv(os.path.join(DATA,"per_receptor_auc_chemberta.csv"))[["or_id","auc_chemberta"]]
sc     = pd.read_csv(os.path.join(DATA,"per_receptor_auc_scrambled.csv"))[["or_id","auc_pom_scrambled"]]
df = base.merge(dm,on="or_id").merge(cb,on="or_id").merge(sc,on="or_id")
df = df.merge(feats, on=["or_id","gene_symbol"], suffixes=("","_f"))
df = df.merge(ann[["or_id","is_class_I"]], on="or_id")
df["log_n_responders"] = np.log(df["n_responders"])

X_cols = ["log_n_responders","structural_coherence","perceptual_coherence","is_class_I"]
emb_cols = ["auc_morgan","auc_pca_morgan","auc_pom_scrambled",
            "auc_desc_morgan","auc_chemberta","auc_pom"]

print("=== OLS (4 features) per embedding ===")
rows = []
for e in emb_cols:
    sub = df[X_cols+[e]].dropna()
    fit = sm.OLS(sub[e], sm.add_constant(sub[X_cols])).fit()
    print(f"\n{e}  n={int(fit.nobs)}  R²={fit.rsquared:.3f}")
    for name in fit.params.index:
        c=fit.params[name]; p=fit.pvalues[name]; se=fit.bse[name]
        sig = "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else ""
        print(f"   {name:26s} {c:+.4f} (SE {se:.4f} p={p:.3g}) {sig}")
        rows.append({"embedding":e.replace("auc_",""),
                     "feature":name,"coef":c,"se":se,"p":p,"r2":fit.rsquared,"n":int(fit.nobs)})

print("\n=== GLM (logit-link) per embedding ===")
for e in emb_cols:
    sub = df[X_cols+[e]].dropna().copy()
    y = sub[e].clip(1e-4, 1-1e-4)
    X = sm.add_constant(sub[X_cols])
    fit = sm.GLM(y, X, family=sm.families.Binomial(sm.families.links.Logit())).fit()
    pr2 = 1 - fit.deviance/fit.null_deviance
    print(f"\n{e}  n={int(fit.nobs)}  pseudo-R²={pr2:.3f}")
    for name in fit.params.index:
        c=fit.params[name]; p=fit.pvalues[name]; se=fit.bse[name]
        sig = "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else ""
        print(f"   {name:26s} β={c:+.4f} SE={se:.4f} p={p:.3g} {sig}")

pd.DataFrame(rows).to_csv(os.path.join(DATA,"predictability_regression_all.csv"),index=False)
print(f"\nsaved predictability_regression_all.csv")

# Mean AUC table
print("\n=== Mean per-receptor AUC ===")
for e in emb_cols:
    v = df[e].dropna()
    print(f"  {e:25s}  {v.mean():.4f}  (median {v.median():.4f}, n={len(v)})")

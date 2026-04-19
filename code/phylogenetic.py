"""
Annotate each OR with phylogenetic class (Class I vs Class II) using
the standard OR-family convention: families 51, 52, 55, 56 are Class I
(the ancestral fish-like clade), everything else is Class II.

Reference: Niimura & Nei (2003, 2005), HORDE database convention.

Then re-run the coherence regression with class as a 4th feature, per embedding,
full panel and POM-unseen subset.
"""
import os
import re
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA = "/home/claude/track4/data2"

# Class I families per HORDE/Niimura
CLASS_I_FAMILIES = {51, 52, 55, 56}

def family_from_gene_symbol(gs):
    # "OR51E1" -> family 51. "OR10S1" -> 10. "OR2W1" -> 2.
    m = re.match(r"OR(\d+)", gs)
    return int(m.group(1)) if m else None

def main():
    receptors = pd.read_csv(os.path.join(DATA, "receptors.csv"))
    receptors["family"] = receptors["gene_symbol"].apply(family_from_gene_symbol)
    receptors["class"] = receptors["family"].apply(
        lambda f: "I" if f in CLASS_I_FAMILIES else "II"
    )
    print("Receptor class distribution:")
    print(receptors["class"].value_counts())
    print(f"\nClass I families present:")
    class_i = receptors[receptors["class"] == "I"]
    print(class_i["family"].value_counts().sort_index())

    receptors.to_csv(os.path.join(DATA, "receptors_annotated.csv"), index=False)

    # Merge with AUC and features
    auc = pd.read_csv(os.path.join(DATA, "per_receptor_auc.csv"))
    feats = pd.read_csv(os.path.join(DATA, "or_features.csv"))
    df = auc.merge(feats, on=["or_id", "gene_symbol"], suffixes=("", "_f"))
    df = df.merge(receptors[["or_id", "family", "class"]], on="or_id")
    df["log_n_responders"] = np.log(df["n_responders"])
    df["is_class_I"] = (df["class"] == "I").astype(int)
    print(f"\nMerged, n_ORs = {len(df)}, Class I = {(df['class']=='I').sum()}")

    # Mean AUC by class
    print(f"\n=== Mean AUC by class ===")
    print(df.groupby("class")[["auc_morgan", "auc_pca_morgan", "auc_pom"]].mean().round(3))
    print(f"\nMean coherence by class:")
    print(df.groupby("class")[["structural_coherence", "perceptual_coherence"]].mean().round(3))
    print(f"\nN significant at q<0.05 (reconstruct from nulls):")
    from scipy.stats import false_discovery_control
    null_df = pd.read_csv(os.path.join(DATA, "per_receptor_auc_null.csv"))
    for emb in ["morgan", "pca_morgan", "pom"]:
        obs = df[f"auc_{emb}"].dropna()
        nulls = null_df[null_df["embedding"]==emb]["auc"].values
        pvals = np.array([(nulls >= v).mean() for v in obs])
        q = false_discovery_control(pvals, method="bh")
        df.loc[obs.index, f"q_{emb}"] = q
    for emb in ["morgan", "pca_morgan", "pom"]:
        sig = df[df[f"q_{emb}"] < 0.05]
        print(f"  {emb}: {len(sig)} total, Class I: {(sig['class']=='I').sum()}, "
              f"Class II: {(sig['class']=='II').sum()}")

    # Regression: add is_class_I as 4th feature
    print(f"\n=== Regression with phylogenetic class added ===")
    X_cols = ["log_n_responders", "structural_coherence",
              "perceptual_coherence", "is_class_I"]
    for emb in ["morgan", "pca_morgan", "pom"]:
        sub = df[X_cols + [f"auc_{emb}"]].dropna()
        X = sm.add_constant(sub[X_cols])
        fit = sm.OLS(sub[f"auc_{emb}"], X).fit()
        print(f"\n--- {emb} (n={int(fit.nobs)}, R²={fit.rsquared:.3f}, "
              f"ΔR² from adding class = {fit.rsquared:.3f}-baseline) ---")
        for name in X.columns:
            c = fit.params[name]; p = fit.pvalues[name]; se = fit.bse[name]
            sig = "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else ""
            print(f"  {name:22s} coef={c:+.4f}  SE={se:.4f}  p={p:.3g} {sig}")

    # Incremental R^2 from class
    print(f"\n=== Incremental R² from phylogenetic class ===")
    X_base = ["log_n_responders", "structural_coherence", "perceptual_coherence"]
    for emb in ["morgan", "pca_morgan", "pom"]:
        sub = df[X_base + ["is_class_I", f"auc_{emb}"]].dropna()
        fit_base = sm.OLS(sub[f"auc_{emb}"], sm.add_constant(sub[X_base])).fit()
        fit_full = sm.OLS(sub[f"auc_{emb}"], sm.add_constant(sub[X_base + ["is_class_I"]])).fit()
        dR2 = fit_full.rsquared - fit_base.rsquared
        print(f"  {emb}: ΔR² = {dR2:+.4f}  (base R²={fit_base.rsquared:.3f}, "
              f"full R²={fit_full.rsquared:.3f})")

    # Per-class regressions: does the mechanism differ?
    print(f"\n=== Per-class regressions (POM) ===")
    for cls in ["I", "II"]:
        sub = df[df["class"] == cls][X_base + ["auc_pom"]].dropna()
        if len(sub) < 8:
            print(f"  Class {cls}: n={len(sub)}, too few for regression")
            continue
        fit = sm.OLS(sub["auc_pom"], sm.add_constant(sub[X_base])).fit()
        print(f"\n  Class {cls} (n={len(sub)}, R²={fit.rsquared:.3f}):")
        for name in ["log_n_responders", "structural_coherence", "perceptual_coherence"]:
            c = fit.params[name]; p = fit.pvalues[name]
            sig = "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else ""
            print(f"    {name:25s} coef={c:+.4f}  p={p:.3g} {sig}")

    df.to_csv(os.path.join(DATA, "analysis_with_class.csv"), index=False)

if __name__ == "__main__":
    main()

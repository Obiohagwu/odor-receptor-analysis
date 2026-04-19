"""
Option C, Analysis 2: what predicts per-receptor AUC?

Regress per-OR AUC (Morgan, PCA-Morgan, POM) against:
  - n_responders (log)
  - structural_coherence
  - perceptual_coherence
  - struct_percept_dissociation

Report OLS coefficients + partial R^2 + Spearman correlations.
Split by embedding to show which features predict which embedding's performance.

Output: data2/predictability_regression.csv
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

DATA = "/home/claude/track4/data2"

def main():
    auc = pd.read_csv(os.path.join(DATA, "per_receptor_auc.csv"))
    feats = pd.read_csv(os.path.join(DATA, "or_features.csv"))
    df = auc.merge(feats, on=["or_id", "gene_symbol"], suffixes=("", "_f"))
    df["log_n_responders"] = np.log(df["n_responders"])
    print(f"Merged: {len(df)} ORs")

    # Univariate Spearman per (embedding, feature)
    print("\n=== Univariate Spearman correlations ===")
    feat_cols = ["log_n_responders", "responder_rate", "response_entropy",
                 "structural_coherence", "perceptual_coherence",
                 "struct_percept_dissociation"]
    emb_cols = ["auc_morgan", "auc_pca_morgan", "auc_pom"]
    uni_rows = []
    for emb in emb_cols:
        for f in feat_cols:
            rho, p = stats.spearmanr(df[f], df[emb], nan_policy="omit")
            uni_rows.append({
                "embedding": emb.replace("auc_", ""),
                "feature": f, "spearman": rho, "p_value": p
            })
    uni = pd.DataFrame(uni_rows)
    print(uni.pivot(index="feature", columns="embedding", values="spearman").round(3).to_string())

    # Multivariate OLS per embedding
    # NOTE: struct_percept_dissociation = perceptual - structural (linearly dependent),
    # so we drop it from the multivariate model to avoid singularity.
    print("\n=== Multivariate OLS (per embedding, all features) ===")
    ols_rows = []
    X_cols = ["log_n_responders", "structural_coherence", "perceptual_coherence"]
    for emb in emb_cols:
        sub = df[X_cols + [emb]].dropna()
        X = sm.add_constant(sub[X_cols])
        y = sub[emb]
        m = sm.OLS(y, X).fit()
        print(f"\n--- {emb} ---")
        print(f"R^2 = {m.rsquared:.3f}, adj R^2 = {m.rsquared_adj:.3f}, n={int(m.nobs)}")
        for name, coef, se, p in zip(m.params.index, m.params.values,
                                     m.bse.values, m.pvalues.values):
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            print(f"  {name:35s}  {coef:+.4f}  (SE {se:.4f}, p={p:.3g}) {sig}")
            ols_rows.append({
                "embedding": emb.replace("auc_", ""),
                "feature": name, "coef": coef, "se": se, "p": p,
                "r2": m.rsquared,
            })

    # Partial R^2: drop one feature at a time, see how R^2 falls
    print("\n=== Partial R^2 (drop-one analysis, POM only) ===")
    X_cols_partial = ["log_n_responders", "structural_coherence", "perceptual_coherence"]
    sub = df[X_cols_partial + ["auc_pom"]].dropna()
    X_full = sm.add_constant(sub[X_cols_partial])
    full = sm.OLS(sub["auc_pom"], X_full).fit()
    print(f"  Full model R² = {full.rsquared:.4f}")
    for f in X_cols_partial:
        cols_red = [c for c in X_cols_partial if c != f]
        X_red = sm.add_constant(sub[cols_red])
        red = sm.OLS(sub["auc_pom"], X_red).fit()
        delta = full.rsquared - red.rsquared
        print(f"  Drop {f:30s}  ΔR² = {delta:.4f}")

    # Save long-format regression table
    pd.DataFrame(ols_rows).to_csv(
        os.path.join(DATA, "predictability_regression.csv"), index=False
    )
    uni.to_csv(os.path.join(DATA, "univariate_correlations.csv"), index=False)
    print(f"\nSaved regression and correlation tables.")

    # The key claim test: does POM specifically benefit from perceptual_coherence?
    print("\n=== Interaction test: does embedding moderate perceptual_coherence effect? ===")
    long_rows = []
    for emb in ["morgan", "pca_morgan", "pom"]:
        col = f"auc_{emb}"
        sub = df[["log_n_responders", "structural_coherence",
                  "perceptual_coherence", col]].dropna().copy()
        for _, row in sub.iterrows():
            long_rows.append({
                "auc": row[col],
                "embedding": emb,
                "log_n_responders": row["log_n_responders"],
                "structural_coherence": row["structural_coherence"],
                "perceptual_coherence": row["perceptual_coherence"],
            })
    long_df = pd.DataFrame(long_rows)
    long_df["is_pom"] = (long_df["embedding"] == "pom").astype(int)
    long_df["is_morgan"] = (long_df["embedding"] == "morgan").astype(int)
    long_df["pc_x_pom"] = long_df["perceptual_coherence"] * long_df["is_pom"]
    long_df["sc_x_morgan"] = long_df["structural_coherence"] * long_df["is_morgan"]

    X = sm.add_constant(long_df[[
        "log_n_responders", "structural_coherence", "perceptual_coherence",
        "is_pom", "is_morgan", "pc_x_pom", "sc_x_morgan",
    ]])
    m = sm.OLS(long_df["auc"], X).fit()
    print(f"Pooled interaction model R² = {m.rsquared:.3f}")
    for name in ["pc_x_pom", "sc_x_morgan"]:
        coef = m.params[name]; p = m.pvalues[name]; se = m.bse[name]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"  {name:25s} coef={coef:+.4f}  SE={se:.4f}  p={p:.3g} {sig}")
    print("\n  pc_x_pom > 0 means: POM benefits MORE from perceptual coherence than baselines")
    print("  sc_x_morgan > 0 means: Morgan benefits MORE from structural coherence than others")

if __name__ == "__main__":
    main()

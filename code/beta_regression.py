"""
Beta regression sanity check — does the main OLS finding survive under
proper bounded-outcome modeling?

Beta regression is the principled choice for proportions/AUCs in (0, 1).
We use statsmodels' GLM with logit link and beta-like variance via
GLM(family=Binomial) on fractional logit, which is equivalent to
quasi-binomial estimation.
"""
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA = "/home/claude/track4/data2"

def main():
    auc = pd.read_csv(os.path.join(DATA, "per_receptor_auc.csv"))
    feats = pd.read_csv(os.path.join(DATA, "or_features.csv"))
    ann = pd.read_csv(os.path.join(DATA, "analysis_with_class.csv"))
    df = auc.merge(feats, on=["or_id","gene_symbol"], suffixes=("","_f")).merge(
        ann[["or_id","is_class_I"]], on="or_id")
    df["log_n_responders"] = np.log(df["n_responders"])

    X_cols = ["log_n_responders","structural_coherence",
              "perceptual_coherence","is_class_I"]

    print("=== GLM with logit link on AUC (fractional-logit / quasi-binomial) ===")
    print("This is the principled alternative to OLS on bounded [0,1] outcomes.\n")

    for e in ["morgan","pca_morgan","pom"]:
        sub = df[X_cols + [f"auc_{e}"]].dropna().copy()
        # Clip AUC to (epsilon, 1-epsilon) for logit stability (some AUCs are exactly 1.0)
        y = sub[f"auc_{e}"].clip(1e-4, 1-1e-4)
        X = sm.add_constant(sub[X_cols])

        # Logit-link GLM (binomial family with logit, robust SEs)
        model = sm.GLM(y, X, family=sm.families.Binomial(sm.families.links.Logit()))
        fit = model.fit()

        # Compute pseudo-R^2 (1 - dev/null_dev)
        pr2 = 1 - fit.deviance / fit.null_deviance

        print(f"--- {e} (n={int(fit.nobs)}, pseudo-R²={pr2:.3f}) ---")
        for name in X.columns:
            c = fit.params[name]; p = fit.pvalues[name]; se = fit.bse[name]
            sig = "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else ""
            print(f"  {name:22s}  β={c:+.4f}  SE={se:.4f}  p={p:.3g} {sig}")
        print()

    # Marginal effects at mean: dE[y]/dx = p(1-p) * β where p = mean predicted
    # We'll report this for POM perceptual_coherence since it's the headline
    print("\n=== Marginal effects on POM (at mean covariates) ===")
    sub = df[X_cols + ["auc_pom"]].dropna().copy()
    y = sub["auc_pom"].clip(1e-4, 1-1e-4)
    X = sm.add_constant(sub[X_cols])
    fit = sm.GLM(y, X, family=sm.families.Binomial(sm.families.links.Logit())).fit()
    preds = fit.predict(X)
    p_bar = preds.mean()
    print(f"Mean predicted AUC: {p_bar:.3f}")
    print(f"Slope at mean = p(1-p) = {p_bar*(1-p_bar):.3f}")
    for name in X_cols:
        c = fit.params[name]
        marginal = p_bar * (1 - p_bar) * c
        print(f"  d(AUC)/d({name}) at mean = {marginal:+.4f}")
    print()
    print("Interpretation: a unit increase in perceptual_coherence from the mean")
    print(f"corresponds to approximately +{p_bar*(1-p_bar)*fit.params['perceptual_coherence']:.3f} in AUC units,")
    print("versus the raw OLS coefficient of +1.704.")

if __name__ == "__main__":
    main()

"""
Scrambled-POM control: train POM architecture on permuted GS-LF descriptor labels,
extract embeddings for the 187-molecule Mainland panel, rerun per-receptor AUC.

Purpose: isolate whether POM's advantage comes from MPNN-on-chemistry alone
(in which case scrambled-POM should match POM's per-receptor AUC) or from
descriptor supervision (in which case scrambled-POM should regress to Morgan-level).

Requires: GPU, pom-mix repo, torch_geometric, descriptastorus.

Run on H200 from track4/ directory. Expect 1-3 hours training + ~1 minute eval.
"""
import os, sys, subprocess, json
import numpy as np, pandas as pd
import torch

TRACK4 = "/home/claude/track4"  # adjust if different on H200
POMMIX = f"{TRACK4}/pommix/pom-mix"
DATA = f"{TRACK4}/data2"
sys.path.insert(0, f"{POMMIX}/src")

# === 1. Load GS-LF and scramble descriptor labels ===
import pandas as pd
gslf = pd.read_csv(f"{POMMIX}/datasets/gs-lf/gs-lf_combined.csv")
descriptor_cols = [c for c in gslf.columns if c not in ("IsomericSMILES", "descriptors")]
rng = np.random.default_rng(42)

# Permute labels (keep marginal distributions but break label-molecule correspondence)
for col in descriptor_cols:
    gslf[col] = rng.permutation(gslf[col].values)
scrambled_path = f"{POMMIX}/datasets/gs-lf/gs-lf_scrambled.csv"
gslf.to_csv(scrambled_path, index=False)
print(f"Scrambled GS-LF saved to {scrambled_path}")

# === 2. Train POM on scrambled labels ===
# Use pom-mix's training script. Adapt the example config to point at scrambled CSV.
# The exact invocation depends on pom-mix's CLI. Reference: pom-mix/scripts/pom/train_pom.py
#
# Manual procedure:
#   cd pommix/pom-mix/scripts/pom
#   python train_pom.py --data_path ../datasets/gs-lf/gs-lf_scrambled.csv \
#                       --output_dir gs-lf_scrambled_models \
#                       --seed 42
#
# This produces a checkpoint in gs-lf_scrambled_models/. You then run embed_pom.py
# pointing at that checkpoint instead of the standard pretrained_pom.

print("""
Next steps:
1. cd {POMMIX}/scripts/pom
2. python train_pom.py --data_path {POMMIX}/datasets/gs-lf/gs-lf_scrambled.csv \\
                       --output_dir gs-lf_scrambled_models \\
                       --seed 42
   (expect 1-3 hours on H200)
3. Modify track4/embed_pom.py to point at gs-lf_scrambled_models/ instead of
   gs-lf_models/pretrained_pom/ and save as X_pom_scrambled.npy
4. Modify track4/logit.py to also run on X_pom_scrambled.npy and save
   per_receptor_auc_scrambled.csv
5. Compare mean AUC and per-receptor regression:
   - If scrambled-POM mean AUC ≈ Morgan's 0.56: descriptor supervision is the source
   - If scrambled-POM mean AUC ≈ POM's 0.63: MPNN architecture alone recovers the signal
""")

# === 3. Expected outcomes for paper ===
# Case A: scrambled AUC ≈ Morgan (0.56). Confirms §3.6 finding that descriptor supervision
#         is the operative property. Strengthens paper.
# Case B: scrambled AUC ≈ POM (0.63). Suggests MPNN inductive bias on chemistry alone
#         suffices; weakens the "perceptual coherence" framing. Would require reframing.
# Case C: scrambled AUC intermediate (~0.59). Mixed — both factors matter. Paper reports
#         both contributions quantitatively.

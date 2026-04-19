"""Fix duplicate gene_symbols in receptors.csv by merging row-pairs.

Merge rule per (gene, molecule) cell:
  - both NaN  → NaN
  - only one tested → use that value
  - both same (0 or 1) → keep value
  - disagreement (0 vs 1) → NaN  (honest: we don't know; don't fabricate)

Writes new:
  R_bin.npy, R_bin.csv, receptors.csv, receptors_annotated.csv
Backs up originals to *_prefix_backup.* if not already backed up.
Logs all conflicts to dedup_conflicts.csv
"""
import os, shutil
import numpy as np
import pandas as pd

DATA = "/workspace/track4/data2"

def backup(name):
    src = f"{DATA}/{name}"
    dst = f"{DATA}/{name}.prefix_backup"
    if not os.path.exists(dst):
        shutil.copy2(src, dst)
        print(f"  backed up {name} -> {name}.prefix_backup")
    else:
        print(f"  backup for {name} already exists; not overwriting")

print("Backing up originals...")
for f in ["R_bin.npy","R_bin.csv","receptors.csv","receptors_annotated.csv"]:
    backup(f)

R = np.load(f"{DATA}/R_bin.npy")                          # (187, 168) int, -1 / 0 / 1
rec = pd.read_csv(f"{DATA}/receptors.csv")
rec_ann = pd.read_csv(f"{DATA}/receptors_annotated.csv")
mols = pd.read_csv(f"{DATA}/molecules.csv")
n_mol = R.shape[0]

# Group receptors.csv by gene_symbol; iterate rows preserving order
order = list(rec.itertuples(index=True))
gene_to_rows = {}
for t in order:
    gene_to_rows.setdefault(t.gene_symbol, []).append(t.Index)

new_cols = []
new_receptor_rows = []          # for receptors.csv
new_receptor_ann_rows = []      # for receptors_annotated.csv
conflicts_log = []

for g, idxs in gene_to_rows.items():
    if len(idxs) == 1:
        j = idxs[0]
        new_cols.append(R[:, j].copy())
        new_receptor_rows.append(rec.iloc[j].to_dict())
        new_receptor_ann_rows.append(rec_ann.iloc[j].to_dict())
    else:
        # Merge all rows (almost always 2)
        cols = [R[:, j] for j in idxs]
        merged = np.full(n_mol, -1, dtype=int)  # -1 = NaN
        n_conflict = 0
        for mi in range(n_mol):
            vals = [c[mi] for c in cols]
            tested = [v for v in vals if v != -1]
            if len(tested) == 0:
                continue
            unique = set(tested)
            if len(unique) == 1:
                merged[mi] = tested[0]
            else:
                # conflict: 0 vs 1
                merged[mi] = -1
                n_conflict += 1
                conflicts_log.append({
                    "gene_symbol": g,
                    "or_ids": ";".join(rec.iloc[j].or_id for j in idxs),
                    "molecule_idx": mi,
                    "molecule_name": mols.iloc[mi]["name"],
                    "values_across_rows": ",".join(str(v) for v in vals),
                })
        new_cols.append(merged)
        # New receptor row: gene-level summary
        n_tests = int((merged != -1).sum())
        n_resp = int((merged == 1).sum())
        first = rec.iloc[idxs[0]]
        first_ann = rec_ann.iloc[idxs[0]]
        new_receptor_rows.append({
            "or_id": g,             # canonical = gene_symbol (dedup'd)
            "gene_symbol": g,
            "n_tests": n_tests,
            "n_responders": n_resp,
            "responder_rate": n_resp / n_tests if n_tests else 0.0,
        })
        new_receptor_ann_rows.append({
            "or_id": g,
            "gene_symbol": g,
            "n_tests": n_tests,
            "n_responders": n_resp,
            "responder_rate": n_resp / n_tests if n_tests else 0.0,
            "family": first_ann["family"],
            "class": first_ann["class"],
        })
        print(f"  merged {g}: n_tests {len(idxs)} rows → {n_tests} union-tested "
              f"(n_resp={n_resp}, conflicts dropped={n_conflict})")

R_new = np.column_stack(new_cols)
rec_new = pd.DataFrame(new_receptor_rows)
rec_ann_new = pd.DataFrame(new_receptor_ann_rows)

print(f"\nOriginal R_bin: {R.shape}  →  new R_bin: {R_new.shape}")
print(f"Original receptors: {len(rec)} rows  →  new: {len(rec_new)} rows")

# Preserve R_bin.csv format (uses molecule index + gene headers, NaN for -1)
# Check what the original looked like
csv_orig = pd.read_csv(f"{DATA}/R_bin.csv", index_col=0)
print(f"Original R_bin.csv index: {csv_orig.index.name}  first col: {csv_orig.columns[0]}")

# Build new csv using NaN
df_csv = pd.DataFrame(R_new.astype(float), columns=rec_new["or_id"].tolist())
df_csv = df_csv.replace(-1, np.nan)
df_csv.index.name = csv_orig.index.name
df_csv.index = csv_orig.index if len(csv_orig)==len(df_csv) else range(len(df_csv))

np.save(f"{DATA}/R_bin.npy", R_new.astype(np.int8))
df_csv.to_csv(f"{DATA}/R_bin.csv")
rec_new.to_csv(f"{DATA}/receptors.csv", index=False)
rec_ann_new.to_csv(f"{DATA}/receptors_annotated.csv", index=False)

conflict_df = pd.DataFrame(conflicts_log)
conflict_df.to_csv(f"{DATA}/dedup_conflicts.csv", index=False)
print(f"\nSaved conflicts log ({len(conflict_df)} rows) to dedup_conflicts.csv")
if len(conflict_df):
    print(conflict_df.to_string(index=False))

print(f"\nNew receptor counts:")
print(f"  total ORs (= genes): {len(rec_new)}")
print(f"  pass n_resp≥3 & n_neg≥10 filter: "
      f"{sum(1 for j in range(R_new.shape[1]) if (R_new[:,j]==1).sum()>=3 and (R_new[:,j]==0).sum()>=10)}")

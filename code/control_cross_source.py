"""
Cross-source validation: re-run per-receptor AUC on M2OR measurements grouped
by source study, check if predictability landscape replicates across sources.

M2OR contains a 'Reference' or 'Source' column with the primary literature DOI/key
for each measurement. Group measurements into cohorts (Mainland vs Saito vs others),
rerun the pipeline, check if the 17 POM-only class replicates across cohorts.

NOTE: this script expects M2OR's raw measurement CSV with source-level annotations,
not the harmonized binary matrix. It needs to be run after modifying harmonize2.py
to pass through the Reference column or equivalent.
"""
import os
import numpy as np
import pandas as pd

DATA = "/home/claude/track4/data2"
M2OR_RAW = "/home/claude/track4/M2OR"  # location of M2OR repo

# Skeleton - user should fill in with their M2OR data-loading code
print("""
Skeleton for cross-source validation:

1. Load M2OR's raw CSV with Reference/DOI column:
     m2or = pd.read_csv('M2OR/data/m2or_data_export.csv')  # actual path varies

2. Group by source:
     source_groups = m2or.groupby('Reference')
     # or group into larger cohorts e.g. Mainland vs Saito vs de March vs other

3. For each source/cohort, rerun harmonize2.py to produce R_bin_SOURCE.npy

4. Rerun logit.py on each cohort's matrix to get per_receptor_auc_SOURCE.csv

5. Cross-tabulate: for each OR, is it POM-significant in cohort A AND cohort B?
   The 17 POM-only receptors should replicate across at least 2 cohorts if the
   effect is receptor-level not lab-specific.

6. Compare coherence metrics across cohorts. If OR5P3's responders are tight in POM
   within each cohort independently, that's a robust property. If the tightness only
   appears in pooled data, it's an artifact of combining disjoint ligand sets across labs.

Expected outcome: most of the POM+baseline class should replicate trivially
(fatty-acid and musk ORs are well-screened across labs). POM-only class
replication is the interesting test; if only 5 of 17 replicate across 2+ sources,
the paper's claim needs to weaken to "the pooled analysis identifies a candidate
set that includes both receptor-level and lab-artifact components."

This is a paper's worth of work on its own and would be better treated as a
dedicated §3.8 addition or as a separate limitations-focused short note.
""")

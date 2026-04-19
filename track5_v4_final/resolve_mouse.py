"""Resolve SMILES for mouse-only molecules using PubChem by InChIKey.
Reuses human SMILES for shared molecules."""
import os, time, json, urllib.request, urllib.parse
import pandas as pd

OUT_DIR = "/home/claude/track4/data_mouse"
HUMAN_MOLS = "/home/claude/track4/data2/molecules.csv"

def pubchem_smiles(inchikey):
    # Try CanonicalSMILES first, fall back to ConnectivitySMILES (PubChem renamed recently)
    for prop in ["CanonicalSMILES", "ConnectivitySMILES", "IsomericSMILES"]:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{inchikey}/property/{prop}/JSON"
        try:
            r = urllib.request.urlopen(url, timeout=10).read()
            data = json.loads(r)
            smi = data["PropertyTable"]["Properties"][0].get(prop)
            if smi:
                return smi
        except Exception:
            continue
    return None

def main():
    mm = pd.read_csv(os.path.join(OUT_DIR, "molecules.csv"))
    h = pd.read_csv(HUMAN_MOLS)
    # Reuse human SMILES where possible
    h_map = dict(zip(h["inchikey"], h.get("smiles", pd.Series([None]*len(h)))))
    smiles = []
    for _, row in mm.iterrows():
        ik = row["inchikey"]
        if ik in h_map and pd.notna(h_map[ik]):
            smiles.append(h_map[ik])
        else:
            s = pubchem_smiles(ik)
            smiles.append(s)
            time.sleep(0.25)  # PubChem rate limit
    mm["smiles"] = smiles
    print(f"Resolved: {mm['smiles'].notna().sum()}/{len(mm)}")
    unresolved = mm[mm["smiles"].isna()]
    if len(unresolved) > 0:
        print(f"Unresolved inchikeys: {unresolved['inchikey'].tolist()[:10]}")
    mm.to_csv(os.path.join(OUT_DIR, "molecules.csv"), index=False)

if __name__ == "__main__":
    main()

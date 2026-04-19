"""Resolve InChIKey -> SMILES via PubChem for the expanded 187-molecule pool."""
import time
import urllib.request
import urllib.error
import json
import pandas as pd

BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey"

def resolve(inchikey, retries=3):
    url = f"{BASE}/{inchikey}/property/SMILES,ConnectivitySMILES/JSON"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                data = json.loads(r.read())
                props = data["PropertyTable"]["Properties"][0]
                return props.get("SMILES") or props.get("ConnectivitySMILES")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(0.5 * (attempt + 1))
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None

def main():
    mols = pd.read_csv("/home/claude/track4/data2/molecules.csv")
    resolved = []
    for i, ik in enumerate(mols["inchikey"]):
        smi = resolve(ik)
        resolved.append(smi)
        if (i + 1) % 20 == 0 or i == len(mols) - 1:
            print(f"  {i+1}/{len(mols)}  resolved: {sum(1 for s in resolved if s)}")
        time.sleep(0.18)
    mols["smiles"] = resolved
    print(f"\nResolved {mols['smiles'].notna().sum()}/{len(mols)} SMILES")
    mols.to_csv("/home/claude/track4/data2/molecules.csv", index=False)

if __name__ == "__main__":
    main()

"""Fetch protein sequences for all ORs in the panel from Uniprot REST API."""
import os, time, urllib.request
import pandas as pd

OUT = "/home/claude/track4/data_ortholog"
os.makedirs(OUT, exist_ok=True)

def fetch_fasta(uid, max_retries=3):
    url = f"https://rest.uniprot.org/uniprotkb/{uid}.fasta"
    for attempt in range(max_retries):
        try:
            r = urllib.request.urlopen(url, timeout=15).read().decode()
            lines = r.strip().split("\n")
            if len(lines) < 2: return None
            seq = "".join(lines[1:])
            return seq
        except Exception:
            time.sleep(1.0)
    return None

def main():
    h_recs = pd.read_csv("/home/claude/track4/data2/receptors.csv")
    m_recs = pd.read_csv("/home/claude/track4/data_mouse/receptors.csv")

    all_seqs = {}
    n_done = 0
    n_fail = 0

    for label, recs in [("human", h_recs), ("mouse", m_recs)]:
        print(f"\nFetching {label} sequences ({len(recs)} ORs)...")
        for i, row in recs.iterrows():
            uid = row.get("uniprot")
            if pd.isna(uid) or not uid:
                n_fail += 1
                continue
            if uid in all_seqs:
                continue
            seq = fetch_fasta(uid)
            if seq:
                all_seqs[uid] = seq
                n_done += 1
                if n_done % 20 == 0:
                    print(f"  {n_done} sequences fetched")
            else:
                n_fail += 1
            time.sleep(0.08)  # be polite

    print(f"\nTotal fetched: {n_done}, failed: {n_fail}")

    # Save to FASTA
    with open(f"{OUT}/all_or_sequences.fasta", "w") as f:
        for uid, seq in all_seqs.items():
            f.write(f">{uid}\n{seq}\n")
    print(f"Saved {OUT}/all_or_sequences.fasta")

    # Also CSV
    pd.DataFrame([(u, s, len(s)) for u, s in all_seqs.items()],
                 columns=["uniprot","sequence","length"]).to_csv(
                     f"{OUT}/or_sequences.csv", index=False)

if __name__ == "__main__":
    main()

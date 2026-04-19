"""ChemBERTa fine-tune on GS-LF descriptor labels, then embed Mainland 187.

Uses DeepChem/ChemBERTa-77M-MTR from HuggingFace. Fine-tunes the encoder +
a linear head on 138 GS-LF descriptor labels, using the SAME train/test split
as POM (scripts/pom/gs-lf_models/gs-lf_0.2.npz).

Saves:
  data2/X_chemberta.npy         — 384-d penultimate CLS for Mainland 187
  data2/per_receptor_auc_chemberta.csv
"""
import os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np, pandas as pd
import torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

DATA = "/workspace/track4/data2"
POMMIX = "/workspace/track4/pommix/pom-mix"
GSLF_CSV = f"{POMMIX}/datasets/gs-lf/gs-lf_combined.csv"
SPLIT = f"{POMMIX}/scripts/pom/gs-lf_models/gs-lf_0.2.npz"
MODEL_ID = "DeepChem/ChemBERTa-77M-MTR"
BATCH_SIZE = 64
EPOCHS = 40
LR = 3e-5
MAX_LEN = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0); np.random.seed(0)

def main():
    t0 = time.time()
    print(f"Device: {device}")
    print("Loading GS-LF...")
    gslf = pd.read_csv(GSLF_CSV)
    desc_cols = [c for c in gslf.columns if c not in ("IsomericSMILES","descriptors")]
    Y_all = gslf[desc_cols].values.astype(np.float32)
    smiles_all = gslf["IsomericSMILES"].tolist()
    print(f"  n={len(gslf)}  n_desc={len(desc_cols)}")

    # Load split (indices into original gslf). The POM code uses .flatten() on
    # shape (N,1) arrays; match that exactly.
    split = np.load(SPLIT, allow_pickle=True)
    train_idx = split["train_ind"].flatten()
    test_idx = split["test_ind"].flatten()
    print(f"  split: train={len(train_idx)}  test={len(test_idx)}")

    print(f"Loading {MODEL_ID}...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    enc = AutoModel.from_pretrained(MODEL_ID).to(device)
    hidden = enc.config.hidden_size
    print(f"  hidden_size = {hidden}")

    class Net(nn.Module):
        def __init__(self, enc, hidden, n_out):
            super().__init__()
            self.enc = enc
            self.head = nn.Linear(hidden, n_out)
        def forward(self, input_ids, attention_mask, return_emb=False):
            out = self.enc(input_ids=input_ids, attention_mask=attention_mask)
            # Use mean-pooled last hidden state over real tokens (CLS-like)
            last = out.last_hidden_state
            mask = attention_mask.unsqueeze(-1).float()
            emb = (last * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            if return_emb: return emb
            return self.head(emb), emb

    net = Net(enc, hidden, Y_all.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    def iter_batches(indices, shuffle):
        order = np.random.permutation(indices) if shuffle else indices
        for i in range(0, len(order), BATCH_SIZE):
            sel = order[i:i+BATCH_SIZE]
            smi = [smiles_all[j] for j in sel]
            batch = tok(smi, padding=True, truncation=True, max_length=MAX_LEN,
                        return_tensors="pt").to(device)
            y = torch.from_numpy(Y_all[sel]).to(device)
            yield batch, y

    print(f"Fine-tuning: {EPOCHS} epochs, BS={BATCH_SIZE}, LR={LR}")
    best_val = 1e9; best_state = None
    for epoch in range(EPOCHS):
        t_e = time.time()
        net.train(); tr = 0.0; n_tr = 0
        for batch, y in iter_batches(train_idx, shuffle=True):
            opt.zero_grad()
            logits, _ = net(batch["input_ids"], batch["attention_mask"])
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            tr += loss.item() * len(y); n_tr += len(y)
        net.eval(); vl = 0.0; n_v = 0
        with torch.no_grad():
            for batch, y in iter_batches(test_idx, shuffle=False):
                logits, _ = net(batch["input_ids"], batch["attention_mask"])
                vl += loss_fn(logits, y).item() * len(y); n_v += len(y)
        tr /= n_tr; vl /= n_v
        if vl < best_val:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(f"  E{epoch:02d}  train={tr:.4f}  val={vl:.4f}  "
              f"{'*' if vl==best_val else ' '}  dt={time.time()-t_e:.1f}s")
    print(f"  best val={best_val:.4f}")
    net.load_state_dict(best_state)

    print("Embedding Mainland 187...")
    mols = pd.read_csv(os.path.join(DATA, "molecules.csv"))
    smiles = mols["smiles"].tolist()
    net.eval(); embs = []
    with torch.no_grad():
        for i in range(0, len(smiles), BATCH_SIZE):
            batch = tok(smiles[i:i+BATCH_SIZE], padding=True, truncation=True,
                        max_length=MAX_LEN, return_tensors="pt").to(device)
            emb = net(batch["input_ids"], batch["attention_mask"], return_emb=True)
            embs.append(emb.cpu().numpy())
    X = np.vstack(embs).astype(np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True); norms[norms == 0] = 1.0
    X = X / norms
    np.save(os.path.join(DATA, "X_chemberta.npy"), X)
    print(f"  saved X_chemberta.npy shape={X.shape}")

    print("Per-receptor AUC with ChemBERTa embedding...")
    R = np.load(os.path.join(DATA, "R_bin.npy"))
    receptors = pd.read_csv(os.path.join(DATA, "receptors.csv"))
    rows = []
    for j in range(R.shape[1]):
        col = R[:, j]; mask = col != -1
        y = col[mask]
        n_pos = int(y.sum()); n_neg = int((y==0).sum())
        if n_pos < 3 or n_neg < 10: continue
        k = min(5, n_pos, n_neg)
        if k < 3: continue
        try:
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
            oof = np.full(len(y), np.nan)
            for tr, te in skf.split(X[mask], y):
                m = LogisticRegression(C=1.0, penalty="l2", solver="liblinear",
                                       max_iter=500, class_weight="balanced")
                m.fit(X[mask][tr], y[tr])
                oof[te] = m.predict_proba(X[mask][te])[:, 1]
            ok = ~np.isnan(oof)
            rows.append({
                "or_id": receptors.iloc[j]["or_id"],
                "gene_symbol": receptors.iloc[j]["gene_symbol"],
                "n_responders": n_pos,
                "auc_chemberta": float(roc_auc_score(y[ok], oof[ok])),
            })
        except Exception as e:
            print(f"  skip {receptors.iloc[j]['or_id']}: {e}")
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA, "per_receptor_auc_chemberta.csv"), index=False)
    print(f"  {len(out)} ORs  mean AUC = {out['auc_chemberta'].mean():.4f}")
    print(f"Total time: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()

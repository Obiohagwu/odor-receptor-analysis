"""Train POM (depth=4, hidden=320, dropout=0.15, lr=1e-4) on SCRAMBLED GS-LF labels.
Reuses pom-mix's run_pretraining.py logic but overrides the dataset path.

Run from: pommix/pom-mix/scripts/pom
Outputs model to: gs-lf_models/gs-lf_scrambled/
"""
import os, sys, shutil, json
from pathlib import Path

script_dir = Path(__file__).parent
base_dir = Path(*script_dir.parts[:-2])
sys.path.append(str(base_dir / "src/"))

from ml_collections import ConfigDict
import tqdm
import numpy as np
import pandas as pd
from skmultilearn.model_selection import iterative_train_test_split

from dataloader import DatasetLoader
import pom.utils as utils
from pom import EndToEndModule
from pom.data import GraphDataset
from pom.early_stop import EarlyStopping
from pom.gnn.graphnets import GraphNets
from prediction_head.data import TaskType, get_loss_fn
from prediction_head.GLM import GLMStructured, TaskSpec

import torch
from torch_geometric.loader import DataLoader as pygdl

DEPTH, HIDDEN, DROPOUT, LR = 4, 320, 0.15, 1e-4
TAG = "gs-lf_scrambled"
NUM_EPOCHS = 2000
BATCH_SIZE = 64
PATIENCE = 200
SCRAMBLED_CSV = str(base_dir / "datasets/gs-lf/gs-lf_scrambled.csv")
SPLIT_FILE = f"gs-lf_models/gs-lf_0.2.npz"   # reuse SAME split as the clean POM run

if __name__ == "__main__":
    utils.set_seed(42)
    fname = f"gs-lf_models/{TAG}"
    os.makedirs(fname, exist_ok=True)

    hp = ConfigDict()
    hp.global_dim = 196
    hp.depth = DEPTH
    hp.hidden_dim = HIDDEN
    hp.dropout = DROPOUT
    hp.lr = LR
    hp.num_epochs = NUM_EPOCHS
    hp.batch_size = BATCH_SIZE
    hp.val_size = 0.2
    with open(f"{fname}/hparams.json", "w") as f:
        f.write(hp.to_json(indent=4))

    print(f"Using GPU: {torch.cuda.is_available()}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dname = "gs-lf"
    print(f"Loading SCRAMBLED {dname} from {SCRAMBLED_CSV}...")
    dl = DatasetLoader()
    # IMPORTANT: load_dataset accepts explicit path — point at scrambled CSV
    dl.load_dataset(dname, path=SCRAMBLED_CSV)
    dl.featurize("molecular_graphs", init_globals=True)
    data_specs = dl.get_dataset_specifications(dname)
    task = TaskType(data_specs["task"])
    task_dim = data_specs["task_dim"]
    task_spec = TaskSpec(task_dim, task)
    specs = {dname: task_spec}

    # Reuse the SAME train/test split file as the reference POM
    if os.path.isfile(SPLIT_FILE):
        split = np.load(SPLIT_FILE)
        train_ind, test_ind = split["train_ind"], split["test_ind"]
    else:
        labels = dl.labels
        num_dat = len(labels)
        train_ind, _, test_ind, _ = iterative_train_test_split(
            np.array(range(num_dat)).reshape(-1, 1), labels, test_size=0.2
        )
        np.savez(SPLIT_FILE, train_ind=train_ind, test_ind=test_ind)
    print(f"  train={len(train_ind)}, test={len(test_ind)}")

    dataset = GraphDataset(dl.features, dl.labels)
    train_set = torch.utils.data.Subset(dataset, train_ind.flatten())
    test_set = torch.utils.data.Subset(dataset, test_ind.flatten())
    train_loader = pygdl(train_set, batch_size=hp.batch_size, shuffle=True)
    test_loader = pygdl(test_set, batch_size=128, shuffle=False)

    data_store = {dname: {
        "train_loader": train_loader, "test_loader": test_loader,
        "loss_fn": get_loss_fn(task)(),
        "metric_fn": utils.get_metric_function(task),
        "task": task,
    }}

    gnn = GraphNets(dataset.node_dim, dataset.edge_dim, hp.global_dim,
                    hidden_dim=hp.hidden_dim, depth=hp.depth, dropout=hp.dropout).to(device)
    pred = GLMStructured(input_dim=hp.global_dim, tasks=specs).to(device)
    model = EndToEndModule(gnn, pred).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp.lr)

    es = EarlyStopping(model, patience=PATIENCE, mode="maximize")
    log = {k: [] for k in ["epoch", "train_loss", "val_loss", "val_metric", "dataset"]}

    pbar = tqdm.tqdm(range(hp.num_epochs))
    for epoch in pbar:
        avg_train_loss, avg_test_loss, avg_test_metric = 0, 0, 0
        for di, (dn, store) in enumerate(data_store.items()):
            training_loss = 0.0
            model.train()
            for batch in store["train_loader"]:
                data, y = batch
                data, y = data.to(device), y.to(device)
                optimizer.zero_grad()
                y_hat = model(data, dn)
                loss = store["loss_fn"](y_hat.squeeze(), y.squeeze())
                loss.backward()
                optimizer.step()
                training_loss += loss.item()
            training_loss /= len(store["train_loader"])

            y_pred, y_true = [], []
            with torch.no_grad():
                model.eval()
                for batch in store["test_loader"]:
                    data, y = batch
                    data = data.to(device)
                    y_pred.append(model(data, dn).detach().cpu())
                    y_true.append(y)
            y_pred = torch.concat(y_pred); y_true = torch.concat(y_true)
            testing_metric = store["metric_fn"](y_pred.squeeze(), y_true.squeeze()).item()
            testing_loss = store["loss_fn"](y_pred.squeeze(), y_true.squeeze()).item()

            avg_train_loss += training_loss
            avg_test_loss += testing_loss
            avg_test_metric += testing_metric
            log["epoch"].append(epoch); log["dataset"].append(dn)
            log["train_loss"].append(training_loss)
            log["val_loss"].append(testing_loss); log["val_metric"].append(testing_metric)
            pbar.set_description(
                f"E{epoch} train={training_loss:.4f} val={testing_loss:.4f} metric={testing_metric:.4f}"
            )

        avg_train_loss /= len(data_store)
        avg_test_loss /= len(data_store)
        avg_test_metric /= len(data_store)
        log["epoch"].append(epoch); log["dataset"].append("average")
        log["train_loss"].append(avg_train_loss)
        log["val_loss"].append(avg_test_loss); log["val_metric"].append(avg_test_metric)

        if es.check_criteria(avg_test_metric, model):
            print(f"Early stop at step {es.best_step} value {es.best_value}")
            break

    log = pd.DataFrame(log)
    best_model_dict = es.restore_best()
    model.load_state_dict(best_model_dict)
    torch.save(model.gnn_embedder.state_dict(), f"{fname}/gnn_embedder.pt")
    torch.save(model.nn_predictor.state_dict(), f"{fname}/nn_predictor.pt")
    log.to_csv(f"{fname}/training.csv", index=False)
    print(f"DONE — saved to {fname}/")

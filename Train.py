import os
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score

from model import LMDNet


class Config:
    seed = 517133

    lr = 5e-5
    weight_decay = 5e-4
    batch_size = 48
    epochs = 100
    num_workers = 4
    early_stop = 0.9

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_json_path = r"D:\Wake_train.json"
    internal_json_path = r"D:\Wake_val.json"
    external_json_path = r"D:\Nanfang.json"

    ckpt_dir = r"D:\BM_f\LMD"

    max_pos_weight = 10.0
    grad_clip = 1.0


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MedDataset(Dataset):
    def __init__(self, json_path):
        with open(json_path, "r") as f:
            data = json.load(f)

        self.data = data

        self.patient_ids = [
            x.get("PatientID", f"case_{i}")
            for i, x in enumerate(data)
        ]

        self.brainiac = torch.tensor(
            [x["brainiac"] for x in data],
            dtype=torch.float32
        )

        self.radiomics = torch.tensor(
            [x["radiomics"] for x in data],
            dtype=torch.float32
        )

        self.clinical = torch.tensor(
            [x["clinical"] for x in data],
            dtype=torch.float32
        )

        # Single endpoint 3
        # shape: [N, 1]
        self.endpoints = torch.tensor(
            [x["endpoints"][2:3] for x in data],
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.endpoints)

    def __getitem__(self, idx):
        return (
            self.patient_ids[idx],
            self.brainiac[idx],
            self.radiomics[idx],
            self.clinical[idx],
            self.endpoints[idx],
        )


def safe_auc(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    if len(np.unique(y_true)) < 2:
        return np.nan

    return roc_auc_score(y_true, y_prob)


def get_pos_weight_from_dataset(dataset):
    y = dataset.endpoints[:, 0].cpu().numpy().reshape(-1)

    pos = y.sum()
    neg = len(y) - pos

    raw_pw = neg / max(pos, 1.0)
    pw = min(raw_pw, Config.max_pos_weight)

    return torch.tensor([pw], dtype=torch.float32, device=Config.device)


def build_criterion(pos_weight):
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def build_optimizer(model):
    return torch.optim.AdamW(
        model.parameters(),
        lr=Config.lr,
        weight_decay=Config.weight_decay
    )


def evaluate_auc_on_loader(model, data_loader):
    model.eval()

    all_y = []
    all_p = []
    gate_w = []

    with torch.no_grad():
        for _, br, ra, cl, y in data_loader:
            br = br.to(Config.device, non_blocking=True)
            ra = ra.to(Config.device, non_blocking=True)
            cl = cl.to(Config.device, non_blocking=True)

            out = model(br, ra, cl)
            probs = out["probs"]

            all_y.extend(y[:, 0].cpu().numpy())
            all_p.extend(probs.cpu().numpy())

            if "weights" in out:
                gate_w.append(out["weights"].mean(dim=0).cpu().numpy())

    auc = safe_auc(all_y, all_p)

    gate_mean = None
    if len(gate_w) > 0:
        gate_mean = np.mean(np.stack(gate_w, axis=0), axis=0)

    return auc, gate_mean


def collect_probs(model, dataset):
    loader = DataLoader(
        dataset,
        batch_size=Config.batch_size,
        shuffle=False,
        num_workers=Config.num_workers,
        pin_memory=torch.cuda.is_available()
    )

    model.eval()

    all_ids = []
    all_y = []
    all_p = []
    gate_w = []

    with torch.no_grad():
        for pid, br, ra, cl, y in loader:
            br = br.to(Config.device, non_blocking=True)
            ra = ra.to(Config.device, non_blocking=True)
            cl = cl.to(Config.device, non_blocking=True)

            out = model(br, ra, cl)
            probs = out["probs"]

            all_ids.extend(list(pid))
            all_y.extend(y[:, 0].cpu().numpy())
            all_p.extend(probs.cpu().numpy())

            if "weights" in out:
                gate_w.append(out["weights"].mean(dim=0).cpu().numpy())

    gate_mean = None
    if len(gate_w) > 0:
        gate_mean = np.mean(np.stack(gate_w, axis=0), axis=0)

    return all_ids, np.array(all_y), np.array(all_p), gate_mean


def save_last_checkpoint(model, epoch, path, train_loss, train_auc, pos_weight):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "last_epoch": epoch,
            "train_loss": train_loss,
            "train_auc": train_auc,
            "pos_weight": pos_weight,
        },
        path
    )


def load_checkpoint_model(ckpt_path, brainiac_dim, radiomics_dim, clinical_dim):
    model = LMDNet(
        brainiac_dim=brainiac_dim,
        radiomics_dim=radiomics_dim,
        clinical_dim=clinical_dim
    ).to(Config.device)

    ckpt = torch.load(ckpt_path, map_location=Config.device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    return model, ckpt

def train_until_train_auc(model, train_dataset):
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.batch_size,
        shuffle=True,
        num_workers=Config.num_workers,
        pin_memory=torch.cuda.is_available()
    )

    eval_train_loader = DataLoader(
        train_dataset,
        batch_size=Config.batch_size,
        shuffle=False,
        num_workers=Config.num_workers,
        pin_memory=torch.cuda.is_available()
    )

    optimizer = build_optimizer(model)

    pos_weight = get_pos_weight_from_dataset(train_dataset)
    criterion = build_criterion(pos_weight)

    print(f"pos_weight -> EP3: {pos_weight.item():.3f}")
    print(f"Early stopping target: Train AUC >= {Config.early_stop:.3f}")

    last_path = os.path.join(Config.ckpt_dir, "last_model.pth")

    stopped_epoch = None

    for epoch in range(Config.epochs):
        model.train()

        train_losses = []

        for _, br, ra, cl, y in train_loader:
            br = br.to(Config.device, non_blocking=True)
            ra = ra.to(Config.device, non_blocking=True)
            cl = cl.to(Config.device, non_blocking=True)
            y = y.to(Config.device, non_blocking=True)

            optimizer.zero_grad()

            out = model(br, ra, cl)
            logits = out["logits"]

            loss = criterion(logits, y[:, 0])

            loss.backward()

            if Config.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    Config.grad_clip
                )

            optimizer.step()

            train_losses.append(loss.item())

        mean_train_loss = float(np.mean(train_losses))

        # Training-set monitoring only.
        train_auc, train_gate = evaluate_auc_on_loader(
            model,
            eval_train_loader
        )

        train_auc_text = f"{train_auc:.3f}" if not np.isnan(train_auc) else "nan"

        gate_text = "None"
        if train_gate is not None:
            gate_text = "[" + ", ".join([f"{x:.3f}" for x in train_gate]) + "]"

        print(
            f"Epoch {epoch + 1}/{Config.epochs} | "
            f"Train Loss: {mean_train_loss:.4f} | "
            f"Train AUC: {train_auc_text} | "
            f"Gate: {gate_text}"
        )

        # Save current checkpoint first.
        save_last_checkpoint(
            model=model,
            epoch=epoch + 1,
            path=last_path,
            train_loss=mean_train_loss,
            train_auc=train_auc,
            pos_weight=pos_weight.item()
        )

        # Stop once training AUC reaches the target.
        if not np.isnan(train_auc) and train_auc >= Config.early_stop:
            stopped_epoch = epoch + 1
            print(
                f"\nEarly stopping triggered: "
                f"Train AUC {train_auc:.4f} >= {Config.early_stop:.4f}"
            )
            print(f"Saved early-stopped model to: {last_path}")
            break

    if stopped_epoch is None:
        print(
            f"\nTraining finished without reaching Train AUC "
            f"{Config.early_stop:.3f}."
        )
        print(f"Saved final model to: {last_path}")
    else:
        print(f"\nStopped at epoch {stopped_epoch}.")

    return last_path

def evaluate_and_save_csv(
    ckpt_path,
    train_dataset,
    internal_dataset,
    external_dataset,
    brainiac_dim,
    radiomics_dim,
    clinical_dim
):
    model, ckpt = load_checkpoint_model(
        ckpt_path,
        brainiac_dim,
        radiomics_dim,
        clinical_dim
    )

    print(f"\nLoaded checkpoint from: {ckpt_path}")
    print(f"Last epoch: {ckpt.get('last_epoch', 'NA')}")

    result_rows = []

    for dataset_name, dataset in [
        ("Train", train_dataset),
        ("Internal", internal_dataset),
        ("External", external_dataset),
    ]:
        ids, y_true, probs, gate_mean = collect_probs(model, dataset)
        auc = safe_auc(y_true, probs)

        auc_text = f"{auc:.4f}" if not np.isnan(auc) else "nan"

        print(f"{dataset_name} EP3 AUC: {auc_text}")

        if gate_mean is not None:
            gate_text = "[" + ", ".join([f"{x:.3f}" for x in gate_mean]) + "]"
            print(f"{dataset_name} gate: {gate_text}")

        df_out = pd.DataFrame({
            "ID": ids,
            "EP3": y_true,
            "Prob3": probs,
        })

        out_csv = os.path.join(
            Config.ckpt_dir,
            f"{dataset_name}_EP3_probs_last.csv"
        )

        df_out.to_csv(out_csv, index=False)
        print(f"Saved probabilities to: {out_csv}")

        row = {
            "Checkpoint": "last",
            "Dataset": dataset_name,
            "AUC": auc,
            "CSV": out_csv,
        }

        if gate_mean is not None and len(gate_mean) == 5:
            row["Gate_Brainiac"] = gate_mean[0]
            row["Gate_Radiomics"] = gate_mean[1]
            row["Gate_Clinical"] = gate_mean[2]
            row["Gate_Brainiac_Clinical"] = gate_mean[3]
            row["Gate_Radiomics_Clinical"] = gate_mean[4]

        result_rows.append(row)

    summary_df = pd.DataFrame(result_rows)

    summary_path = os.path.join(
        Config.ckpt_dir,
        "strict_train_only_EP3_summary.csv"
    )

    summary_df.to_csv(summary_path, index=False)

    print("\nSaved summary to:", summary_path)
    print(summary_df.round(4).to_string(index=False))

    return summary_df


def print_label_distribution(name, dataset):
    labels = dataset.endpoints[:, 0].numpy().astype(int)
    unique_labels, label_counts = np.unique(labels, return_counts=True)
    print(f"{name} EP3 label distribution:", dict(zip(unique_labels, label_counts)))


if __name__ == "__main__":
    os.makedirs(Config.ckpt_dir, exist_ok=True)
    set_seed(Config.seed)

    train_dataset = MedDataset(Config.train_json_path)
    internal_dataset = MedDataset(Config.internal_json_path)
    external_dataset = MedDataset(Config.external_json_path)

    sample = train_dataset[0]

    brainiac_dim = sample[1].shape[0]
    radiomics_dim = sample[2].shape[0]
    clinical_dim = sample[3].shape[0]

    print("brainiac dim :", brainiac_dim)
    print("radiomics dim:", radiomics_dim)
    print("clinical dim :", clinical_dim)
    print("endpoint dim :", sample[4].shape[0])

    print_label_distribution("Train", train_dataset)
    print_label_distribution("Internal", internal_dataset)
    print_label_distribution("External", external_dataset)

    model = LMDNet(
        brainiac_dim=brainiac_dim,
        radiomics_dim=radiomics_dim,
        clinical_dim=clinical_dim
    ).to(Config.device)

    last_path = train_until_train_auc(
        model=model,
        train_dataset=train_dataset
    )

    evaluate_and_save_csv(
        ckpt_path=last_path,
        train_dataset=train_dataset,
        internal_dataset=internal_dataset,
        external_dataset=external_dataset,
        brainiac_dim=brainiac_dim,
        radiomics_dim=radiomics_dim,
        clinical_dim=clinical_dim
    )
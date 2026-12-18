"""
train.py
========
On-the-fly ECG spectrogram training with ResNet on GPU.

Requirements (Python 3.11 or 3.12):
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    pip install wfdb scipy scikit-learn tqdm pandas numpy

Usage:
    python train.py                        # default settings
    python train.py --epochs 100 --batch-size 64
    python train.py --resume               # resume from last checkpoint
    python train.py --model resnet18       # faster, smaller model
    python train.py --windows              # Windows mode: disables torch.compile
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from scipy.signal import butter, filtfilt, decimate
from tqdm import tqdm
import wfdb

# ── Constants ─────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
CSV_PATH    = BASE_DIR / "report_vectors.csv"
CKPT_LAST   = BASE_DIR / "checkpoint_last.pt"
CKPT_BEST   = BASE_DIR / "checkpoint_best.pt"
SPLIT_TRAIN = BASE_DIR / "split_train.csv"
SPLIT_VAL   = BASE_DIR / "split_val.csv"
SPLIT_TEST  = BASE_DIR / "split_test.csv"
NUM_CLASSES     = 6
DECIMATE_FACTOR = 5        # 500 Hz → 100 Hz (safe: max diagnostic freq = 40 Hz)
FS_RESAMPLED    = 100
BP_LOW, BP_HIGH = 0.5, 40.0

LABEL_NAMES = [
    "ischemia", "infarct", "arrhythmia",
    "conduction", "nonspecific_structural", "normal_clean",
]


# ── Dataset ───────────────────────────────────────────────────────────────────
class ECGDataset(Dataset):
    # Butter coefficients are identical for every record (fs=500 Hz always).
    # Pre-compute once at class level so workers never recompute them.
    _nyq  = 0.5 * 500
    _b, _a = butter(4, [BP_LOW / _nyq, BP_HIGH / _nyq], btype="band")
    _N_OUT = 500 // DECIMATE_FACTOR * 10   # 1000 samples after decimation

    def __init__(self, df, augment=False):
        # Convert to plain numpy arrays — ~10× faster than pandas .iloc per sample
        self._paths      = df["waveform_path"].to_numpy()
        self._labels     = df[LABEL_NAMES].to_numpy(dtype=np.float32)  # (N, 6)
        self._augment_on = augment

    @staticmethod
    def _augment(sig):
        # Amplitude scale ±20%
        sig = sig * np.random.uniform(0.8, 1.2)
        # Additive Gaussian noise (SNR ~20 dB)
        sig = sig + np.random.normal(0, 0.05, sig.shape).astype(np.float32)
        # Random time shift up to 10% of signal length
        shift = np.random.randint(-100, 100)
        sig = np.roll(sig, shift, axis=1)
        return sig

    def __len__(self):
        return len(self._labels)

    def __getitem__(self, idx):
        label    = self._labels[idx]          # (6,) float32
        rec_path = str(BASE_DIR / self._paths[idx])

        # Fast path: load pre-cached (12, 1000) float32 array if available
        cache_path = rec_path + ".sig.npy"
        if os.path.exists(cache_path):
            sig = np.load(cache_path)
            if self._augment_on:
                sig = self._augment(sig)
            return torch.from_numpy(sig), torch.from_numpy(label)

        # Slow path: live preprocessing (fallback before cache_signals.py is run)
        try:
            record  = wfdb.rdrecord(rec_path)
            signals = record.p_signal          # (n_samples, n_leads)

            out = np.empty((signals.shape[1], self._N_OUT), dtype=np.float32)
            for i in range(signals.shape[1]):
                sig = signals[:, i]
                if not np.isfinite(sig).all():
                    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
                sig = (sig - sig.mean()) / (sig.std() + 1e-8)
                sig = filtfilt(self._b, self._a, sig)
                sig = decimate(sig, DECIMATE_FACTOR, ftype="fir", zero_phase=True)
                out[i] = sig.astype(np.float32)

            return torch.from_numpy(out), torch.from_numpy(label)

        except Exception:
            # Sentinel: all -1 flags this sample as invalid in run_epoch
            return torch.zeros(12, self._N_OUT, dtype=torch.float32), \
                   torch.full((NUM_CLASSES,), -1.0)


# ── 1D Residual CNN ───────────────────────────────────────────────────────────
# Processes (B, 12, 1000) raw signals directly — no CWT needed.
# Standard approach in ECG literature (Rajpurkar 2017, PhysioNet challenges).
# Each residual block: two 1D convolutions with a skip connection.

class _ResBlock1D(nn.Module):
    def __init__(self, channels, kernel_size=7, dropout=0.2):
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(channels, kernel_size=kernel_size, out_channels=channels,
                      padding=pad, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.net(x) + x)


class _DownBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=7, dropout=0.2):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, stride=2, padding=pad, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.skip = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm1d(out_ch),
        )
        self.res  = _ResBlock1D(out_ch, kernel_size, dropout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.res(self.relu(self.conv(x) + self.skip(x)))


def build_model(arch="resnet1d"):
    # arch argument kept for CLI compatibility; only one option now
    return nn.Sequential(
        # Stem: (B,12,1000) → (B,64,250)
        nn.Conv1d(12, 64, kernel_size=15, stride=2, padding=7, bias=False),
        nn.BatchNorm1d(64), nn.ReLU(inplace=True),
        nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        # Residual stages: progressive downsampling + channel expansion
        _ResBlock1D(64),
        _DownBlock1D(64,  128),   # → (B,128,~62)
        _ResBlock1D(128),
        _DownBlock1D(128, 256),   # → (B,256,~31)
        _ResBlock1D(256),
        _DownBlock1D(256, 512),   # → (B,512,~16)
        _ResBlock1D(512),
        # Global pooling + classifier
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(512, NUM_CLASSES),
    )


# ── Helpers ───────────────────────────────────────────────────────────────────
def vram_str(device):
    if device.type != "cuda":
        return ""
    used  = torch.cuda.memory_allocated(device)  / 1024**3
    total = torch.cuda.get_device_properties(device).total_memory / 1024**3
    return f"{used:.1f}/{total:.1f}GB"


def run_epoch(model, loader, criterion, optimizer, scaler, device, train):
    model.train() if train else model.eval()
    total_loss = 0.0
    total      = 0

    # Per-class TP / FP / FN accumulated on GPU for precision/recall/F1
    gpu_tp = torch.zeros(NUM_CLASSES, dtype=torch.int64, device=device)
    gpu_fp = torch.zeros(NUM_CLASSES, dtype=torch.int64, device=device)
    gpu_fn = torch.zeros(NUM_CLASSES, dtype=torch.int64, device=device)

    tag = "train" if train else "val  "
    bar = tqdm(loader, desc=tag, unit="batch", dynamic_ncols=True)

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch_idx, (inputs, labels) in enumerate(bar):
            # Filter error-sentinel rows (all -1)
            valid = (labels >= 0).all(dim=1)
            if not valid.any():
                continue
            signals = inputs[valid].to(device, non_blocking=True)
            labels  = labels[valid].to(device, non_blocking=True)   # (B, 6)

            with torch.amp.autocast("cuda"):
                outputs = model(signals)                             # (B, 6) logits
                loss    = criterion(outputs, labels)

            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            n = labels.size(0)
            total_loss += loss.item() * n
            total      += n

            preds = (outputs.sigmoid() > 0.5)                       # (B, 6) bool
            true  = labels.bool()
            gpu_tp += (preds &  true).sum(dim=0)
            gpu_fp += (preds & ~true).sum(dim=0)
            gpu_fn += (~preds & true).sum(dim=0)

            # Macro F1 for progress bar (cheap approximation mid-epoch)
            if batch_idx % 10 == 0:
                tp = gpu_tp.float(); fp = gpu_fp.float(); fn = gpu_fn.float()
                prec = tp / (tp + fp + 1e-8)
                rec  = tp / (tp + fn + 1e-8)
                f1   = (2 * prec * rec / (prec + rec + 1e-8)).mean().item()
                bar.set_postfix(
                    loss=f"{total_loss / total:.4f}",
                    f1=f"{f1:.3f}",
                    vram=vram_str(device),
                )

    bar.close()
    tp = gpu_tp.cpu().float().numpy()
    fp = gpu_fp.cpu().float().numpy()
    fn = gpu_fn.cpu().float().numpy()
    return total_loss / total, tp, fp, fn


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--batch-size", type=int,   default=512)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--workers",    type=int,   default=8)
    parser.add_argument("--model",      default="resnet1d")
    parser.add_argument("--resume",     action="store_true")
    parser.add_argument("--windows",    action="store_true",
                        help="Windows compatibility mode: disables torch.compile")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # ── Data splits ───────────────────────────────────────────────────────────
    splits_exist = SPLIT_TRAIN.exists() and SPLIT_VAL.exists() and SPLIT_TEST.exists()

    if splits_exist:
        train_df = pd.read_csv(SPLIT_TRAIN)
        val_df   = pd.read_csv(SPLIT_VAL)
        test_df  = pd.read_csv(SPLIT_TEST)
        print("Loaded existing splits from disk.")
    else:
        df = pd.read_csv(CSV_PATH)
        df = df.dropna(subset=["waveform_path"])
        # Require at least one positive label
        df = df[df[LABEL_NAMES].sum(axis=1) > 0].reset_index(drop=True)

        # Split by subject_id so all ECGs from one patient stay in one split.
        subjects = df["subject_id"].unique()
        train_subj, tmp_subj = train_test_split(subjects, test_size=0.2, random_state=42)
        val_subj,  test_subj = train_test_split(tmp_subj,  test_size=0.5, random_state=42)

        train_df = df[df["subject_id"].isin(train_subj)].reset_index(drop=True)
        val_df   = df[df["subject_id"].isin(val_subj)].reset_index(drop=True)
        test_df  = df[df["subject_id"].isin(test_subj)].reset_index(drop=True)

        train_df.to_csv(SPLIT_TRAIN, index=False)
        val_df.to_csv(SPLIT_VAL,     index=False)
        test_df.to_csv(SPLIT_TEST,   index=False)
        print("Created and saved new subject-level splits to disk.")

    print(f"Train : {len(train_df):,}  |  Val : {len(val_df):,}  |  Test : {len(test_df):,}")

    train_loader = DataLoader(ECGDataset(train_df, augment=True),  batch_size=args.batch_size,
                              shuffle=True,
                              num_workers=args.workers, prefetch_factor=2,
                              pin_memory=True, persistent_workers=args.workers > 0)
    val_loader   = DataLoader(ECGDataset(val_df,   augment=False), batch_size=args.batch_size,
                              shuffle=False, num_workers=args.workers, prefetch_factor=2,
                              pin_memory=True, persistent_workers=args.workers > 0)

    # ── Model, loss, optimiser ────────────────────────────────────────────────
    model = build_model(args.model).to(device)

    if args.windows:
        # torch.compile often fails on Windows because of Triton/Inductor issues.
        # Keep the same model and training loop, but run in normal eager mode.
        print("Windows mode enabled: torch.compile disabled, running eager mode")
    else:
        try:
            model = torch.compile(model)
            print("torch.compile enabled")
        except Exception as e:
            print(f"torch.compile unavailable ({e.__class__.__name__}), running eager mode")

    # pos_weight balances each class: (neg_count / pos_count) per class.
    # With multi-label, each class is an independent binary problem.
    pos_counts = torch.tensor(
        train_df[LABEL_NAMES].sum(axis=0).values, dtype=torch.float32
    )
    neg_counts = len(train_df) - pos_counts
    pos_weight = (neg_counts / pos_counts.clamp(min=1)).to(device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler    = torch.amp.GradScaler("cuda")

    start_epoch    = 0
    best_val_loss  = float("inf")

    # ── Resume ────────────────────────────────────────────────────────────────
    if args.resume and CKPT_LAST.exists():
        ckpt = torch.load(CKPT_LAST, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch   = ckpt["epoch"] + 1
        best_val_loss = ckpt["best_val_loss"]
        print(f"Resumed from epoch {ckpt['epoch']}  (best val loss: {best_val_loss:.4f})")

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        vram_info = f"  VRAM {vram_str(device)}" if device.type == "cuda" else ""
        print(f"\nEpoch {epoch + 1}/{args.epochs}{vram_info}")

        train_loss, _, _, _            = run_epoch(model, train_loader, criterion,
                                                   optimizer, scaler, device, train=True)
        val_loss, v_tp, v_fp, v_fn     = run_epoch(model, val_loader,   criterion,
                                                   optimizer, scaler, device, train=False)
        scheduler.step()

        # Per-class precision, recall, F1
        prec  = v_tp / (v_tp + v_fp + 1e-8)
        rec   = v_tp / (v_tp + v_fn + 1e-8)
        f1    = 2 * prec * rec / (prec + rec + 1e-8)
        macro_f1 = f1.mean()

        print(f"  train loss {train_loss:.4f}"
              f"  |  val loss {val_loss:.4f}  macro-F1 {macro_f1:.3f}"
              f"  |  lr {scheduler.get_last_lr()[0]:.2e}")

        print("  Per-class val (precision / recall / F1):")
        for i, name in enumerate(LABEL_NAMES):
            print(f"    [{i}] {name:<25s}  "
                  f"P {prec[i]:.3f}  R {rec[i]:.3f}  F1 {f1[i]:.3f}")

        # ── Checkpoint: always overwrite last ─────────────────────────────────
        ckpt = {
            "epoch":         epoch,
            "model":         model.state_dict(),
            "optimizer":     optimizer.state_dict(),
            "scheduler":     scheduler.state_dict(),
            "scaler":        scaler.state_dict(),
            "best_val_loss": best_val_loss,
            "args":          vars(args),
        }
        torch.save(ckpt, CKPT_LAST)

        # ── Checkpoint: only overwrite best when val improves ─────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt["best_val_loss"] = best_val_loss
            torch.save(ckpt, CKPT_BEST)
            print(f"  ✓ best model saved  (val loss {best_val_loss:.4f})")

    print("\nTraining complete.")
    print(f"  Last checkpoint : {CKPT_LAST}")
    print(f"  Best checkpoint : {CKPT_BEST}")


if __name__ == "__main__":
    main()

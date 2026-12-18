"""
compute_losses.py
=================
Record the trained model's loss on every ECG in one split.

Loads a checkpoint written by train.py, runs it over the chosen split, and
writes predictions_with_losses_<split>.csv with one loss per label and
their mean (loss_mean) for each record. SliceFinder searches over loss_mean.

Run:
    python compute_losses.py --split test --checkpoint checkpoint_best.pt
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from train import (
    BASE_DIR,
    CKPT_BEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    SPLIT_TEST,
    LABEL_NAMES,
    NUM_CLASSES,
    ECGDataset,
    build_model,
)


OUTPUT_COLS = [
    "subject_id",
    "study_id",
    "loss_mean",
    "valid_signal",
    "waveform_path",
    "loss_sum",
    "loss_ischemia",
    "loss_infarct",
    "loss_arrhythmia",
    "loss_conduction",
    "loss_nonspecific_structural",
    "loss_normal_clean",
]


def get_split_path(split):
    if split == "train":
        return SPLIT_TRAIN
    if split == "val":
        return SPLIT_VAL
    return SPLIT_TEST


def load_model(checkpoint_path, device):
    model = build_model().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    clean_state_dict = {}
    for key, value in checkpoint["model"].items():
        clean_key = key.replace("_orig_mod.", "")
        clean_state_dict[clean_key] = value

    model.load_state_dict(clean_state_dict)
    model.eval()

    return model, checkpoint.get("epoch", "?")


def make_loader(df, batch_size, workers, device):
    if workers == 0:
        return DataLoader(
            ECGDataset(df, augment=False),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

    return DataLoader(
        ECGDataset(df, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        prefetch_factor=2,
        persistent_workers=True,
    )


def check_columns(df, split_path):
    needed_cols = ["subject_id", "study_id", "waveform_path"] + LABEL_NAMES
    missing_cols = []

    for col in needed_cols:
        if col not in df.columns:
            missing_cols.append(col)

    if len(missing_cols) > 0:
        raise ValueError(f"Missing columns in {split_path.name}: {missing_cols}")


def get_output_path(output, split):
    if output is None:
        return BASE_DIR / f"predictions_with_losses_{split}.csv"

    output_path = Path(output)
    if output_path.is_absolute():
        return output_path

    return BASE_DIR / output_path


def compute_batch_losses(model, signals, labels, device):
    valid_mask = (labels >= 0).all(dim=1)
    valid_np = valid_mask.cpu().numpy()

    batch_size = labels.shape[0]
    losses_np = np.full((batch_size, NUM_CLASSES), np.nan, dtype=np.float32)

    if valid_mask.any():
        x = signals[valid_mask].to(device, non_blocking=True)
        y = labels[valid_mask].to(device, non_blocking=True)

        logits = model(x)
        losses = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        losses_np[valid_np] = losses.cpu().numpy()

    return losses_np, valid_np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--checkpoint", default=CKPT_BEST.name)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    # Step 1 - choose device
    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Device: {device}")

    # Step 2 - load split
    split_path = get_split_path(args.split)
    if not split_path.exists():
        raise FileNotFoundError(f"Could not find {split_path}. Run train.py first.")

    df = pd.read_csv(split_path)
    check_columns(df, split_path)
    print(f"Loaded {args.split} split: {len(df):,} rows")

    # Step 3 - load model checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = BASE_DIR / checkpoint_path

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Could not find checkpoint: {checkpoint_path}")

    model, epoch = load_model(checkpoint_path, device)
    print(f"Loaded checkpoint: {checkpoint_path.name} from epoch {epoch}")

    # Step 4 - compute losses
    loader = make_loader(df, args.batch_size, args.workers, device)

    output_parts = []
    row_start = 0
    invalid_count = 0

    with torch.no_grad():
        for signals, labels in tqdm(loader, desc="Computing losses", unit="batch"):
            batch_size = labels.shape[0]

            rows = df.iloc[row_start:row_start + batch_size][
                ["subject_id", "study_id", "waveform_path"]
            ].copy()
            row_start += batch_size

            losses_np, valid_np = compute_batch_losses(model, signals, labels, device)
            invalid_count += int((valid_np == 0).sum())

            rows["valid_signal"] = valid_np.astype(int)

            for i, name in enumerate(LABEL_NAMES):
                rows[f"loss_{name}"] = losses_np[:, i]

            rows["loss_mean"] = np.where(valid_np, np.nanmean(losses_np, axis=1), np.nan)
            rows["loss_sum"] = np.where(valid_np, np.nansum(losses_np, axis=1), np.nan)

            output_parts.append(rows)

    # Step 5 - save output
    results = pd.concat(output_parts, ignore_index=True)
    results = results[OUTPUT_COLS]

    output_path = get_output_path(args.output, args.split)
    results.to_csv(output_path, index=False)

    valid_results = results[results["valid_signal"] == 1]

    print("\nFinished computing losses")
    print(f"Rows saved  : {len(results):,}")
    print(f"Valid rows  : {len(valid_results):,}")
    print(f"Invalid rows: {invalid_count:,}")
    print(f"Mean loss   : {valid_results['loss_mean'].mean():.4f}")
    print(f"Output file : {output_path}")


if __name__ == "__main__":
    main()

"""
build_synthetic_slice_features.py

Creates synthetic slice features for the instructor/demo pipeline.

This script keeps the real open-access ECG identifiers from split_test.csv
(subject_id and study_id), but creates fake clinical slice features. It does
not use MIMIC-IV clinical, MIMIC-IV-ED, or BigQuery.

Default output:
    slice_features_test.csv

Example:
    python build_synthetic_slice_features.py --split test --seed 42
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).parent

MERGE_KEYS = ["subject_id", "study_id"]

NUMERIC_FEATURES = [
    "age",
    "heart_rate", "sbp", "dbp", "resp_rate", "temperature", "spo2",
    "weight", "height", "bmi",
]

CATEGORICAL_FEATURES = ["gender", "race", "marital_status"]

OUTPUT_COLUMNS = MERGE_KEYS + NUMERIC_FEATURES + CATEGORICAL_FEATURES


def add_missing(values, missing_prob, rng):
    values = values.astype("float64")
    missing = rng.random(len(values)) < missing_prob
    values[missing] = np.nan
    return values


def clean_ids(df):
    for col in MERGE_KEYS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


def get_split_path(split):
    return BASE_DIR / f"split_{split}.csv"


def make_base_features(keys, rng):
    n = len(keys)

    age = rng.normal(62, 17, n).clip(18, 95).round()

    gender = rng.choice(["F", "M"], size=n, p=[0.52, 0.48])
    race = rng.choice(
        ["WHITE", "BLACK", "HISPANIC/LATINO", "ASIAN", "OTHER", "UNKNOWN"],
        size=n,
        p=[0.56, 0.17, 0.11, 0.06, 0.07, 0.03],
    )
    marital_status = rng.choice(
        ["MARRIED", "SINGLE", "WIDOWED", "DIVORCED", "missing"],
        size=n,
        p=[0.42, 0.31, 0.12, 0.10, 0.05],
    )

    height = rng.normal(67, 4, n).clip(55, 80)
    weight = rng.normal(180, 45, n).clip(85, 340)
    bmi = 703 * weight / (height ** 2)

    heart_rate = rng.normal(82, 18, n).clip(35, 170)
    sbp = rng.normal(128, 24, n).clip(75, 230)
    dbp = rng.normal(74, 14, n).clip(35, 135)
    resp_rate = rng.normal(18, 4, n).clip(8, 40)
    temperature = rng.normal(98.4, 1.2, n).clip(94, 104)
    spo2 = rng.normal(96, 3, n).clip(75, 100)

    features = keys.copy()
    features["age"] = age
    features["heart_rate"] = heart_rate
    features["sbp"] = sbp
    features["dbp"] = dbp
    features["resp_rate"] = resp_rate
    features["temperature"] = temperature
    features["spo2"] = spo2
    features["weight"] = weight
    features["height"] = height
    features["bmi"] = bmi
    features["gender"] = gender
    features["race"] = race
    features["marital_status"] = marital_status

    return features


def align_features_with_losses(features, losses_path, high_loss_fraction, rng):
    if not losses_path.exists():
        print(f"Loss file not found, skipping loss alignment: {losses_path}")
        return features

    losses = pd.read_csv(losses_path, low_memory=False)
    losses = clean_ids(losses)

    if "loss_mean" not in losses.columns:
        print("loss_mean not found in loss file, skipping loss alignment.")
        return features

    loss_cols = MERGE_KEYS + ["loss_mean"]
    losses = losses[loss_cols].copy()

    features = features.merge(losses, on=MERGE_KEYS, how="left")
    threshold = features["loss_mean"].quantile(1.0 - high_loss_fraction)
    high_loss = features["loss_mean"] >= threshold

    if high_loss.sum() == 0:
        features = features.drop(columns=["loss_mean"])
        return features

    # Make the synthetic clinical features visibly different for high-loss ECGs.
    # This is only for an instructor/demo pipeline, not for clinical conclusions.
    features.loc[high_loss, "age"] = (
        features.loc[high_loss, "age"] + rng.normal(12, 5, int(high_loss.sum()))
    ).clip(18, 95)

    features.loc[high_loss, "heart_rate"] = (
        features.loc[high_loss, "heart_rate"] + rng.normal(22, 8, int(high_loss.sum()))
    ).clip(35, 170)

    features.loc[high_loss, "sbp"] = (
        features.loc[high_loss, "sbp"] + rng.normal(28, 10, int(high_loss.sum()))
    ).clip(75, 230)

    features.loc[high_loss, "spo2"] = (
        features.loc[high_loss, "spo2"] - rng.normal(4, 2, int(high_loss.sum()))
    ).clip(75, 100)

    features.loc[high_loss, "weight"] = (
        features.loc[high_loss, "weight"] + rng.normal(35, 15, int(high_loss.sum()))
    ).clip(85, 340)

    features.loc[high_loss, "bmi"] = (
        703 * features.loc[high_loss, "weight"] / (features.loc[high_loss, "height"] ** 2)
    ).clip(12, 60)

    high_loss_idx = features.index[high_loss]
    features.loc[high_loss_idx, "marital_status"] = rng.choice(
        ["WIDOWED", "DIVORCED", "SINGLE"],
        size=len(high_loss_idx),
        p=[0.45, 0.25, 0.30],
    )

    features = features.drop(columns=["loss_mean"])
    print(f"Aligned synthetic features with top {high_loss_fraction:.0%} loss rows.")
    print(f"High-loss synthetic rows: {int(high_loss.sum()):,} / {len(features):,}")

    return features


def add_realistic_missingness(features, rng):
    features["heart_rate"] = add_missing(features["heart_rate"].to_numpy(), 0.18, rng)
    features["sbp"] = add_missing(features["sbp"].to_numpy(), 0.10, rng)
    features["dbp"] = add_missing(features["dbp"].to_numpy(), 0.10, rng)
    features["resp_rate"] = add_missing(features["resp_rate"].to_numpy(), 0.20, rng)
    features["temperature"] = add_missing(features["temperature"].to_numpy(), 0.25, rng)
    features["spo2"] = add_missing(features["spo2"].to_numpy(), 0.18, rng)
    features["weight"] = add_missing(features["weight"].to_numpy(), 0.12, rng)
    features["height"] = add_missing(features["height"].to_numpy(), 0.15, rng)
    features["bmi"] = add_missing(features["bmi"].to_numpy(), 0.16, rng)
    return features


def print_summary(features):
    print("\nFeature summary:")
    for col in features.columns:
        if col in MERGE_KEYS:
            continue

        missing = features[col].isna().mean() * 100
        unique = features[col].nunique(dropna=True)
        print(f"  {col:<16s} missing {missing:5.1f}%   unique {unique:>6}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--output", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--losses", default=None)
    parser.add_argument("--no-loss-alignment", action="store_true")
    parser.add_argument("--high-loss-fraction", type=float, default=0.20)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    # Load real ECG identifiers from the split file.
    split_path = get_split_path(args.split)
    if not split_path.exists():
        raise FileNotFoundError(f"Could not find {split_path}. Run train.py first.")

    split_df = pd.read_csv(split_path, low_memory=False)
    split_df = clean_ids(split_df)

    for col in MERGE_KEYS:
        if col not in split_df.columns:
            raise ValueError(f"Missing required column in {split_path.name}: {col}")

    keys = split_df[MERGE_KEYS].copy()
    keys = keys.dropna(subset=MERGE_KEYS).drop_duplicates(MERGE_KEYS)

    print(f"Loaded {args.split} split: {len(split_df):,} rows")
    print(f"Unique key rows     : {len(keys):,}")

    # Create fake clinical slice features.
    features = make_base_features(keys, rng)

    # Make synthetic features produce visible slices for the actual model losses.
    if args.losses is None:
        losses_path = BASE_DIR / f"predictions_with_losses_{args.split}.csv"
    else:
        losses_path = Path(args.losses)
        if not losses_path.is_absolute():
            losses_path = BASE_DIR / losses_path

    if not args.no_loss_alignment:
        features = align_features_with_losses(
            features,
            losses_path,
            args.high_loss_fraction,
            rng,
        )

    # Add missing values and save.
    features = add_realistic_missingness(features, rng)
    features = features[OUTPUT_COLUMNS]

    if args.output is None:
        output_path = BASE_DIR / f"slice_features_{args.split}.csv"
    else:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = BASE_DIR / output_path

    features.to_csv(output_path, index=False)

    print("\nFinished building synthetic slice features")
    print(f"Rows saved : {len(features):,}")
    print(f"Columns    : {len(features.columns):,}")
    print(f"Output     : {output_path}")
    print_summary(features)


if __name__ == "__main__":
    main()

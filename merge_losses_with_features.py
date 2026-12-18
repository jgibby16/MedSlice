"""
merge_losses_with_features.py
=============================
Merge per-example model losses with SliceFinder feature columns.

Example:
    python merge_losses_with_features.py \
        --losses predictions_with_losses_test.csv \
        --features slice_features_test.csv \
        --output ecg_slicefinder_input_test.csv
"""

import argparse
from pathlib import Path

import pandas as pd


MERGE_KEYS = ["subject_id", "study_id"]


def normalize_ids(df):
    for col in MERGE_KEYS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


def check_required_columns(df, name):
    missing = [col for col in MERGE_KEYS if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def print_missing_summary(df, feature_cols):
    print("\nFeature missingness after merge:")
    for col in feature_cols:
        missing = df[col].isna().mean() * 100
        unique = df[col].nunique(dropna=True)
        print(f"  {col:<20s} missing {missing:5.1f}%   unique {unique:>6}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--losses", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", default="ecg_slicefinder_input_test.csv")
    args = parser.parse_args()

    losses_path = Path(args.losses)
    features_path = Path(args.features)

    if not losses_path.exists():
        raise FileNotFoundError(f"Could not find losses file: {losses_path}")
    if not features_path.exists():
        raise FileNotFoundError(f"Could not find features file: {features_path}")

    losses = pd.read_csv(losses_path, low_memory=False)
    features = pd.read_csv(features_path, low_memory=False)

    normalize_ids(losses)
    normalize_ids(features)

    check_required_columns(losses, "losses file")
    check_required_columns(features, "features file")

    print(f"Loaded losses : {losses.shape}")
    print(f"Loaded features: {features.shape}")

    if features.duplicated(MERGE_KEYS).any():
        duplicate_count = features.duplicated(MERGE_KEYS).sum()
        print(f"WARNING: features had {duplicate_count:,} duplicate key rows; keeping first.")
        features = features.drop_duplicates(MERGE_KEYS, keep="first")

    if losses.duplicated(MERGE_KEYS).any():
        duplicate_count = losses.duplicated(MERGE_KEYS).sum()
        print(f"WARNING: losses has {duplicate_count:,} duplicate key rows.")

    feature_cols = [col for col in features.columns if col not in MERGE_KEYS]

    merged = losses.merge(
        features,
        on=MERGE_KEYS,
        how="left",
        validate="many_to_one",
    )

    matched = merged[feature_cols].notna().any(axis=1).sum() if feature_cols else 0

    output_path = Path(args.output)
    merged.to_csv(output_path, index=False)

    print("\nFinished merge")
    print(f"Rows saved       : {len(merged):,}")
    print(f"Feature matches  : {matched:,} / {len(merged):,}")
    print(f"Output           : {output_path}")

    if feature_cols:
        print_missing_summary(merged, feature_cols)


if __name__ == "__main__":
    main()

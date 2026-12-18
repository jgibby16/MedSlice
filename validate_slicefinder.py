"""
Validate SliceFinder with synthetic bad slices.

The script loads the merged ECG SliceFinder table, injects known bad slices,
runs SliceFinder, and checks how well the found slices recover the injected
ones.

Example:
    python validate_slicefinder_synthetic.py --input ecg_slicefinder_input_test.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from slicefinder import (
    Slice,
    make_slice_dataframe,
    make_predicates,
    lattice_search,
    get_slice_mask,
    summarize_slice,
    describe_slice,
)

def pick_one_literal_slice(predicates, slice_df, rng, min_size, max_fraction):
    candidates = []

    for pred in predicates:
        slc = Slice((pred,))
        mask = get_slice_mask(slc, slice_df)
        size = int(mask.sum())
        support = size / len(slice_df)

        if size >= min_size and support <= max_fraction:
            candidates.append(slc)

    if len(candidates) == 0:
        raise ValueError("No valid one-literal injected slice candidates found.")

    return candidates[rng.integers(0, len(candidates))]

def pick_two_literal_slice(predicates, slice_df, rng, min_size, max_fraction, max_tries=500):
    predicates = list(predicates)

    for _ in range(max_tries):
        pred_a, pred_b = rng.choice(predicates, size=2, replace=False)

        if pred_a[0] == pred_b[0]:
            continue

        slc = Slice(tuple(sorted((pred_a, pred_b))))
        mask = get_slice_mask(slc, slice_df)
        size = int(mask.sum())
        support = size / len(slice_df)

        if size >= min_size and support <= max_fraction:
            return slc

    return None

def pick_injected_slices(slice_df, predicates, args, rng):
    injected_slices = []
    used = set()

    tries = 0
    while len(injected_slices) < args.num_injected_slices and tries < 1000:
        tries += 1

        use_two_literals = rng.random() < args.two_literal_fraction

        if use_two_literals:
            slc = pick_two_literal_slice(
                predicates,
                slice_df,
                rng,
                min_size=args.injection_min_size,
                max_fraction=args.injection_max_fraction,
            )

            if slc is None:
                slc = pick_one_literal_slice(
                    predicates,
                    slice_df,
                    rng,
                    min_size=args.injection_min_size,
                    max_fraction=args.injection_max_fraction,
                )
        else:
            slc = pick_one_literal_slice(
                predicates,
                slice_df,
                rng,
                min_size=args.injection_min_size,
                max_fraction=args.injection_max_fraction,
            )

        key = frozenset(slc.predicates)

        if key not in used:
            injected_slices.append(slc)
            used.add(key)

    if len(injected_slices) == 0:
        raise ValueError("Could not choose any injected slices.")

    return injected_slices

def get_union_mask(slices, slice_df):
    mask = np.zeros(len(slice_df), dtype=bool)

    for slc in slices:
        mask = mask | get_slice_mask(slc, slice_df)

    return mask

def make_fake_losses(truth_mask, rng, flip_probability, low_loss, high_loss):
    losses = np.full(len(truth_mask), low_loss, dtype=float)

    # Add small noise so variances are not zero.
    losses = losses + rng.normal(0.0, 0.002, size=len(losses))
    losses = np.clip(losses, 0.0, None)

    flipped_mask = truth_mask & (rng.random(len(truth_mask)) < flip_probability)
    losses[flipped_mask] = high_loss + rng.normal(0.0, 0.02, size=int(flipped_mask.sum()))
    losses = np.clip(losses, 0.0, None)

    return losses, flipped_mask

def score_slices(found_slices, injected_slices, slice_df):
    truth_mask = get_union_mask(injected_slices, slice_df)
    found_mask = get_union_mask(found_slices, slice_df)

    overlap = int((truth_mask & found_mask).sum())
    found_count = int(found_mask.sum())
    truth_count = int(truth_mask.sum())

    precision = overlap / found_count if found_count > 0 else 0.0
    recall = overlap / truth_count if truth_count > 0 else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return precision, recall, f1, truth_count, found_count, overlap

def summarize_found_slices(found_slices, slice_df, losses, truth_mask):
    rows = []

    for slc in found_slices:
        row = summarize_slice(slc, slice_df, losses)

        mask = get_slice_mask(slc, slice_df)
        row["overlap_with_truth"] = int((mask & truth_mask).sum())
        row["precision_vs_truth"] = row["overlap_with_truth"] / int(mask.sum())

        rows.append(row)

    return pd.DataFrame(rows)

def make_summary_row(args, slice_df, injected_slices, found_slices,
                     precision, recall, f1, truth_count, found_count, overlap):
    return {
        "seed": args.seed,
        "num_rows": len(slice_df),
        "num_injected_slices": len(injected_slices),
        "num_found_slices": len(found_slices),
        "truth_union_size": truth_count,
        "found_union_size": found_count,
        "overlap_size": overlap,
        "precision": precision,
        "recall": recall,
        "f1_accuracy": f1,
        "injected_slices": " | ".join(describe_slice(slc) for slc in injected_slices),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="ecg_slicefinder_input_test.csv")
    parser.add_argument("--output", default="synthetic_slicefinder_results.csv")
    parser.add_argument("--summary", default="synthetic_slicefinder_summary.csv")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-injected-slices", type=int, default=3)
    parser.add_argument("--two-literal-fraction", type=float, default=0.5)

    parser.add_argument("--flip-probability", type=float, default=0.5)
    parser.add_argument("--low-loss", type=float, default=0.02)
    parser.add_argument("--high-loss", type=float, default=1.0)

    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--effect-threshold", type=float, default=0.2)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--max-literals", type=int, default=2)

    parser.add_argument("--min-slice-size", type=int, default=50)
    parser.add_argument("--injection-min-size", type=int, default=100)
    parser.add_argument("--injection-max-fraction", type=float, default=0.35)

    parser.add_argument("--num-bins", type=int, default=4)
    parser.add_argument("--max-categories", type=int, default=20)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    # Step 1 - load input
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Could not find input file: {input_path}")

    df = pd.read_csv(input_path, low_memory=False)
    print(f"Loaded input: {df.shape}")

    # Step 2 - bin features like slicefinder.py
    slice_df = make_slice_dataframe(
        df,
        num_bins=args.num_bins,
        max_categories=args.max_categories,
    )

    predicates = make_predicates(
        slice_df,
        min_slice_size=args.min_slice_size,
    )

    print(f"Rows used           : {len(slice_df):,}")
    print(f"Slice features      : {len(slice_df.columns):,}")
    print(f"Candidate predicates: {len(predicates):,}")

    # Step 3 - inject synthetic bad slices
    injected_slices = pick_injected_slices(slice_df, predicates, args, rng)
    truth_mask = get_union_mask(injected_slices, slice_df)

    synthetic_losses, flipped_mask = make_fake_losses(
        truth_mask,
        rng,
        flip_probability=args.flip_probability,
        low_loss=args.low_loss,
        high_loss=args.high_loss,
    )

    print("\nInjected slices:")
    for slc in injected_slices:
        mask = get_slice_mask(slc, slice_df)
        print(f"  {describe_slice(slc)}  size={int(mask.sum()):,}")

    print(f"\nTruth union size : {int(truth_mask.sum()):,}")
    print(f"Flipped examples : {int(flipped_mask.sum()):,}")

    # Step 4 - run SliceFinder
    found_slices = lattice_search(
        slice_df,
        synthetic_losses,
        predicates,
        k=args.k,
        effect_threshold=args.effect_threshold,
        alpha=args.alpha,
        max_literals=args.max_literals,
    )

    # Step 5 - score against injected slices
    precision, recall, f1, truth_count, found_count, overlap = score_slices(
        found_slices,
        injected_slices,
        slice_df,
    )

    results = summarize_found_slices(
        found_slices,
        slice_df,
        synthetic_losses,
        truth_mask,
    )
    results.to_csv(args.output, index=False)

    summary_row = make_summary_row(
        args,
        slice_df,
        injected_slices,
        found_slices,
        precision,
        recall,
        f1,
        truth_count,
        found_count,
        overlap,
    )
    summary = pd.DataFrame([summary_row])
    summary.to_csv(args.summary, index=False)

    print("\nFinished synthetic validation")
    print(f"Found slices : {len(found_slices):,}")
    print(f"Precision    : {precision:.4f}")
    print(f"Recall       : {recall:.4f}")
    print(f"F1/Accuracy  : {f1:.4f}")
    print(f"Results file : {args.output}")
    print(f"Summary file : {args.summary}")

    if len(results) > 0:
        print("\nTop found slices:")
        print(results.head(args.k).to_string(index=False))

if __name__ == "__main__":
    main()

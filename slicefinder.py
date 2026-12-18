"""
slicefinder.py
==============
Search for patient groups where the model's loss is unusually high.

Bins the numeric features, builds one-condition rules such as
"age_bin == (67, 78]", and walks a lattice of rules with up to
--max-literals conditions. Each group is compared with all other records
using an effect size and Welch's t-test, with alpha-investing to limit
false discoveries. Writes the top --k groups to a CSV.

Run:
    python slicefinder.py --input ecg_slicefinder_input_test.csv --loss-column loss_mean
"""

import argparse
import heapq
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


NUMERIC_FEATURES = [
    "age",
    "heart_rate",
    "sbp",
    "dbp",
    "resp_rate",
    "temperature",
    "spo2",
    "weight",
    "height",
    "bmi",
]

CATEGORICAL_FEATURES = [
    "gender",
    "race",
    "marital_status",
]


@dataclass(frozen=True)
class Slice:
    predicates: tuple = field(default_factory=tuple)


def expand_slices(parents, num_literals, predicates, found_slices=None):
    children = set()
    found_sets = [frozenset(slc.predicates) for slc in (found_slices or [])]

    for parent in parents:
        used_features = {pred[0] for pred in parent.predicates}

        for pred in predicates:
            feature = pred[0]

            if feature in used_features:
                continue

            new_preds = tuple(sorted(parent.predicates + (pred,)))

            if len(new_preds) != num_literals:
                continue

            new_set = frozenset(new_preds)

            # Do not expand slices that are already covered by a found slice.
            if any(found_set.issubset(new_set) for found_set in found_sets):
                continue

            children.add(Slice(new_preds))

    return list(children)


def get_slice_mask(slc, df):
    mask = np.ones(len(df), dtype=bool)

    for feature, op, value in slc.predicates:
        col = df[feature].to_numpy()

        if op == "==":
            mask = mask & (col == value)
        elif op == "!=":
            mask = mask & (col != value)
        elif op == "<":
            mask = mask & (col < value)
        elif op == "<=":
            mask = mask & (col <= value)
        elif op == ">":
            mask = mask & (col > value)
        elif op == ">=":
            mask = mask & (col >= value)
        else:
            raise ValueError(f"Unknown predicate op: {op}")

    return mask


def get_effect_size(slc, df, losses):
    mask = get_slice_mask(slc, df)

    slice_losses = losses[mask]
    other_losses = losses[~mask]

    if len(slice_losses) < 2 or len(other_losses) < 2:
        return -np.inf

    slice_var = slice_losses.var(ddof=1)
    other_var = other_losses.var(ddof=1)
    denom = np.sqrt(slice_var + other_var)

    if denom == 0:
        return 0.0

    return np.sqrt(2.0) * (slice_losses.mean() - other_losses.mean()) / denom


def get_p_value(slc, df, losses):
    mask = get_slice_mask(slc, df)

    slice_losses = losses[mask]
    other_losses = losses[~mask]

    if len(slice_losses) < 2 or len(other_losses) < 2:
        return np.nan

    t_stat, p_two_sided = stats.ttest_ind(slice_losses, other_losses, equal_var=False)

    if np.isnan(t_stat) or np.isnan(p_two_sided):
        return np.nan

    if t_stat > 0:
        return p_two_sided / 2.0

    return 1.0 - (p_two_sided / 2.0)


def is_significant(slc, df, losses, alpha_wealth):
    if alpha_wealth <= 0:
        return False

    p_value = get_p_value(slc, df, losses)

    if np.isnan(p_value):
        return False

    return p_value <= alpha_wealth


def update_wealth(wealth, rejected, alpha=0.05, payout=None):
    if wealth <= 0 or wealth >= 1:
        return 0.0

    if payout is None:
        payout = alpha

    spent = wealth / (1.0 - wealth)

    if rejected:
        new_wealth = wealth + payout - spent
    else:
        new_wealth = wealth - spent

    return max(0.0, new_wealth)


def lattice_search(df, losses, predicates, k, effect_threshold, alpha=0.05, max_literals=2):
    found_slices = []
    failed_slices = []

    wealth = alpha
    num_literals = 1

    expanded_slices = expand_slices(
        [Slice()],
        num_literals,
        predicates,
        found_slices=found_slices,
    )

    while True:
        candidates = []
        tiebreak = 0

        # Step 1 - filter slices by effect size.
        for slc in expanded_slices:
            effect = get_effect_size(slc, df, losses)

            if effect >= effect_threshold:
                mask = get_slice_mask(slc, df)
                sort_key = (-int(mask.sum()), -effect)
                heapq.heappush(candidates, (sort_key, tiebreak, slc))
                tiebreak += 1
            else:
                failed_slices.append(slc)

        # Step 2 - test candidate slices for significance.
        while len(candidates) > 0:
            _, _, slc = heapq.heappop(candidates)

            if is_significant(slc, df, losses, wealth):
                found_slices.append(slc)
                wealth = update_wealth(wealth, rejected=1, alpha=alpha)

                if len(found_slices) == k:
                    return found_slices
            else:
                failed_slices.append(slc)
                wealth = update_wealth(wealth, rejected=0, alpha=alpha)

        # Step 3 - move to the next lattice level.
        num_literals += 1

        if max_literals is not None and num_literals > max_literals:
            break

        expanded_slices = expand_slices(
            failed_slices,
            num_literals,
            predicates,
            found_slices=found_slices,
        )

        if len(expanded_slices) == 0:
            break

    return found_slices


def make_numeric_bin(series, num_bins):
    values = pd.to_numeric(series, errors="coerce")
    binned = pd.Series(index=series.index, dtype="object")

    if values.notna().sum() < num_bins:
        binned[values.isna()] = "missing"
        binned[values.notna()] = "present"
        return binned.fillna("missing")

    try:
        binned = pd.qcut(values, q=num_bins, duplicates="drop").astype(str)
    except ValueError:
        binned[values.isna()] = "missing"
        binned[values.notna()] = "present"
        return binned.fillna("missing")

    binned = binned.astype("object")
    binned[values.isna()] = "missing"

    return binned.fillna("missing")


def clean_category_column(series, max_categories):
    values = series.astype("object").where(series.notna(), "missing")
    values = values.astype(str).str.strip()
    values = values.replace({"": "missing", "nan": "missing", "None": "missing"})

    counts = values.value_counts(dropna=False)
    keep_values = set(counts.head(max_categories).index)

    return values.where(values.isin(keep_values), "other")


def make_slice_dataframe(df, num_bins, max_categories):
    slice_df = pd.DataFrame(index=df.index)

    for col in NUMERIC_FEATURES:
        if col in df.columns:
            slice_df[f"{col}_bin"] = make_numeric_bin(df[col], num_bins)

    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            slice_df[col] = clean_category_column(df[col], max_categories)

    return slice_df


def make_predicates(slice_df, min_slice_size):
    predicates = []

    for col in slice_df.columns:
        counts = slice_df[col].value_counts(dropna=False)

        for value, count in counts.items():
            if count >= min_slice_size:
                predicates.append((col, "==", value))

    return predicates


def describe_slice(slc):
    pieces = []

    for feature, op, value in slc.predicates:
        pieces.append(f"{feature} {op} {value}")

    return " AND ".join(pieces)


def summarize_slice(slc, df, losses):
    mask = get_slice_mask(slc, df)

    slice_losses = losses[mask]
    other_losses = losses[~mask]

    return {
        "slice": describe_slice(slc),
        "num_literals": len(slc.predicates),
        "size": int(mask.sum()),
        "support": float(mask.mean()),
        "slice_loss": float(slice_losses.mean()),
        "counterpart_loss": float(other_losses.mean()),
        "loss_difference": float(slice_losses.mean() - other_losses.mean()),
        "effect_size": float(get_effect_size(slc, df, losses)),
        "p_value_one_sided": get_p_value(slc, df, losses),
    }


def check_input(df, loss_column):
    if loss_column not in df.columns:
        raise ValueError(f"Could not find loss column: {loss_column}")

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    missing_features = []

    for col in feature_cols:
        if col not in df.columns:
            missing_features.append(col)

    if len(missing_features) > 0:
        print(f"Missing slice features will be skipped: {missing_features}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="ecg_slicefinder_input_test.csv")
    parser.add_argument("--output", default="slicefinder_results_test.csv")
    parser.add_argument("--loss-column", default="loss_mean")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--effect-threshold", type=float, default=0.2)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--max-literals", type=int, default=2)
    parser.add_argument("--min-slice-size", type=int, default=50)
    parser.add_argument("--num-bins", type=int, default=4)
    parser.add_argument("--max-categories", type=int, default=20)
    args = parser.parse_args()

    # Step 1 - load merged loss + feature file.
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Could not find input file: {input_path}")

    df = pd.read_csv(input_path, low_memory=False)
    check_input(df, args.loss_column)

    # Step 2 - keep rows with usable loss values.
    df = df[df[args.loss_column].notna()].copy()
    losses = df[args.loss_column].to_numpy(dtype=float)

    # Step 3 - bin numeric features and create candidate predicates.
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

    # Step 4 - run lattice search.
    slices = lattice_search(
        slice_df,
        losses,
        predicates,
        k=args.k,
        effect_threshold=args.effect_threshold,
        alpha=args.alpha,
        max_literals=args.max_literals,
    )

    # Step 5 - save results.
    rows = []

    for slc in slices:
        rows.append(summarize_slice(slc, slice_df, losses))

    results = pd.DataFrame(rows)

    output_path = Path(args.output)
    results.to_csv(output_path, index=False)

    print("\nFinished SliceFinder")
    print(f"Slices found: {len(results):,}")
    print(f"Output file : {output_path}")

    if len(results) > 0:
        print("\nTop slices:")
        print(results.head(args.k).to_string(index=False))


if __name__ == "__main__":
    main()

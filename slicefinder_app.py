# -*- coding: utf-8 -*-
"""
slicefinder_app.py
==================
Streamlit viewer for SliceFinder results.

Run:
    streamlit run slicefinder_app.py
"""

import streamlit as st
import pandas as pd

from slicefinder import (
    make_slice_dataframe,
    make_predicates,
    lattice_search,
    summarize_slice,
)


INPUT_FILE = "ecg_slicefinder_input_test.csv"
LOSS_COLUMN = "loss_mean"

MIN_SLICE_SIZE = 50
MAX_LITERALS = 3
NUM_BINS = 4
MAX_CATEGORIES = 20
ALPHA = 0.05


@st.cache_data
def load_data(input_file):
    df = pd.read_csv(input_file, low_memory=False)
    df = df[df[LOSS_COLUMN].notna()].copy()

    slice_df = make_slice_dataframe(
        df,
        num_bins=NUM_BINS,
        max_categories=MAX_CATEGORIES,
    )

    predicates = make_predicates(
        slice_df,
        min_slice_size=MIN_SLICE_SIZE,
    )

    losses = df[LOSS_COLUMN].to_numpy(dtype=float)

    return df, slice_df, predicates, losses


@st.cache_data
def run_slicefinder(k, effect_threshold):
    df, slice_df, predicates, losses = load_data(INPUT_FILE)

    results = find_slices_for_app(
        slice_df=slice_df,
        losses=losses,
        predicates=predicates,
        effect_threshold=effect_threshold,
        max_literals=MAX_LITERALS,
        min_slice_size=MIN_SLICE_SIZE,
        k=k,
    )

    return results

def find_slices_for_app(slice_df, losses, predicates, effect_threshold, max_literals, min_slice_size, k):
    from itertools import combinations
    from slicefinder import Slice, get_slice_mask, get_effect_size, summarize_slice

    rows = []

    # 1-literal slices
    for pred in predicates:
        slc = Slice((pred,))
        mask = get_slice_mask(slc, slice_df)

        if mask.sum() < min_slice_size:
            continue

        effect = get_effect_size(slc, slice_df, losses)

        if effect >= effect_threshold:
            rows.append(summarize_slice(slc, slice_df, losses))

    # 2-literal slices
    if max_literals >= 2:
        for pred_a, pred_b in combinations(predicates, 2):
            if pred_a[0] == pred_b[0]:
                continue

            slc = Slice(tuple(sorted((pred_a, pred_b))))
            mask = get_slice_mask(slc, slice_df)

            if mask.sum() < min_slice_size:
                continue

            effect = get_effect_size(slc, slice_df, losses)

            if effect >= effect_threshold:
                rows.append(summarize_slice(slc, slice_df, losses))

    results = pd.DataFrame(rows)

    if len(results) == 0:
        return results

    results = results.sort_values(
        by=["num_literals", "size", "effect_size"],
        ascending=[True, False, False],
    )

    return results.head(k).reset_index(drop=True)

def main():
    st.set_page_config(
        page_title="ECG SliceFinder",
        layout="wide",
    )

    st.title("ECG SliceFinder")
    st.write("Finds interpretable slices where the ECG classifier has higher loss.")

    k = st.slider(
        "Number of slices to show (k)",
        min_value=1,
        max_value=50,
        value=20,
        step=1,
    )

    effect_threshold = st.slider(
        "Minimum effect size",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.05,
    )

    with st.spinner("Running SliceFinder..."):
        results = run_slicefinder(k, effect_threshold)

    st.subheader("Problematic slices")

    if len(results) == 0:
        st.warning("No slices found for the current settings.")
    else:
        display_cols = [
            "slice",
            "size",
            "support",
            "slice_loss",
            "counterpart_loss",
            "loss_difference",
            "effect_size",
            "p_value_one_sided",
        ]

        display_cols = [col for col in display_cols if col in results.columns]

        st.dataframe(
            results[display_cols],
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            label="Download results as CSV",
            data=results.to_csv(index=False),
            file_name="slicefinder_app_results.csv",
            mime="text/csv",
        )

    st.caption(
        f"Input: {INPUT_FILE} | Loss: {LOSS_COLUMN} | "
        f"Min slice size: {MIN_SLICE_SIZE} | Max literals: {MAX_LITERALS}"
    )


if __name__ == "__main__":
    main()
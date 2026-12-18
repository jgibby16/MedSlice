"""
cache_signals.py
================
Pre-computes the bandpass-filtered + decimated ECG signals and saves them as
small .npy files alongside the .dat files.

Output: <waveform_path>.sig.npy — shape (12, 1000) float32, ~48 KB each
        291K files × 48 KB ≈ 14 GB total

This makes DataLoader __getitem__ a single np.load() call instead of
wfdb.rdrecord + filtfilt + decimate, removing the CPU bottleneck that
keeps VRAM at 1.4/15.9 GB during training.

Usage:
    python cache_signals.py              # uses all CPU cores - 1
    python cache_signals.py --workers 8
    python cache_signals.py --dry-run
"""

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, filtfilt, decimate
from tqdm import tqdm

DECIMATE_FACTOR = 5
BP_LOW, BP_HIGH = 0.5, 40.0
_nyq = 0.5 * 500
_b, _a = butter(4, [BP_LOW / _nyq, BP_HIGH / _nyq], btype="band")
N_OUT = 500 // DECIMATE_FACTOR * 10   # 1000


def process_one(args):
    record_path_str, base_dir = args
    out_path = Path(base_dir) / (record_path_str + ".sig.npy")

    if out_path.exists():
        return ("skip", record_path_str)

    try:
        record  = wfdb.rdrecord(str(Path(base_dir) / record_path_str))
        signals = record.p_signal   # (n_samples, n_leads)

        out = np.empty((signals.shape[1], N_OUT), dtype=np.float32)
        for i in range(signals.shape[1]):
            sig = signals[:, i]
            if not np.isfinite(sig).all():
                sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
            sig = (sig - sig.mean()) / (sig.std() + 1e-8)
            sig = filtfilt(_b, _a, sig)
            sig = decimate(sig, DECIMATE_FACTOR, ftype="fir", zero_phase=True)
            out[i] = sig.astype(np.float32)

        np.save(out_path, out)
        return ("ok", record_path_str)

    except Exception as exc:
        return ("error", f"{record_path_str} — {exc}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",  type=int, default=max(1, mp.cpu_count() - 1))
    parser.add_argument("--dry-run",  action="store_true")
    args = parser.parse_args()

    base_dir = Path(__file__).parent
    df = pd.read_csv(base_dir / "report_vectors.csv")
    unique_paths = df["waveform_path"].dropna().unique().tolist()
    print(f"Unique waveforms : {len(unique_paths):,}")
    print(f"Estimated size   : {len(unique_paths) * 48 / 1024:.0f} MB")

    if args.dry_run:
        for p in unique_paths[:5]:
            print(" ", p)
        sys.exit(0)

    work = [(p, str(base_dir)) for p in unique_paths]
    ok = skip = err = 0
    errors = []

    with mp.Pool(processes=args.workers) as pool:
        for status, info in tqdm(
            pool.imap_unordered(process_one, work, chunksize=64),
            total=len(work), unit="ecg", dynamic_ncols=True,
        ):
            if status == "ok":       ok   += 1
            elif status == "skip":   skip += 1
            else:                    err  += 1; errors.append(info)

    print(f"\nDone — converted: {ok:,}  skipped: {skip:,}  errors: {err:,}")
    if errors:
        log = base_dir / "cache_errors.log"
        log.write_text("\n".join(errors))
        print(f"Errors: {log}")


if __name__ == "__main__":
    main()

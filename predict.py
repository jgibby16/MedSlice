"""
predict.py
==========
Load a trained ECG model and run inference for a specific patient/record.

Usage:
    python predict.py --subject-id 10000032 --study-id 40689238
    python predict.py --subject-id 10000032 --study-id 40689238 --checkpoint checkpoint_best.pt
    python predict.py --subject-id 10000032 --study-id 40689238 --threshold 0.4
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ── Shared constants (must match train.py) ────────────────────────────────────
BASE_DIR        = Path(__file__).parent
NUM_CLASSES     = 6
DECIMATE_FACTOR = 5
BP_LOW, BP_HIGH = 0.5, 40.0

LABEL_NAMES = [
    "ischemia", "infarct", "arrhythmia",
    "conduction", "nonspecific_structural", "normal_clean",
]

DESCRIPTIONS = {
    "ischemia":               "Acute ischemia / ST-T changes due to ischemia",
    "infarct":                "Old / age-undetermined myocardial infarct",
    "arrhythmia":             "Rhythm disorder (AF, flutter, PVC, pacemaker …)",
    "conduction":             "Conduction defect (BBB, AV block, fascicular …)",
    "nonspecific_structural": "Nonspecific ST-T, hypertrophy, axis, QT changes",
    "normal_clean":           "Normal / borderline ECG",
}


# ── Model (identical to train.py) ─────────────────────────────────────────────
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


def build_model():
    return nn.Sequential(
        nn.Conv1d(12, 64, kernel_size=15, stride=2, padding=7, bias=False),
        nn.BatchNorm1d(64), nn.ReLU(inplace=True),
        nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        _ResBlock1D(64),
        _DownBlock1D(64,  128),
        _ResBlock1D(128),
        _DownBlock1D(128, 256),
        _ResBlock1D(256),
        _DownBlock1D(256, 512),
        _ResBlock1D(512),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(512, NUM_CLASSES),
    )


# ── Signal loading (identical pipeline to ECGDataset) ─────────────────────────
def load_signal(waveform_path: str) -> np.ndarray:
    """
    Returns (12, 1000) float32 — bandpass-filtered, decimated signal.
    Uses .sig.npy cache if available, falls back to live preprocessing.
    """
    from scipy.signal import butter, filtfilt, decimate as sp_decimate

    cache = waveform_path + ".sig.npy"
    if Path(cache).exists():
        return np.load(cache)

    # Live preprocessing
    import wfdb
    nyq  = 0.5 * 500
    b, a = butter(4, [BP_LOW / nyq, BP_HIGH / nyq], btype="band")
    n_out = 500 // DECIMATE_FACTOR * 10   # 1000

    record  = wfdb.rdrecord(waveform_path)
    signals = record.p_signal              # (n_samples, 12)

    out = np.empty((signals.shape[1], n_out), dtype=np.float32)
    for i in range(signals.shape[1]):
        sig = signals[:, i]
        if not np.isfinite(sig).all():
            sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
        sig = (sig - sig.mean()) / (sig.std() + 1e-8)
        sig = filtfilt(b, a, sig)
        sig = sp_decimate(sig, DECIMATE_FACTOR, ftype="fir", zero_phase=True)
        out[i] = sig.astype(np.float32)
    return out


# ── Lookup helpers ────────────────────────────────────────────────────────────
def find_waveform_path(subject_id: int, study_id: int) -> str:
    links = pd.read_csv(BASE_DIR / "waveform_note_links.csv")
    row = links[(links["subject_id"] == subject_id) & (links["study_id"] == study_id)]
    if row.empty:
        raise ValueError(f"No waveform found for subject_id={subject_id} study_id={study_id}")
    rel_path = row.iloc[0]["waveform_path"]
    return str(BASE_DIR / rel_path)


def get_report_text(subject_id: int, study_id: int) -> list[str]:
    mm = pd.read_csv(BASE_DIR / "machine_measurements.csv", low_memory=False)
    row = mm[(mm["subject_id"] == subject_id) & (mm["study_id"] == study_id)]
    if row.empty:
        return []
    report_cols = [f"report_{i}" for i in range(18)]
    texts = [str(row.iloc[0][c]).strip() for c in report_cols
             if c in row.columns and pd.notna(row.iloc[0][c])
             and str(row.iloc[0][c]).strip() not in ("", "nan")]
    return texts


def get_ground_truth(subject_id: int, study_id: int) -> dict | None:
    rv_path = BASE_DIR / "report_vectors.csv"
    if not rv_path.exists():
        return None
    rv = pd.read_csv(rv_path)
    row = rv[(rv["subject_id"] == subject_id) & (rv["study_id"] == study_id)]
    if row.empty:
        return None
    return {name: int(row.iloc[0][name]) for name in LABEL_NAMES if name in row.columns}


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject-id",  type=int, required=True)
    parser.add_argument("--study-id",    type=int, required=True)
    parser.add_argument("--checkpoint",  default="checkpoint_best.pt",
                        help="checkpoint file to load (default: checkpoint_best.pt)")
    parser.add_argument("--threshold",   type=float, default=0.5,
                        help="sigmoid threshold for positive prediction (default: 0.5)")
    args = parser.parse_args()

    ckpt_path = BASE_DIR / args.checkpoint
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load model ────────────────────────────────────────────────────────────
    model = build_model().to(device)
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Handle torch.compile wrapper (state dict key prefix "_orig_mod.")
    state = ckpt["model"]
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()

    trained_epoch = ckpt.get("epoch", "?")
    print(f"Loaded checkpoint: {args.checkpoint}  (epoch {trained_epoch})")

    # ── Load & preprocess signal ──────────────────────────────────────────────
    waveform_path = find_waveform_path(args.subject_id, args.study_id)
    signal = load_signal(waveform_path)          # (12, 1000)
    x = torch.from_numpy(signal).unsqueeze(0).to(device)   # (1, 12, 1000)

    # ── Inference ─────────────────────────────────────────────────────────────
    with torch.no_grad():
        logits = model(x)                        # (1, 6)
        probs  = logits.sigmoid().squeeze(0).cpu().numpy()

    # ── Print results ─────────────────────────────────────────────────────────
    print(f"\nPatient  : subject_id={args.subject_id}  study_id={args.study_id}")
    print(f"Waveform : {waveform_path}")

    reports = get_report_text(args.subject_id, args.study_id)
    if reports:
        print("\nECG Report:")
        for line in reports:
            print(f"  {line}")

    gt = get_ground_truth(args.subject_id, args.study_id)

    print(f"\nPredictions (threshold={args.threshold}):")
    print(f"  {'Label':<25s}  {'Prob':>6}  {'Pred':>4}  {'True':>4}  Description")
    print("  " + "-" * 80)
    for i, name in enumerate(LABEL_NAMES):
        prob      = probs[i]
        predicted = "YES" if prob >= args.threshold else "no"
        true_str  = ("YES" if gt[name] else "no") if gt else "  ?"
        marker    = " ◄" if predicted == "YES" else ""
        print(f"  {name:<25s}  {prob:>5.1%}  {predicted:>4}  {true_str:>4}  "
              f"{DESCRIPTIONS[name]}{marker}")

    positives = [LABEL_NAMES[i] for i, p in enumerate(probs) if p >= args.threshold]
    print(f"\nSummary: {', '.join(positives) if positives else 'no findings above threshold'}")


if __name__ == "__main__":
    main()

"""
build_report_vectors.py
=======================
Turn the machine-generated ECG report text into labels.

Reads machine_measurements.csv and waveform_note_links.csv from the
MIMIC-IV-ECG download, matches each record's report lines against keyword
patterns for six groups (a record can match more than one), and writes
report_vectors.csv with one 0/1 column per group. Records that match no
group are dropped.

Run:
    python build_report_vectors.py
"""

import pandas as pd
import re

# ── Load sources (read-only — never modified) ─────────────────────────────────
df = pd.read_csv("machine_measurements.csv", low_memory=False)
waveforms = pd.read_csv("waveform_note_links.csv")[["subject_id", "study_id", "waveform_path"]]

REPORT_COLS = [f"report_{i}" for i in range(18)]

# ── 6-Group definitions ───────────────────────────────────────────────────────
# Each entry: (column_name, [include patterns], [exclude patterns])
# Multi-label: a row can match multiple groups simultaneously.
# No priority — all matching groups are recorded.

GROUPS = [
    # ── 1. Ischemia ───────────────────────────────────────────────────────────
    ("ischemia", [
        r"possibly acute",
        r"consider acute",
        r"st elevation mi",
        r"\bstemi\b",
        r"some acute changes",
        r"acute changes",
        r"may be due to myocardial ischemia",
        r"myocardial ischemia",
        r"myocardial injury",
        r"st.t changes may be due",
        r"st depression",
        r"extensive st.t changes may be due",
    ], []),

    # ── 2. Infarct ────────────────────────────────────────────────────────────
    ("infarct", [
        r"infarct",
        r"myocardial infarction",
        r"\bq wave\b",
    ], [
        r"possibly acute",
        r"acute",
        r"stemi",
        r"st elevation mi",
    ]),

    # ── 3. Arrhythmia ─────────────────────────────────────────────────────────
    ("arrhythmia", [
        r"atrial fibrillation",
        r"atrial flutter",
        r"atrial tachycardia",
        r"supraventricular tachycardia",
        r"\bsvt\b",
        r"multifocal atrial",
        r"wandering atrial",
        r"atrial premature",
        r"premature atrial",
        r"\bpac\b",
        r"\bpacs\b",
        r"junctional",
        r"ventricular tachycardia",
        r"ventricular fibrillation",
        r"ventricular flutter",
        r"ventricular premature",
        r"premature ventricular",
        r"\bpvc\b",
        r"\bpvcs\b",
        r"ectopic atrial",
        r"pacemaker",
        r"ventricular pacing",
        r"idioventricular",
        r"wolff.parkinson",
        r"\bwpw\b",
        r"pre.excitation",
        r"sinus rhythm with pac",
        r"sinus rhythm with pvc",
    ], []),

    # ── 4. Conduction ─────────────────────────────────────────────────────────
    ("conduction", [
        r"bundle branch block",
        r"fascicular block",
        r"a.v block",
        r"\bav block\b",
        r"iv conduction defect",
        r"conduction defect",
        r"conduction delay",
        r"1st degree",
        r"2nd degree",
        r"3rd degree",
        r"complete heart block",
        r"hemiblock",
        r"short pr",
        r"prolonged pr",
        r"incomplete rbbb",
        r"incomplete right bundle",
    ], []),

    # ── 5. Nonspecific / Structural ───────────────────────────────────────────
    ("nonspecific_structural", [
        r"are nonspecific",
        r"nonspecific",
        r"st junctional",
        r"early repolarization",
        r"poor r wave progression",
        r"rsr'",
        r"rsr\(",
        r"abnormal r.wave progression",
        r"extensive st.t changes are nonspecific",
        r"hypertrophy",
        r"enlargement",
        r"atrial abnormality",
        r"repolarization abnormality",
        r"axis deviation",
        r"leftward axis",
        r"rightward axis",
        r"left axis",
        r"right axis",
        r"indeterminate axis",
        r"low qrs voltages",
        r"qrs voltages",
        r"generalized low",
        r"prolonged qt",
        r"long qt",
        r"may be due to hypertrophy",
        r"probably due to.*hypertrophy",
    ], []),

    # ── 6. Normal / Clean ─────────────────────────────────────────────────────
    # Only explicit "normal ecg" / "borderline ecg" statements.
    # Generic "sinus rhythm" is excluded — it appears in 98% of all reports
    # (even pathological ones like "Sinus rhythm with LBBB") and provides
    # no discriminative signal as a multi-label target.
    ("normal_clean", [
        r"normal ecg",
        r"borderline ecg",
        r"possible measurement error",
        r"cannot rule out",
    ], []),
]

LABEL_NAMES = [g[0] for g in GROUPS]

# Pre-compile patterns
COMPILED = [
    (name,
     [re.compile(p, re.IGNORECASE) for p in includes],
     [re.compile(p, re.IGNORECASE) for p in excludes])
    for name, includes, excludes in GROUPS
]


# ── Labeller — returns dict of {group_name: 0 or 1} ──────────────────────────
def label_row(report_strings):
    combined = " | ".join(report_strings)
    result = {}
    for name, includes, excludes in COMPILED:
        hit = any(p.search(combined) for p in includes)
        if hit and excludes:
            hit = not any(p.search(combined) for p in excludes)
        result[name] = int(hit)
    return result


# ── Apply to every row ────────────────────────────────────────────────────────
records = []
dropped_no_label = 0

for _, row in df.iterrows():
    texts = [str(row[c]).strip() for c in REPORT_COLS
             if pd.notna(row[c]) and str(row[c]).strip() != ""]
    labels = label_row(texts)
    if sum(labels.values()) == 0:
        dropped_no_label += 1
        continue
    record = {
        "subject_id": row["subject_id"],
        "study_id":   row["study_id"],
        "cart_id":    row["cart_id"],
    }
    record.update(labels)
    records.append(record)

out = pd.DataFrame(records)

# ── Join waveform_path ────────────────────────────────────────────────────────
out = out.merge(waveforms, on=["subject_id", "study_id"], how="left")

before = len(out)
out = out.dropna(subset=["waveform_path"])
dropped_no_waveform = before - len(out)

out = out[["subject_id", "study_id", "cart_id", "waveform_path"] + LABEL_NAMES]

# ── Save ──────────────────────────────────────────────────────────────────────
out.to_csv("report_vectors.csv", index=False)
print(f"Saved report_vectors.csv  ({len(out):,} rows, {len(out.columns)} columns)")
print(f"Dropped — no label match : {dropped_no_label:,}")
print(f"Dropped — no waveform    : {dropped_no_waveform:,}")

print("\nLabel prevalence (multi-label — rows can sum to >100%):")
for name in LABEL_NAMES:
    count = out[name].sum()
    pct   = count / len(out) * 100
    print(f"  {name:<25s}: {count:>7,}  ({pct:5.1f}%)")

print(f"\nAvg labels per record : {out[LABEL_NAMES].sum(axis=1).mean():.2f}")
print(f"Records with 0 labels : {(out[LABEL_NAMES].sum(axis=1) == 0).sum():,}  (dropped)")
print(f"Records with 1 label  : {(out[LABEL_NAMES].sum(axis=1) == 1).sum():,}")
print(f"Records with 2 labels : {(out[LABEL_NAMES].sum(axis=1) == 2).sum():,}")
print(f"Records with 3+ labels: {(out[LABEL_NAMES].sum(axis=1) >= 3).sum():,}")

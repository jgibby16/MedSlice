"""
Build slice features for the ECG SliceFinder pipeline.

This script reads one split file created by train.py, looks up clinical
features from BigQuery, and saves a compact CSV for SliceFinder.

Example:
    python build_slice_features.py --split test --bq-project YOUR_PROJECT_ID
"""

import argparse
import uuid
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


# Basic helpers

def clean_ids(df):
    for col in MERGE_KEYS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


def make_upload_df(split_df):
    upload_df = split_df[MERGE_KEYS].copy()
    upload_df.insert(0, "row_id", np.arange(len(upload_df)))

    for col in ["row_id"] + MERGE_KEYS:
        upload_df[col] = pd.to_numeric(upload_df[col], errors="coerce").astype("Int64")

    upload_df = upload_df.dropna(subset=["row_id", "subject_id", "study_id"])
    return upload_df[["row_id", "subject_id", "study_id"]]


def bq_table(project, dataset, table):
    return f"`{project}.{dataset}.{table}`"


# BigQuery query

def make_query(args, temp_table):
    ecg_project = args.bq_ecg_project or args.bq_project
    ed_project = args.bq_ed_project or args.bq_project
    hosp_project = args.bq_hosp_project or args.bq_project
    derived_project = args.bq_derived_project or args.bq_project

    machine_measurements = bq_table(ecg_project, args.bq_ecg_dataset, "machine_measurements")
    edstays = bq_table(ed_project, args.bq_ed_dataset, "edstays")
    ed_vitals = bq_table(ed_project, args.bq_ed_dataset, "vitalsign")
    ed_triage = bq_table(ed_project, args.bq_ed_dataset, "triage")
    admissions = bq_table(hosp_project, args.bq_hosp_dataset, "admissions")
    patients = bq_table(hosp_project, args.bq_hosp_dataset, "patients")
    omr = bq_table(hosp_project, args.bq_hosp_dataset, "omr")
    derived_vitals = bq_table(derived_project, args.bq_derived_dataset, "vitalsign")
    icustay_detail = bq_table(derived_project, args.bq_derived_dataset, "icustay_detail")

    query = f"""
WITH split_input AS (
  SELECT
    CAST(row_id AS INT64) AS row_id,
    CAST(subject_id AS INT64) AS subject_id,
    CAST(study_id AS INT64) AS study_id
  FROM `{temp_table}`
),

ecg_times AS (
  SELECT
    s.row_id,
    s.subject_id,
    s.study_id,
    ANY_VALUE(CAST(m.ecg_time AS DATETIME)) AS ecg_time
  FROM split_input s
  JOIN {machine_measurements} m
    ON s.subject_id = m.subject_id
   AND s.study_id = m.study_id
  GROUP BY s.row_id, s.subject_id, s.study_id
),

ed_match AS (
  SELECT
    e.row_id,
    s.stay_id,
    s.hadm_id,
    s.race AS ed_race,
    ROW_NUMBER() OVER (
      PARTITION BY e.row_id
      ORDER BY ABS(DATETIME_DIFF(CAST(s.intime AS DATETIME), e.ecg_time, MINUTE))
    ) AS rn
  FROM ecg_times e
  JOIN {edstays} s
    ON e.subject_id = s.subject_id
   AND e.ecg_time BETWEEN CAST(s.intime AS DATETIME) AND CAST(s.outtime AS DATETIME)
),

ed_one AS (
  SELECT * EXCEPT(rn)
  FROM ed_match
  WHERE rn = 1
),

admission_match AS (
  SELECT
    e.row_id,
    a.hadm_id,
    a.race AS admission_race,
    a.marital_status,
    ROW_NUMBER() OVER (
      PARTITION BY e.row_id
      ORDER BY ABS(DATETIME_DIFF(CAST(a.admittime AS DATETIME), e.ecg_time, MINUTE))
    ) AS rn
  FROM ecg_times e
  JOIN {admissions} a
    ON e.subject_id = a.subject_id
   AND e.ecg_time BETWEEN CAST(a.admittime AS DATETIME) AND CAST(a.dischtime AS DATETIME)
),

admission_one AS (
  SELECT * EXCEPT(rn)
  FROM admission_match
  WHERE rn = 1
),

base AS (
  SELECT
    e.row_id,
    e.subject_id,
    e.study_id,
    e.ecg_time,
    ed.stay_id,
    COALESCE(ed.hadm_id, adm.hadm_id) AS hadm_id,
    COALESCE(ed.ed_race, adm.admission_race) AS race,
    adm.marital_status
  FROM ecg_times e
  LEFT JOIN ed_one ed USING (row_id)
  LEFT JOIN admission_one adm USING (row_id)
),

ed_vital_match AS (
  SELECT
    b.row_id,
    SAFE_CAST(v.heartrate AS FLOAT64) AS heart_rate,
    SAFE_CAST(v.sbp AS FLOAT64) AS sbp,
    SAFE_CAST(v.dbp AS FLOAT64) AS dbp,
    SAFE_CAST(v.resprate AS FLOAT64) AS resp_rate,
    CASE
      WHEN SAFE_CAST(v.temperature AS FLOAT64) BETWEEN 20 AND 45
        THEN SAFE_CAST(v.temperature AS FLOAT64) * 9 / 5 + 32
      ELSE SAFE_CAST(v.temperature AS FLOAT64)
    END AS temperature,
    SAFE_CAST(v.o2sat AS FLOAT64) AS spo2,
    ROW_NUMBER() OVER (
      PARTITION BY b.row_id
      ORDER BY ABS(DATETIME_DIFF(CAST(v.charttime AS DATETIME), b.ecg_time, MINUTE))
    ) AS rn
  FROM base b
  JOIN {ed_vitals} v
    ON b.stay_id = v.stay_id
  WHERE ABS(DATETIME_DIFF(CAST(v.charttime AS DATETIME), b.ecg_time, HOUR)) <= @vital_window_hours
),

ed_vitals_one AS (
  SELECT * EXCEPT(rn)
  FROM ed_vital_match
  WHERE rn = 1
),

derived_vital_source AS (
  SELECT
    d.subject_id,
    d.hadm_id,
    CAST(v.charttime AS DATETIME) AS charttime,
    SAFE_CAST(v.heart_rate AS FLOAT64) AS heart_rate,
    SAFE_CAST(v.sbp AS FLOAT64) AS sbp,
    SAFE_CAST(v.dbp AS FLOAT64) AS dbp,
    SAFE_CAST(v.resp_rate AS FLOAT64) AS resp_rate,
    CASE
      WHEN SAFE_CAST(v.temperature AS FLOAT64) BETWEEN 20 AND 45
        THEN SAFE_CAST(v.temperature AS FLOAT64) * 9 / 5 + 32
      ELSE SAFE_CAST(v.temperature AS FLOAT64)
    END AS temperature,
    SAFE_CAST(v.spo2 AS FLOAT64) AS spo2
  FROM {derived_vitals} v
  JOIN {icustay_detail} d
    ON v.stay_id = d.stay_id
),

derived_vital_match AS (
  SELECT
    b.row_id,
    v.heart_rate,
    v.sbp,
    v.dbp,
    v.resp_rate,
    v.temperature,
    v.spo2,
    ROW_NUMBER() OVER (
      PARTITION BY b.row_id
      ORDER BY ABS(DATETIME_DIFF(v.charttime, b.ecg_time, MINUTE))
    ) AS rn
  FROM base b
  JOIN derived_vital_source v
    ON b.subject_id = v.subject_id
   AND (b.hadm_id IS NULL OR b.hadm_id = v.hadm_id)
  WHERE ABS(DATETIME_DIFF(v.charttime, b.ecg_time, HOUR)) <= @vital_window_hours
),

derived_vitals_one AS (
  SELECT * EXCEPT(rn)
  FROM derived_vital_match
  WHERE rn = 1
),

triage_one AS (
  SELECT
    subject_id,
    stay_id,
    SAFE_CAST(heartrate AS FLOAT64) AS heart_rate,
    SAFE_CAST(sbp AS FLOAT64) AS sbp,
    SAFE_CAST(dbp AS FLOAT64) AS dbp,
    SAFE_CAST(resprate AS FLOAT64) AS resp_rate,
    CASE
      WHEN SAFE_CAST(temperature AS FLOAT64) BETWEEN 20 AND 45
        THEN SAFE_CAST(temperature AS FLOAT64) * 9 / 5 + 32
      ELSE SAFE_CAST(temperature AS FLOAT64)
    END AS temperature,
    SAFE_CAST(o2sat AS FLOAT64) AS spo2
  FROM {ed_triage}
),

omr_long AS (
  SELECT
    subject_id,
    DATE(chartdate) AS chartdate,
    'omr_sbp' AS feature,
    SAFE_CAST(REGEXP_EXTRACT(result_value, r'(\\d+(?:\\.\\d+)?)\\s*/') AS FLOAT64) AS value
  FROM {omr}
  WHERE LOWER(result_name) IN (
    'blood pressure lying', 'blood pressure sitting', 'blood pressure standing',
    'blood pressure standing (1 min)', 'blood pressure standing (3 mins)', 'blood pressure'
  )

  UNION ALL

  SELECT
    subject_id,
    DATE(chartdate) AS chartdate,
    'omr_dbp' AS feature,
    SAFE_CAST(REGEXP_EXTRACT(result_value, r'/\\s*(\\d+(?:\\.\\d+)?)') AS FLOAT64) AS value
  FROM {omr}
  WHERE LOWER(result_name) IN (
    'blood pressure lying', 'blood pressure sitting', 'blood pressure standing',
    'blood pressure standing (1 min)', 'blood pressure standing (3 mins)', 'blood pressure'
  )

  UNION ALL

  SELECT
    subject_id,
    DATE(chartdate) AS chartdate,
    CASE
      WHEN LOWER(result_name) IN ('weight', 'weight (lbs)') THEN 'weight'
      WHEN LOWER(result_name) IN ('height', 'height (inches)') THEN 'height'
      WHEN LOWER(result_name) IN ('bmi', 'bmi (kg/m2)') THEN 'bmi'
    END AS feature,
    SAFE_CAST(REGEXP_EXTRACT(result_value, r'[-+]?[0-9]*\\.?[0-9]+') AS FLOAT64) AS value
  FROM {omr}
  WHERE LOWER(result_name) IN (
    'weight', 'weight (lbs)', 'height', 'height (inches)', 'bmi', 'bmi (kg/m2)'
  )
),

omr_clean AS (
  SELECT subject_id, chartdate, feature, AVG(value) AS value
  FROM omr_long
  WHERE feature IS NOT NULL AND value IS NOT NULL
  GROUP BY subject_id, chartdate, feature
),

omr_match AS (
  SELECT
    b.row_id,
    o.feature,
    o.value,
    ROW_NUMBER() OVER (
      PARTITION BY b.row_id, o.feature
      ORDER BY ABS(DATE_DIFF(o.chartdate, DATE(b.ecg_time), DAY))
    ) AS rn
  FROM base b
  JOIN omr_clean o
    ON b.subject_id = o.subject_id
  WHERE ABS(DATE_DIFF(o.chartdate, DATE(b.ecg_time), DAY)) <= @omr_window_days
),

omr_one AS (
  SELECT * EXCEPT(rn)
  FROM omr_match
  WHERE rn = 1
),

omr_features AS (
  SELECT
    row_id,
    MAX(IF(feature = 'omr_sbp', value, NULL)) AS omr_sbp,
    MAX(IF(feature = 'omr_dbp', value, NULL)) AS omr_dbp,
    MAX(IF(feature = 'weight', value, NULL)) AS weight,
    MAX(IF(feature = 'height', value, NULL)) AS height,
    MAX(IF(feature = 'bmi', value, NULL)) AS bmi
  FROM omr_one
  GROUP BY row_id
),

patient_one AS (
  SELECT subject_id, gender, anchor_age, anchor_year
  FROM {patients}
)

SELECT
  b.row_id,
  b.subject_id,
  b.study_id,

  CASE
    WHEN p.anchor_age IS NULL OR p.anchor_year IS NULL THEN NULL
    ELSE p.anchor_age + EXTRACT(YEAR FROM b.ecg_time) - p.anchor_year
  END AS age,

  COALESCE(ed.heart_rate, dv.heart_rate, triage.heart_rate) AS heart_rate,
  COALESCE(ed.sbp, dv.sbp, triage.sbp, omr.omr_sbp) AS sbp,
  COALESCE(ed.dbp, dv.dbp, triage.dbp, omr.omr_dbp) AS dbp,
  COALESCE(ed.resp_rate, dv.resp_rate, triage.resp_rate) AS resp_rate,
  COALESCE(ed.temperature, dv.temperature, triage.temperature) AS temperature,
  COALESCE(ed.spo2, dv.spo2, triage.spo2) AS spo2,

  omr.weight,
  omr.height,
  omr.bmi,

  p.gender,
  b.race,
  b.marital_status

FROM base b
LEFT JOIN ed_vitals_one ed USING (row_id)
LEFT JOIN derived_vitals_one dv USING (row_id)
LEFT JOIN triage_one triage
  ON b.subject_id = triage.subject_id AND b.stay_id = triage.stay_id
LEFT JOIN omr_features omr USING (row_id)
LEFT JOIN patient_one p
  ON b.subject_id = p.subject_id
"""

    return query


# Run BigQuery

def get_bigquery_features(split_df, args):
    try:
        from google.cloud import bigquery
    except ImportError as error:
        raise ImportError(
            "Install BigQuery support with:\n"
            "python -m pip install --upgrade pandas-gbq google-cloud-bigquery[bqstorage,pandas]"
        ) from error

    upload_df = make_upload_df(split_df)
    if len(upload_df) == 0:
        raise ValueError("No valid subject_id/study_id rows to upload to BigQuery.")

    client = bigquery.Client(project=args.bq_project, location=args.bq_location)

    dataset = bigquery.Dataset(f"{args.bq_project}.{args.bq_temp_dataset}")
    dataset.location = args.bq_location
    client.create_dataset(dataset, exists_ok=True)

    temp_table = f"{args.bq_project}.{args.bq_temp_dataset}.slice_ecgs_{args.split}_{uuid.uuid4().hex[:8]}"

    print(f"Uploading split rows to BigQuery temp table: {temp_table}")
    client.load_table_from_dataframe(upload_df, temp_table).result()

    query_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("vital_window_hours", "INT64", int(args.vital_window_hours)),
            bigquery.ScalarQueryParameter("omr_window_days", "INT64", int(args.omr_window_days)),
        ]
    )

    print("Running BigQuery feature query")
    try:
        features_df = client.query(make_query(args, temp_table), job_config=query_config).result().to_dataframe()
    finally:
        if args.bq_keep_temp:
            print(f"Keeping temp table: {temp_table}")
        else:
            client.delete_table(temp_table, not_found_ok=True)
            print("Deleted BigQuery temp table")

    print(f"BigQuery feature rows returned: {len(features_df):,}")
    return features_df


# Clean output

def clean_features(features_df):
    for col in MERGE_KEYS:
        features_df[col] = pd.to_numeric(features_df[col], errors="coerce").astype("Int64")

    for col in NUMERIC_FEATURES:
        if col in features_df.columns:
            features_df[col] = pd.to_numeric(features_df[col], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        if col in features_df.columns:
            features_df[col] = (
                features_df[col]
                .astype(str)
                .str.strip()
                .replace({"": np.nan, "nan": np.nan, "None": np.nan})
            )

    return features_df


def select_output_columns(features_df):
    cols = [col for col in OUTPUT_COLUMNS if col in features_df.columns]
    return features_df[cols].copy()


def print_summary(features_df):
    print("\nFeature summary:")
    for col in features_df.columns:
        if col in MERGE_KEYS:
            continue
        missing = features_df[col].isna().mean() * 100
        unique = features_df[col].nunique(dropna=True)
        print(f"  {col:<16s} missing {missing:5.1f}%   unique {unique:>6}")


# Main

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--output", default=None)

    parser.add_argument("--bq-project", required=True)
    parser.add_argument("--bq-location", default="US")
    parser.add_argument("--bq-temp-dataset", default="temp")
    parser.add_argument("--bq-keep-temp", action="store_true")

    parser.add_argument("--bq-ecg-project", default=None)
    parser.add_argument("--bq-ecg-dataset", default="mimiciv_ecg")
    parser.add_argument("--bq-ed-project", default=None)
    parser.add_argument("--bq-ed-dataset", default="mimiciv_ed")
    parser.add_argument("--bq-hosp-project", default=None)
    parser.add_argument("--bq-hosp-dataset", default="mimiciv_3_1_hosp")
    parser.add_argument("--bq-derived-project", default=None)
    parser.add_argument("--bq-derived-dataset", default="mimiciv_3_1_derived")

    parser.add_argument("--vital-window-hours", type=int, default=48)
    parser.add_argument("--omr-window-days", type=int, default=365)

    return parser.parse_args()


def main():
    args = parse_args()

    # Step 1 - load split
    split_path = BASE_DIR / f"split_{args.split}.csv"
    if not split_path.exists():
        raise FileNotFoundError(f"Could not find {split_path}. Run train.py first.")

    split_df = pd.read_csv(split_path, low_memory=False)
    split_df = clean_ids(split_df)

    for col in MERGE_KEYS:
        if col not in split_df.columns:
            raise ValueError(f"Missing required column in {split_path.name}: {col}")

    print(f"Loaded {args.split} split: {len(split_df):,} rows")

    # Step 2 - get features from BigQuery
    features_df = get_bigquery_features(split_df, args)

    # Step 3 - clean and save
    features_df = clean_features(features_df)
    features_df = select_output_columns(features_df)

    if args.output is None:
        output_path = BASE_DIR / f"slice_features_{args.split}.csv"
    else:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = BASE_DIR / output_path

    features_df.to_csv(output_path, index=False)

    print("\nFinished building slice features")
    print(f"Rows saved : {len(features_df):,}")
    print(f"Columns    : {len(features_df.columns):,}")
    print(f"Output     : {output_path}")
    print_summary(features_df)


if __name__ == "__main__":
    main()

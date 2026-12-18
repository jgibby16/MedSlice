# MedSlice

MedSlice finds patient subgroups where an ECG classifier performs worse than it does on everyone else. It trains a classifier on 12-lead ECG waveforms, records the loss on every held-out recording, and then searches over readable rules such as `age > 78` or `resp_rate > 20` for groups whose loss is significantly higher than the rest.

Built by John Gibb, Shamit Fatin and Damion Barney as the final project for CS 6964 at the University of Utah (Spring 2026).

## How it works

1. **Label.** Each ECG's machine-generated report text is matched against keyword patterns for six labels: ischemia, infarct, arrhythmia, conduction disorder, nonspecific structural change, and normal. A recording can carry more than one label, and recordings that match none are dropped.
2. **Train.** A 1D residual CNN is trained on the waveforms, which are bandpass filtered (0.5–40 Hz) and decimated to 100 Hz. Train, validation and test sets are split 80/10/10 by patient, so no patient appears in more than one.
3. **Score.** The trained model's loss is recorded for every test recording, per label and averaged across the six.
4. **Describe.** Each test recording is joined to patient features: age, sex, race, marital status, height, weight, BMI, heart rate, respiratory rate, oxygen saturation, blood pressure and temperature.
5. **Search.** A SliceFinder-style lattice search enumerates short rules over those features. Each candidate group is compared with its complement using an effect size and Welch's t-test, and alpha-investing controls false discoveries across the many groups tested.
6. **Review.** A Streamlit app shows the ranked groups.

## Results

- **Synthetic check.** Three failure groups were planted in the test data by raising the loss of matching records. The search returned exactly those three as its top-ranked rules.
- **Real data.** On 58,866 held-out ECGs, the search surfaced groups with higher loss, including age over 78 (24% of the test set), respiratory rate above 20 and heart rate above 96, each with one-sided p < 0.005. Effect sizes were small (about 0.21 to 0.27).

These results show where this model's loss concentrates. They are not clinical findings.

## Data

This repository contains code only. No patient data, derived tables or model checkpoints are included, and none should be added.

| Dataset | Access | Used for |
|---|---|---|
| [MIMIC-IV-ECG 1.0](https://physionet.org/content/mimic-iv-ecg/1.0/) | Open | Waveforms and report text |
| [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/) | Credentialed | Patient features |
| [MIMIC-IV-ED 2.2](https://physionet.org/content/mimic-iv-ed/2.2/) | Credentialed | Emergency department vitals |

The credentialed datasets require PhysioNet credentialing and a signed data use agreement. Anything you derive from them is covered by the same agreement.

## Setup

```bash
conda create -n ecg python=3.11 -y
conda activate ecg
python -m pip install -r requirements.txt
# For GPU training, install the CUDA build of PyTorch instead:
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Download MIMIC-IV-ECG from PhysioNet, unzip it, and copy the scripts into the `mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0` folder. Run every command below from that folder. A CUDA GPU is recommended for training.

## Run without credentialed data

This path uses the open ECG data and made-up patient features, so anyone can run the whole pipeline.

```bash
python build_report_vectors.py
python cache_signals.py --workers 8
python train.py --epochs 50 --batch-size 512 --workers 8        # add --windows on Windows
python compute_losses.py --split test --checkpoint checkpoint_best.pt --batch-size 512 --workers 8
python build_synthetic_slice_features.py --split test --seed 42
python merge_losses_with_features.py --losses predictions_with_losses_test.csv --features slice_features_test.csv --output ecg_slicefinder_input_test.csv
python slicefinder.py --input ecg_slicefinder_input_test.csv --loss-column loss_mean --output slicefinder_results_test.csv --k 20 --effect-threshold 0.2 --max-literals 3 --min-slice-size 50
python validate_slicefinder.py --input ecg_slicefinder_input_test.csv --output synthetic_slicefinder_results.csv --summary synthetic_slicefinder_summary.csv --seed 42 --num-injected-slices 3 --flip-probability 0.5 --k 20 --effect-threshold 0.2 --max-literals 3 --min-slice-size 50
streamlit run slicefinder_app.py
```

## Run with real patient features

This path needs credentialed access to the MIMIC-IV datasets on BigQuery and your own Google Cloud project, which is used only for temporary tables and query jobs.

```bash
gcloud auth application-default login
```

Follow the steps above, but replace the `build_synthetic_slice_features.py` step with:

```bash
python build_slice_features.py --split test --bq-project "YOUR_PROJECT_ID" \
  --bq-ecg-project "physionet-data" --bq-ecg-dataset "mimiciv_ecg" \
  --bq-ed-project "physionet-data" --bq-ed-dataset "mimiciv_ed" \
  --bq-hosp-project "physionet-data" --bq-hosp-dataset "mimiciv_3_1_hosp" \
  --bq-derived-project "physionet-data" --bq-derived-dataset "mimiciv_3_1_derived" \
  --vital-window-hours 96 --omr-window-days 365
```

## Files

| Script | Purpose |
|---|---|
| `build_report_vectors.py` | Turns ECG report text into class labels |
| `cache_signals.py` | Filters, downsamples and caches waveforms |
| `train.py` | Trains the 1D residual CNN |
| `predict.py` | Classifies a single ECG |
| `compute_losses.py` | Records per-recording loss on a split |
| `build_slice_features.py` | Queries patient features from BigQuery |
| `build_synthetic_slice_features.py` | Generates made-up patient features |
| `merge_losses_with_features.py` | Joins losses to features |
| `slicefinder.py` | Searches for high-loss groups |
| `validate_slicefinder.py` | Plants known failure groups and checks recovery |
| `slicefinder_app.py` | Streamlit viewer for the results |

## Limitations

- Labels come from keyword matching on machine-generated report text, not from clinician review.
- The search covers short rules only (at most two or three conditions).
- Top-ranked groups often overlap, since related features describe the same patients.
- The effects found on real data are small.

## License

The code in this repository is released under the [MIT License](LICENSE).

The license covers the code only. It grants no rights to any dataset. MIMIC-IV-ECG, MIMIC-IV and MIMIC-IV-ED are distributed by PhysioNet under their own licenses and data use agreements, and you must obtain them from PhysioNet yourself and follow those terms. Do not open issues or pull requests that contain patient-level data.

## References

- Chung et al., "Slice Finder: Automated Data Slicing for Model Validation," ICDE 2019.
- Gow et al., "MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched Subset," PhysioNet, 2023.
- Johnson et al., "MIMIC-IV, a freely accessible electronic health record dataset," Scientific Data, 2023.

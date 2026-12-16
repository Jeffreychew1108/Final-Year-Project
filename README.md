# Railway Air Compressor Anomaly Detection (MetroPT-3)

A system that monitors the air production unit of a Porto Metro train and flags abnormal compressor behaviour. It uses pressure, motor current, oil temperature and valve signals from the MetroPT-3 dataset and combines two unsupervised models:

- an **Isolation Forest (IF)**, which scores how unusual the current compressor cycle looks, and
- a **Denoising Autoencoder (DAE)**, which scores how badly it can reconstruct the current sensor readings.

An alert is raised only when both models agree, plus a few rules that cut false alarms. The alerts are shown in a Streamlit dashboard where a maintenance engineer can review each alert episode and export the evidence.

## How it works

```
raw sensor readings (1 every 10 s)
   ─► preprocessing: clean, mark compressor cycles, chronological split
   ─► Isolation Forest  ─► IF ratio  (score / cutoff)
   ─► Denoising Autoencoder ─► DAE ratio (smoothed reconstruction error / cutoff)
   ─► Combined V3 rule
        both agree (IF > 1 and DAE > 1.02), and at least one of:
          • IF ≥ 1.12
          • oil share of DAE error over the last 30 min ≤ 40%
          • agreement for ≥ 60 s while oil temperature reached 81.55 °C in the last hour
   ─► alert episodes ─► dashboard and CSV / PDF export
```

A fixed-threshold rule (largest sensor Z-score above k = 5.25) is kept as the statistical baseline.

## Results

Test period (1 June – 1 September 2020), 660,116 readings, compared with the reported failure windows:

| Detector | Precision | Recall | F1 | AP | False alert episodes |
|---|---:|---:|---:|---:|---:|
| Fixed threshold (baseline) | 82.67% | 90.93% | 86.60% | 0.785 | 1,038 |
| Isolation Forest | 68.16% | 99.62% | 80.94% | 0.659 | 448 |
| Denoising Autoencoder | 82.26% | 99.78% | 90.18% | 0.711 | 23 |
| Combined V1 | 91.85% | 99.58% | 95.56% | 0.858 | 29 |
| Combined V2 | 96.31% | 91.33% | 93.76% | 0.923 | 5 |
| **Combined V3 (final)** | **96.35%** | **99.58%** | **97.94%** | **0.927** | 8 |

Combined V3 detects both test failures: 7 minutes into the June window and from the first reading of the July window. V2 detected only 22 of the 1,622 July failure readings; V3 detects 1,585. Full tables: [model_comparison.csv](results/final_comparison/model_comparison.csv) and [detection_timing.csv](results/final_comparison/detection_timing.csv).

The test period was looked at during development (it informed the V3 rule), so these numbers describe a historical replay rather than a fully unseen test.

## Requirements

- Python 3.14 (tested). Model packages are in `requirements.txt`; the dashboard packages are in `dashboard/requirements.txt`. Use two separate environments, because the dashboard needs a newer pandas.
- The MetroPT-3 CSV, which is not in this repository. Download `MetroPT3(AirCompressor).csv` from the [UCI MetroPT-3 dataset](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset) and place it in `data/`.
- No GPU needed.

## Run the dashboard

From the repository root, prepare the data and the dashboard cache:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/preprocess_metropt3.py --output-dir outputs/metropt3_preprocessing
.venv/bin/python dashboard/prepare_dashboard.py
```

Then start the dashboard in its own environment:

```bash
python3 -m venv .venv-dashboard
.venv-dashboard/bin/python -m pip install -r dashboard/requirements.txt
.venv-dashboard/bin/python dashboard/sensor_reference.py
.venv-dashboard/bin/python -m streamlit run dashboard/app.py
```

Open the localhost address printed by Streamlit. The cache builder loads the saved models from `models/` and checks its results against the published comparison table. Raw data, processed data and the SQLite cache stay in `data/` and `outputs/`, which are not committed.

If you already have a V1 or V2 cache, add V3 without refitting the models:

```bash
.venv-dashboard/bin/python dashboard/prepare_dashboard.py --upgrade-v3
```

The [dashboard guide](dashboard/README.md) explains each page.

## Tests

```bash
.venv-dashboard/bin/python -m pytest tests
```

Tests that open the dashboard on real data are skipped or fail until the cache has been built.

## Project layout

```
src/              the final system
  preprocess_metropt3.py    cleaning, cycle detection and chronological split
  fixed_threshold.py        baseline detector
  isolation_forest.py       IF features and scoring
  denoising_autoencoder.py  DAE scoring and smoothing
  detector.py               runs all three models on a split
  combined_v2.py, combined_v3.py   combined alert rules (V3 is used by the dashboard)
  training/                 scripts that trained or selected the final models
models/           saved models and settings (forest, autoencoder, scaler, cutoffs)
dashboard/        Streamlit app, cache builder and alert export
tests/            unit and dashboard tests
notebooks/        01–04: preprocessing and the three detectors, in order
experiments/      tuning history: IF versions 1–8, DAE versions 1–5, combined models
  studies/          full tuning studies with their protocols
  diagnostics/      stability and seed checks
  combined_v3/      the study that selected the V3 rule
scripts/          figure scripts and the script that rebuilds the comparison table
results/          published metrics, event timings and study results
```

## Notebooks

| Notebook | Topic |
|---|---|
| [01_preprocessing](notebooks/01_preprocessing.ipynb) | Cleaning the raw readings, marking cycles and failure windows, train/validation/test split |
| [02_fixed_threshold](notebooks/02_fixed_threshold.ipynb) | Z-score baseline and choosing k on validation |
| [03_isolation_forest](notebooks/03_isolation_forest.ipynb) | First Isolation Forest on complete compressor cycles |
| [04_denoising_autoencoder](notebooks/04_denoising_autoencoder.ipynb) | First Denoising Autoencoder and its reconstruction errors |

The notebooks read from `data/processed/`, so run 01 first.

## Model versions

Each model was tuned in numbered versions. The final models are IF version 6 and DAE version 1 with 30-minute score smoothing.

| Version | Isolation Forest | Denoising Autoencoder |
|---|---|---|
| 1 | [Complete compressor cycles](experiments/IF_tune_version1.py) | [Train the reconstruction model](experiments/DAE_tune_version1.py) |
| 2 | [Refined cycle definitions and features](experiments/IF_tune_version2.py) | [Compare smoothing windows](experiments/DAE_tune_version2.py) |
| 3 | [Score the current cycle at each reading](experiments/IF_tune_version3.py) | [Search network and noise settings](experiments/DAE_tune_version3.py) |
| 4 | [Compare running-cycle configurations](experiments/IF_tune_version4.py) | [Extend the architecture search](experiments/DAE_tune_version4.py) |
| 5 | [Tune precision and score thresholds](experiments/IF_tune_version5.py) | [Compare fixed seed groups](experiments/DAE_tune_version5.py) |
| 6 | [Compare sensor feature subsets](experiments/IF_tune_version6.py) (final) | — |
| 7 | [Compare scoring and alert policies](experiments/IF_tune_version7.py) | — |
| 8 | [Compare sampling and fitting choices](experiments/IF_tune_version8.py) | — |

Versions 4 onward are short launchers for the full study scripts in `experiments/studies/` and `experiments/diagnostics/`. Some of those studies need intermediate scores from earlier runs, which are not committed because of their size.

## Evaluation protocol

- **Training:** 1 February – 17 April 2020. Used to fit all models.
- **Validation:** 18 April – 31 May 2020 (failures 1 and 2). Used for all tuning and threshold choices.
- **Test:** 1 June – 1 September 2020 (failures 3 and 4). Used to report results.
- The reported failure windows are the only labels, and they are incomplete, so some alerts outside them may still be real problems.

## Limitations

- Only one compressor and four reported failures, so the results may not carry over to other trains.
- The test period informed the V3 rule, so its test scores are optimistic.
- The system detects failures as they happen. It does not forecast them in advance.

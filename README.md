# Railway air compressor monitoring

This project uses pressure, motor current, oil temperature and valve signals from a Porto Metro air production unit to investigate abnormal compressor behaviour. The dashboard answers two questions: when did the compressor raise an alert, and how did its readings compare with earlier operation in the same state?

## Model folders

Open the three files below to inspect the exact models used in the final comparison.

| Final model | Code | Saved model or parameters |
|---|---|---|
| Fixed Threshold | [fixed_threshold.py](implemented_pipeline/fixed_threshold.py) | [Sensor means, scales and k = 5.25](implemented_pipeline/artifacts/fixed_threshold.json) |
| Isolation Forest | [isolation_forest.py](implemented_pipeline/isolation_forest.py) | [500-tree forest](implemented_pipeline/artifacts/isolation_forest.joblib) |
| Denoising Autoencoder | [denoising_autoencoder.py](implemented_pipeline/denoising_autoencoder.py) | [Trained network](implemented_pipeline/artifacts/autoencoder.keras) and [training scaler](implemented_pipeline/artifacts/sensor_scaler.json) |

[detector.py](implemented_pipeline/detector.py) supplies the component scores. [combined_v3.py](implemented_pipeline/combined_v3.py) applies the selected alert rule. The fixed threshold is the statistical comparison model. [experimental_pipeline/](experimental_pipeline/) contains the tuning versions, study protocols and diagnostic scripts. Local `outputs/` holds generated data and the dashboard cache.

## Training the selected models

The [training folder](implemented_pipeline/training/) contains the source used to fit or select the retained configurations. The scoring files above load the resulting models and settings.

| Model | Selected configuration | Training and selection |
|---|---|---|
| Fixed Threshold | Validation-selected k = 5.25 | [Fit the training statistics and select k](implemented_pipeline/training/fixed_threshold_baseline.py) |
| Isolation Forest | IF v6 candidate `sensor_statistics20_samples256`, seed 42 | [Train the candidate forests](implemented_pipeline/training/run_if_precision_ablation.py) and [freeze the validation choice](implemented_pipeline/training/evaluate_if_precision_final.py) |
| Denoising Autoencoder | DAE v1 network `a3_n0.1_lr0.001`, seed 42, with the retained 30-minute score smoothing | [Build and train the network](implemented_pipeline/training/denoising_autoencoder.py) |

The IF training script includes the feature-subset candidates compared in v6. Its existing study protocol and intermediate inputs are documented with the [IF tuning study](experimental_pipeline/studies/metropt3_if_tuning/). The older version links also lead to the training folder where the fitted configuration was retained.

## Where to start

| To understand | Open |
|---|---|
| How raw readings become training, validation and test data | [Preprocessing notebook](notebooks/MetroPT3_Preprocessing.ipynb) and [its Python implementation](implemented_pipeline/preprocess_metropt3.py) |
| How each detector works | [Fixed threshold](notebooks/MetroPT3_Fixed_Threshold_Baseline.ipynb), [Isolation Forest](notebooks/IF_tune_version1.ipynb) and [denoising autoencoder](notebooks/DAE_tune_version1.ipynb) |
| What raises a dashboard alert | [Final IF + DAE scoring rule](implemented_pipeline/combined_v3.py) and [retained settings](implemented_pipeline/artifacts/settings.json) |
| How V3 addresses the July coverage loss | [Exploratory filter study](experimental_pipeline/combined_v3/README.md) and [V1–V3 comparison](results/combined_v3/comparison.csv) |
| When the system raised an alert | [Detector comparison](results/final_comparison/model_comparison.csv) and [timing for each fault](results/final_comparison/detection_timing.csv) |
| What the maintenance engineer sees | [Dashboard guide](dashboard/README.md) and [Streamlit entry point](dashboard/app.py) |

## Run the dashboard

Download the original `MetroPT3(AirCompressor).csv` from the [UCI MetroPT-3 dataset](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset). Place it in `data/`. From the repository root, create the model environment and prepare the historical readings:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python implemented_pipeline/preprocess_metropt3.py --output-dir outputs/metropt3_preprocessing
.venv/bin/python dashboard/prepare_dashboard.py
```

The cache builder loads the selected 500-tree Isolation Forest and trained autoencoder from [implemented_pipeline/](implemented_pipeline/). The forest is the fitted estimator from the retained seed-42 feature-subset study (20 inputs, 500 trees). The builder loads the saved training means, scales and selected cutoff for the fixed-threshold baseline. It checks the reconstructed results against the published validation and test comparison, which includes all three combined rules. The raw CSV, processed records and SQLite database stay on your machine.

If you have a V1 or V2 dashboard cache, add V3 from the existing readings and component scores without refitting either model. Run this from the repository root before restarting Streamlit:

```bash
.venv-dashboard/bin/python dashboard/prepare_dashboard.py --upgrade-v3
```

To rebuild the cache from the prepared data, run `.venv/bin/python dashboard/prepare_dashboard.py --force`.

Start the interface in its own environment:

```bash
python3 -m venv .venv-dashboard
.venv-dashboard/bin/python -m pip install -r dashboard/requirements.txt
.venv-dashboard/bin/python dashboard/sensor_reference.py
.venv-dashboard/bin/python -m streamlit run dashboard/app.py
```

Open the localhost address printed by Streamlit. The model environment uses Python 3.14 and the versions in `requirements.txt`. The interface uses a different pandas version, so keep the two environments separate.

## Models and results

The February to mid-April training period precedes both evaluation periods. April and May contain two reported fault windows; June and July contain two more. The table compares alerts with the June–September reference labels. The test period was inspected during development, so the figures describe historical performance.

| Detector | Precision | Recall | F1 | AP | Alert episodes entirely outside reported windows |
|---|---:|---:|---:|---:|---:|
| Fixed threshold | 82.67% | 90.93% | 86.60% | 0.7849 | 1,038 |
| Isolation Forest | 68.16% | 99.62% | 80.94% | 0.6594 | 448 |
| Denoising autoencoder | 82.26% | 99.78% | 90.18% | 0.7110 | 23 |
| Combined v1 (p264) | 91.85% | 99.58% | 95.56% | 0.8579 | 29 |
| Combined v2 | 96.31% | 91.33% | 93.76% | 0.9225 | **5** |
| Combined v3 (dashboard) | **96.35%** | **99.58%** | **97.94%** | **0.9272** | 8 |

The dashboard uses Combined V3. Both detectors must agree (IF ratio above 1 and DAE ratio above 1.02). V2 accepts this agreement if the IF ratio reaches 1.12 or the trailing 30-minute median oil share of reconstruction error is at most 40%. V3 retains those alerts. It also accepts continuous agreement lasting at least 60 seconds if measured oil temperature reached 81.55 °C during the last hour of that same run. A disagreement, recording break over 20 seconds or segment change clears the timer and peak.

V3 kept the same April–May flags as V2 (96.05% precision and 98.88% recall). In July, V3 flagged 1,585 of 1,622 readings inside the reported window, compared with 22 for V2. It was active at the reported start. The later replay includes eight wholly outside-window episodes, up from five with V2. These episodes have uncertain fault status. July informed the choice of V3, so the results describe a historical replay. See the [filter study](experimental_pipeline/combined_v3/README.md) for sensitivity and selection details.

[Validation and test metrics](results/final_comparison/model_comparison.csv) · [Event coverage and timing](results/final_comparison/detection_timing.csv)

## IF and DAE versions

Open a version to read its code. Versions are numbered separately for each model in study order. A tuning study can compare several configurations. The dashboard uses the retained settings linked above.

| Version | Isolation Forest (IF) | Denoising autoencoder (DAE) |
|---|---|---|
| 1 | [Complete compressor cycles](experimental_pipeline/IF_tune_version1.py) | [Train the reconstruction model](experimental_pipeline/DAE_tune_version1.py) |
| 2 | [Refined cycle definitions and features](experimental_pipeline/IF_tune_version2.py) | [Compare smoothing windows on its scores](experimental_pipeline/DAE_tune_version2.py) |
| 3 | [Score the current cycle at each reading](experimental_pipeline/IF_tune_version3.py) | [Search network and noise settings](experimental_pipeline/DAE_tune_version3.py) |
| 4 | [Compare running-cycle configurations](experimental_pipeline/IF_tune_version4.py) | [Extend the architecture and scoring search](experimental_pipeline/DAE_tune_version4.py) |
| 5 | [Tune precision and score thresholds](experimental_pipeline/IF_tune_version5.py) | [Compare fixed seed groups](experimental_pipeline/DAE_tune_version5.py) |
| 6 | [Compare sensor feature subsets](experimental_pipeline/IF_tune_version6.py) | — |
| 7 | [Compare scoring and alert policies](experimental_pipeline/IF_tune_version7.py) | — |
| 8 | [Compare sampling and fitting choices](experimental_pipeline/IF_tune_version8.py) | — |

The version entries link to the relevant training or study scripts. Their source files and experiment notes are under [studies](experimental_pipeline/studies/) and [diagnostics](experimental_pipeline/diagnostics/). Launch those studies from the repository root.

## Reproduce an analysis

The [experimental pipeline](experimental_pipeline/) contains the numbered detector studies. The [four notebooks](notebooks/) walk through the original experiments and use `data/processed/` by default. The [percentile-fusion script](experimental_pipeline/combined_model.py) records an earlier combination experiment.

After preparing the dashboard cache, run the analysis you need from the repository root:

| Task | Command | Local output |
|---|---|---|
| Rebuild the detector comparison | `.venv-dashboard/bin/python analysis/build_final_model_comparison.py` | `results/latest/final_comparison/` |

The [results directory](results/) contains the published comparison tables, event timings and supporting study results. Historical source manifests refer to the paths and revisions used at the time of each experiment. Some searches require intermediate scores and checkpoints from earlier runs. The dashboard setup uses the retained configuration directly.

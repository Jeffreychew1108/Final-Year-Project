# Combined V3 experiment

V3 restores the July coverage lost by V2 in the MetroPT-3 historical replay. July informed the experiment and the final choice. The dashboard uses this V3 rule. This study evaluates detection during reported failures. It makes no claim about forecasting a failure before it starts.

## Run from the repository root

Follow the [dashboard setup](../../README.md#run-the-dashboard) to prepare the dashboard SQLite cache. The experiment uses the saved model scores and seven squared reconstruction errors. It opens the database read-only and does not retrain either model.

```bash
python3 -m unittest discover -s experimental_pipeline/combined_v3 -v
python3 experimental_pipeline/combined_v3/run.py
```

The second command uses [saved training cutoffs](../../results/combined_v3/training_limits.csv) and writes a fresh copy to `results/latest/combined_v3/`. To recompute those cutoffs, run the following command with the original preprocessing export.

```bash
python3 experimental_pipeline/combined_v3/run.py --train outputs/metropt3_preprocessing/metropt3_train.csv.gz
```

Use `--db` to point to another V2 or V3 cache or `--out` to choose a different results directory. The runner checks V1 and V2 against cached decisions and published metrics, then checks the compressed search against the full evaluation for the main rules.

## How a reading becomes an alert

[combined_v3.py](../../implemented_pipeline/combined_v3.py) works on one chronological split at a time. It takes no failure dates or labels. Both model inputs are ratios to their original cutoffs.

1. V1 requires IF above 1 and DAE above 1.02 at the same reading.
2. V2 keeps those readings if IF is at least 1.12 or the trailing 30-minute median oil share of DAE squared error is at most 40%.
3. V3 keeps every V2 flag. It also accepts a V1 flag when agreement has continued for at least 60 seconds and measured oil temperature has reached 81.55 °C within the last 60 minutes of that same uninterrupted run. A single high temperature reading can satisfy the temperature condition. Without continuing agreement it cannot produce an alert.

The temperature threshold is the higher of the training 99th percentiles for COMP 0 and 1 (81.55 and 72.15 °C), calculated on 562,564 rows from 1 February through 17 April. Both measurements and quantiles use six decimal places for inclusive comparisons. This is a statistical reference for this dataset, not an equipment safety limit.

Disagreement clears both the timer and the peak. A segment change or gap over 20 seconds resets all rolling history. Windows exclude the left boundary and include the current reading. The code never goes back to flag earlier readings. V3 uses the V1 score capped by the larger of the V2 gate margin and elapsed agreement seconds divided by 60 when the temperature condition passes. The cutoff is strictly above 1, with inclusive gate ties nudged above 1. Scores rank readings for average precision (AP) and are not probabilities.

## What was tested

[run.py](run.py) evaluates 555 distinct rules on each split, including both baselines. [All settings and outcomes](../../results/combined_v3/experiments.csv) are retained. Filter the family column to inspect each experiment.

| Family | Rules | Change |
|---|---:|---|
| baseline | 2 | V1 and V2 |
| priority | 9 | Change only the IF priority ratio |
| share_limit | 8 | Change only the oil error share limit |
| share_minutes | 4 | Change only the trailing median window |
| joint | 428 | Remaining combinations of the three settings |
| persistence | 8 | Restore V1 after 30 seconds to 60 minutes of agreement |
| thermal_persistence | 32 | Also require a high five-minute median temperature |
| peak_persistence | 64 | Require a recent temperature peak during continuous agreement |

The 60-second duration alone reduced validation precision to 49.91%. The 5-minute temperature median with the training 95th percentile retained 95.33% validation precision but produced 20 wholly outside-window episodes in the later period. The peak rule was explored after reviewing those results.

Each split must reach 90% precision, at least V2 recall, at least 90% coverage per event and no additional first in-window delay versus V1. These are project targets. First and second events are April and May for validation, June and July for the later replay. Missing detections receive infinite delay. Coverage uses observed readings in each documented window. Macro coverage weights each event equally.

Ranking on validation alone leaves V2 first after ties. V3 gives exactly the same validation flags. The [retrospective shortlist](../../results/combined_v3/shortlist.csv) uses both splits and contains 12 candidates. It prioritises macro coverage, fewer wholly outside episodes, fewer total episodes and fewer outside readings. The 30- and 60-second variants tied on these criteria. V3 uses the longer confirmation time. The entire selection is exploratory because all four events were already known.

## Reading the results

| Rule | Period | Precision | Recall | F1 | AP | Outside / all episodes |
|---|---|---:|---:|---:|---:|---:|
| V1 | Apr–May | 49.79% | 98.88% | 66.23% | 0.7820 | 17 / 19 |
| V2 | Apr–May | 96.05% | 98.88% | 97.45% | 0.9728 | 9 / 11 |
| V3 | Apr–May | 96.05% | 98.88% | 97.45% | 0.9728 | 9 / 11 |
| V1 | Jun–Sep | 91.85% | 99.58% | 95.56% | 0.8579 | 29 / 34 |
| V2 | Jun–Sep | 96.31% | 91.33% | 93.76% | 0.9225 | 5 / 10 |
| V3 | Jun–Sep | 96.35% | 99.58% | 97.94% | 0.9272 | 8 / 13 |

- [Comparison](../../results/combined_v3/comparison.csv) counts readings for precision, recall and F1. The column false_alert_episodes follows the existing evaluation convention and counts episodes entirely outside reported windows. Their actual fault status is unknown.
- [Event timing](../../results/combined_v3/events.csv) measures the first flagged observation inside each window. A zero delay means an alert was present at the documented start. It does not establish advance warning.
- [Filter audit](../../results/combined_v3/filter_audit.csv) shows the median IF ratio, oil error share and measured oil temperature among V1 readings removed by V2. V3 restored 1,563 July readings and 52 outside readings. It left validation unchanged.
- [Sensitivity](../../results/combined_v3/sensitivity.csv) separately varies the oil threshold without selecting a new rule. At 82.05 °C July coverage falls to 85.82%. The threshold and 60-minute peak retention need evaluation on new failure events.

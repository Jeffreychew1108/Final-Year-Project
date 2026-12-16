"""Refined Isolation Forest on operating-cycle features for the supplied MetroPT-3 FYP.

Three changes from isolation_forest_cycles.py, chosen on the validation split only:
- 500 trees instead of 100, to reduce run-to-run variation (fixed, not selected);
- recording gaps up to a chosen length no longer cut a cycle in two;
- a non-redundant feature set is tried beside the original 40 features.
The test split is scored once with the frozen settings. Reference-window metrics are proxy-label metrics.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import pickle
import platform
import tempfile

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest

import fixed_threshold_baseline as baseline
import isolation_forest_cycles as forest

GAPS_SECONDS = [20, 120, 300, 600]
N_ESTIMATORS = 500
# Reservoirs repeats TP3 and H1 mirrors TP2 (IR correlation analysis); range is max minus min.
NON_REDUNDANT = (['duration_seconds', 'load_fraction']
                 + [f'{sensor}_{stat}' for sensor in ['TP2', 'TP3', 'DV_pressure', 'Oil_temperature', 'Motor_current']
                    for stat in ['mean', 'std', 'min', 'max']]
                 + ['TP3_change', 'Oil_temperature_change'])
FEATURE_SETS = {'all 40': forest.CYCLE_FEATURES, 'non-redundant 24': NON_REDUNDANT}
SELECTED = forest.SELECTED


def recut_cycles(frame: pd.DataFrame, max_gap_seconds: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Start a cycle at a COMP 0-to-1 change or after a gap longer than max_gap_seconds.

    Returns the frame used to build cycle features (its segment_id = stretch with no longer gap) and
    the frame used for scoring records (original segment_id, so alert episodes match the other models).
    """
    gap = frame['timestamp'].diff().dt.total_seconds()
    long_gap = gap.isna() | gap.gt(max_gap_seconds)
    rising = frame['COMP'].eq(1) & frame['COMP'].shift().eq(0)
    cycle = (long_gap | rising).cumsum().astype('int32')
    return frame.assign(operating_cycle_id=cycle, segment_id=long_gap.cumsum().astype('int32')), frame.assign(operating_cycle_id=cycle)


def fit_forest(train_cycles: pd.DataFrame, features: list[str], seed: int = forest.SEED,
               n_estimators: int = N_ESTIMATORS) -> IsolationForest:
    settings = {**forest.FOREST_SETTINGS, 'n_estimators': n_estimators}
    return IsolationForest(**settings, random_state=seed).fit(train_cycles[features].to_numpy(dtype=float))


def cycle_scores(model: IsolationForest, cycles: pd.DataFrame, features: list[str]) -> np.ndarray:
    return -model.score_samples(cycles[features].to_numpy(dtype=float))


def score_cycles(cycles: pd.DataFrame, model: IsolationForest, features: list[str], reference: dict) -> pd.DataFrame:
    cycles = cycles.copy()
    cycles['anomaly_score'] = cycle_scores(model, cycles, features)
    values = cycles[forest.CYCLE_FEATURES].to_numpy(dtype=float)
    outside = (values < np.asarray(reference['lower'])) | (values > np.asarray(reference['upper']))
    # Context for investigation over all 40 summaries, not only the model inputs; not a fault diagnosis.
    cycles['unusual_feature_count'] = outside.sum(axis=1)
    cycles['unusual_features'] = [';'.join(np.asarray(forest.CYCLE_FEATURES)[row]) for row in outside]
    return cycles


def row_scores(row_frame: pd.DataFrame, cycles: pd.DataFrame) -> np.ndarray:
    return cycles['anomaly_score'].to_numpy()[forest.row_positions(row_frame, cycles)]


def count_episodes(row_frame: pd.DataFrame, scores: np.ndarray, threshold: float) -> int:
    rows = row_frame[baseline.CONTEXT_COLUMNS].copy().reset_index(drop=True)
    rows['anomaly_score'] = scores
    rows['is_anomaly'] = rows['anomaly_score'].gt(float(threshold))
    rows['top_sensor'] = ''
    return len(baseline.build_alert_episodes(rows)[1])


def search_configs(frames: dict[str, pd.DataFrame], windows: list[dict]) -> tuple[dict, pd.DataFrame]:
    """Threshold per configuration with the usual rule, then the configuration with the best validation F1."""
    reference = frames['validation'].reported_failure_reference
    rows, kept = [], {}
    for gap in GAPS_SECONDS:
        recut = {name: recut_cycles(frame, gap) for name, frame in frames.items()}
        cycles = {name: forest.build_cycles(cycle_frame) for name, (cycle_frame, _) in recut.items()}
        for set_name, features in FEATURE_SETS.items():
            # The first row repeats the initial model (100 trees) for reference; it cannot be selected.
            for trees in ([100, N_ESTIMATORS] if gap == 20 and set_name == 'all 40' else [N_ESTIMATORS]):
                model = fit_forest(cycles['train'], features, n_estimators=trees)
                train = cycle_scores(model, cycles['train'], features)
                scored = cycles['validation'].assign(anomaly_score=cycle_scores(model, cycles['validation'], features))
                validation = row_scores(recut['validation'][1], scored)
                threshold, quantile, table = forest.select_threshold(train, validation, reference)
                metric = baseline.point_metrics(reference, validation, threshold)
                flagged = scored.loc[scored.anomaly_score.gt(threshold)]
                detected = sum(bool(flagged['start'].le(pd.Timestamp(w['End'])).mul(flagged['end'].ge(pd.Timestamp(w['Start']))).any())
                               for w in windows if frames['validation'].timestamp.between(w['Start'], w['End']).any())
                key = (gap, set_name, trees)
                kept[key] = {'threshold_search': table, 'threshold': threshold, 'quantile': quantile}
                rows.append({'max_bridged_gap_seconds': gap, 'feature_set': set_name, 'features': len(features),
                             'n_estimators': trees, 'selectable': trees == N_ESTIMATORS,
                             'validation_cycles': len(cycles['validation']), 'threshold': threshold, 'training_quantile': quantile,
                             **{k: metric[k] for k in ['precision', 'recall', 'f1', 'average_precision_AP', 'alert_rows']},
                             'alert_episodes': count_episodes(recut['validation'][1], validation, threshold),
                             'flagged_cycles': len(flagged), 'flagged_incomplete_cycles': int(flagged['incomplete'].sum()),
                             'events_detected': detected})
    table = pd.DataFrame(rows)
    best = (table.loc[table.selectable]
            .sort_values(['f1', 'precision', 'features', 'max_bridged_gap_seconds'], ascending=[False, False, True, True]).iloc[0])
    table['selected'] = (table.max_bridged_gap_seconds.eq(best.max_bridged_gap_seconds)
                         & table.feature_set.eq(best.feature_set) & table.n_estimators.eq(best.n_estimators))
    choice = kept[(int(best.max_bridged_gap_seconds), best.feature_set, int(best.n_estimators))]
    return {'gap': int(best.max_bridged_gap_seconds), 'feature_set': best.feature_set,
            'features': FEATURE_SETS[best.feature_set], **choice}, table


def freeze_model(model: IsolationForest, reference: dict, config: dict, train_cycles: pd.DataFrame,
                 search: pd.DataFrame, output_dir: Path) -> tuple[dict, dict]:
    params = {'model': 'Isolation Forest refined', 'unit': 'Operating cycle inside one split',
              'max_bridged_gap_seconds': config['gap'], 'candidate_gaps_seconds': GAPS_SECONDS,
              'feature_set': config['feature_set'], 'features': config['features'],
              'candidate_feature_sets': {name: len(features) for name, features in FEATURE_SETS.items()},
              **forest.FOREST_SETTINGS, 'n_estimators': N_ESTIMATORS, 'random_state': forest.SEED,
              'training_cycles': len(train_cycles), 'score': 'Negated score_samples; higher is more unusual',
              'threshold': float(config['threshold']), 'threshold_training_quantile': config['quantile'],
              'reference_quantile': forest.REFERENCE_QUANTILE,
              'reference_threshold': float(np.quantile(train_cycles['anomaly_score'], forest.REFERENCE_QUANTILE)),
              'rule': 'cycle anomaly score > threshold, copied to every observation of the cycle',
              'candidate_quantiles': forest.QUANTILES, 'selection_split': 'validation',
              'selection_objective': 'Timestamp F1 against reference-window proxy labels: threshold per configuration, then configuration',
              'tie_break': 'Higher precision, then fewer features, then the shorter bridged gap',
              'feature_reference': reference, 'frozen_before_test_load': True,
              'frozen_at': datetime.now().astimezone().isoformat(),
              'train_end': '2020-04-17 23:59:59', 'validation_end': '2020-05-31 23:59:59',
              'score_resolution': 'Cycle; known only when the cycle ends', 'point_adjustment': False}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    settings_path, forest_path = output_dir / 'isolation_forest_refined_model.json', output_dir / 'isolation_forest_refined_model.pkl'
    settings_path.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding='utf-8')
    with forest_path.open('wb') as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    baseline.write_csv(search, output_dir / 'validation_configuration_search.csv')
    baseline.write_csv(config['threshold_search'], output_dir / 'validation_threshold_search.csv')
    return params, {'settings': baseline.sha256_file(settings_path), 'forest': baseline.sha256_file(forest_path)}


def seed_stability(row_frames: dict, cycles: dict, params: dict, windows: list[dict], seeds=forest.STABILITY_SEEDS) -> pd.DataFrame:
    """Refit the frozen configuration with other seeds; never used for selection."""
    features, rows = params['features'], []
    for seed in [forest.SEED, *seeds]:
        model = fit_forest(cycles['train'], features, seed)
        scores = {name: cycles[name].assign(anomaly_score=cycle_scores(model, cycles[name], features)) for name in cycles}
        threshold, quantile, _ = forest.select_threshold(scores['train']['anomaly_score'],
                                                         row_scores(row_frames['validation'], scores['validation']),
                                                         row_frames['validation'].reported_failure_reference)
        row = {'seed': seed, 'primary_model': seed == forest.SEED, 'threshold_training_quantile': quantile}
        for name in ['validation', 'test']:
            values = row_scores(row_frames[name], scores[name])
            metric = baseline.point_metrics(row_frames[name].reported_failure_reference, values, threshold)
            row.update({f'{name}_{key}': metric[key] for key in ['precision', 'recall', 'f1', 'average_precision_AP']})
            inside = [row_frames[name].timestamp.between(w['Start'], w['End'], inclusive='both').to_numpy() for w in windows]
            inside = [mask for mask in inside if mask.any()]
            row[f'{name}_events_detected'] = sum(bool((values[mask] > threshold).any()) for mask in inside)
            row[f'{name}_events'] = len(inside)
        rows.append(row)
    return pd.DataFrame(rows)


def compare_models(results_dir: Path, output_dir: Path) -> pd.DataFrame:
    """One test-split row per model, read from each model's saved results; all use the same records."""
    results_dir = Path(results_dir)
    sources = [('Fixed Threshold (baseline)', results_dir, 'Fixed Threshold selected'),
               ('Isolation Forest (initial)', results_dir / 'isolation_forest', 'Isolation Forest selected'),
               ('Isolation Forest (refined)', Path(output_dir), SELECTED),
               ('Denoising Autoencoder (initial)', results_dir / 'denoising_autoencoder', 'Denoising Autoencoder selected'),
               ('Denoising Autoencoder (refined)', results_dir / 'denoising_autoencoder_refined', 'Denoising Autoencoder refined')]
    rows = []
    for name, folder, label in sources:
        if not (folder / 'model_comparison_metrics.csv').is_file():
            continue
        metrics = pd.read_csv(folder / 'model_comparison_metrics.csv')
        metric = metrics.loc[metrics.model.eq(label) & metrics['split'].eq('test')].iloc[0]
        burden = pd.read_csv(folder / 'alert_burden.csv').set_index('split').loc['test']
        events = pd.read_csv(folder / 'failure_event_evaluation.csv')
        events = events.loc[events['split'].eq('test')]
        rows.append({'model': name, 'precision': metric.precision, 'recall': metric.recall, 'f1': metric.f1,
                     'average_precision_AP': metric.average_precision_AP,
                     'test_failures_detected': int(events.detected_during_window.sum()), 'test_failures': len(events),
                     'alert_episodes_outside_failure_periods': int(burden.outside_reference_alert_episodes)})
    table = pd.DataFrame(rows)
    baseline.write_csv(table, Path(output_dir) / 'comparison_with_other_models.csv')
    return table


def plot_configuration_search(search: pd.DataFrame, output_dir: Path) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    shown = search.loc[search.selectable]
    gaps = sorted(shown.max_bridged_gap_seconds.unique())
    position = {gap: i for i, gap in enumerate(gaps)}
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout='constrained')
    for (set_name, colour, marker) in [('all 40', '#326a9f', 'o'), ('non-redundant 24', '#b24b35', 's')]:
        part = shown.loc[shown.feature_set.eq(set_name)]
        x = [position[g] for g in part.max_bridged_gap_seconds]
        axes[0].plot(x, part.f1, color=colour, marker=marker, markersize=6, label=f'{set_name} features')
        axes[1].plot(x, part.alert_episodes, color=colour, marker=marker, markersize=6, label=f'{set_name} features')
    best = shown.loc[shown.selected].iloc[0]
    for ax in axes:
        ax.axvline(position[best.max_bridged_gap_seconds], linestyle='--', color='black',
                   label=f'Selected: {best.feature_set}, gaps up to {int(best.max_bridged_gap_seconds)} s' if ax is axes[0] else None)
        ax.grid(alpha=.2)
        ax.legend()
    axes[0].set(ylabel='Validation F1', ylim=(-.02, 1.02), title=f'Isolation Forest configuration chosen on validation data only ({N_ESTIMATORS} trees)')
    axes[1].set(ylabel='Validation alert episodes', xlabel='Longest recording gap bridged inside a cycle')
    axes[1].set_xticks(range(len(gaps)), ['20 s (initial)' if g == 20 else f'{g // 60} min' for g in gaps])
    path = Path(output_dir) / 'validation_configuration_selection.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def verify_results(row_frames: dict, cycles: dict, predictions: dict, metrics: pd.DataFrame, events: pd.DataFrame,
                   hashes: dict, input_hashes: dict, data_dir: Path, metadata: dict, initial_dir: Path,
                   output_dir: Path) -> pd.DataFrame:
    checks = []
    def check(name, passed, detail):
        checks.append({'Check': name, 'Passed': bool(passed), 'Detail': str(detail)})
    settings_path = Path(output_dir) / 'isolation_forest_refined_model.json'
    forest_path = Path(output_dir) / 'isolation_forest_refined_model.pkl'
    restored = json.loads(settings_path.read_text())
    with forest_path.open('rb') as f:
        model = pickle.load(f)
    features, gap = restored['features'], restored['max_bridged_gap_seconds']
    check('Frozen settings unchanged during test evaluation', baseline.sha256_file(settings_path) == hashes['settings'], hashes['settings'])
    check('Frozen forest unchanged during test evaluation', baseline.sha256_file(forest_path) == hashes['forest'], hashes['forest'])
    check('Model inputs are documented cycle features only', set(features) <= set(forest.CYCLE_FEATURES)
          and not set(features) & set(metadata['excluded_model_inputs']), f'{len(features)} features')
    check('Configuration and threshold chosen on validation only', restored['selection_split'] == 'validation'
          and restored['frozen_before_test_load'], f"gap {gap} s, {restored['feature_set']}, threshold {restored['threshold']:.4f}")
    check('Forest fitted on training cycles only', restored['training_cycles'] == len(cycles['train'])
          and model.n_estimators == N_ESTIMATORS, restored['training_cycles'])
    manifest = {}
    for line in (Path(data_dir) / 'checksums.sha256').read_text().splitlines():
        digest, filename = line.split('  ', 1)
        manifest[filename] = digest
    for split in baseline.SPLITS:
        pred, source, table = predictions[split], row_frames[split], cycles[split]
        check(f'{split} row counts preserved', len(pred) == len(source) == int(table['observations'].sum()), len(pred))
        inner = source['timestamp'].diff().dt.total_seconds().where(source['operating_cycle_id'].eq(source['operating_cycle_id'].shift()))
        check(f'{split} no cycle bridges a gap longer than {gap} s', not inner.gt(gap).any(), f'Longest bridged gap {inner.max():.0f} s')
        initial_cycles = Path(initial_dir) / f'isolation_forest_{split}_cycles.csv'
        if initial_cycles.is_file():
            recut20 = forest.build_cycles(recut_cycles(source.drop(columns='operating_cycle_id').assign(
                operating_cycle_id=0), 20)[0])
            check(f'{split} cutting at 20 s reproduces the initial cycles', len(recut20) == len(pd.read_csv(initial_cycles, usecols=['operating_cycle_id'])),
                  f'{len(recut20)} cycles')
        reloaded = pd.read_csv(Path(output_dir) / f'isolation_forest_{split}_predictions.csv.gz',
                               parse_dates=['timestamp', 'score_available_at'], float_precision='round_trip')
        same = list(reloaded.columns) == list(pred.columns) and len(reloaded) == len(pred)
        if same:
            same = all(np.array_equal(reloaded[column].to_numpy(), pred[column].to_numpy()) for column in pred)
        check(f'{split} saved predictions match all rows', same, f'All {len(pred.columns)} columns')
        check(f'{split} reloaded forest reproduces cycle scores', np.array_equal(cycle_scores(model, table, features),
                                                                            table['anomaly_score'].to_numpy()), len(table))
        changed = source.copy()
        changed['reported_failure_reference'] = ~changed['reported_failure_reference']
        check(f'{split} features ignore reference labels', forest.build_cycles(recut_cycles(changed, gap)[0])[features].equals(table[features]),
              'Reference flag inverted; cycle features unchanged')
        row = metrics.loc[metrics.model.eq(SELECTED) & metrics['split'].eq(split)].iloc[0]
        check(f'{split} confusion counts sum to rows', int(row.tn + row.fp + row.fn + row.tp) == len(pred), len(pred))
        check(f'{split} input file unchanged', baseline.sha256_file(Path(data_dir) / metadata['data_files'][split]) == input_hashes[split], input_hashes[split])
        check(f'{split} input matches verified preprocessing manifest', input_hashes[split] == manifest[metadata['data_files'][split]], 'SHA-256 matches prior exported data')
    check('Four reference events evaluated once', len(events) == 4 and events.failure.is_unique, len(events))
    check('Two held-out reference events evaluated', int(events['split'].eq('test').sum()) == 2, 'Failure 3 and Failure 4')
    check('Timestamp recall uses cycle flags only', not restored['point_adjustment'], 'No whole-window positive replacement')
    results = pd.DataFrame(checks)
    baseline.write_csv(results, Path(output_dir) / 'isolation_forest_refined_verification.csv')
    if not results.Passed.all():
        raise AssertionError(results.loc[~results.Passed].to_string(index=False))
    return results


def run_refined(data_dir: Path, output_dir: Path, initial_dir: Path, results_dir: Path, validation_only: bool = False) -> dict:
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'metropt_baseline_matplotlib'))
    meta = json.loads((data_dir / 'preprocessing_metadata.json').read_text())
    windows = meta['failure_windows']
    input_hashes = {name: baseline.sha256_file(data_dir / meta['data_files'][name]) for name in baseline.SPLITS}
    frames = {name: baseline.read_split(data_dir, name, meta) for name in ['train', 'validation']}
    config, search = search_configs(frames, windows)
    recut = {name: recut_cycles(frame, config['gap']) for name, frame in frames.items()}
    row_frames = {name: row_frame for name, (_, row_frame) in recut.items()}
    cycles = {name: forest.build_cycles(cycle_frame) for name, (cycle_frame, _) in recut.items()}
    model, reference = fit_forest(cycles['train'], config['features']), forest.fit_feature_reference(cycles['train'])
    cycles = {name: score_cycles(table, model, config['features'], reference) for name, table in cycles.items()}
    params, hashes = freeze_model(model, reference, config, cycles['train'], search, output_dir)
    print(search.round(4).to_string(index=False), flush=True)
    print(f"Frozen: gaps up to {config['gap']} s bridged, {config['feature_set']} features, threshold={config['threshold']:.4f} "
          f"(training-cycle scores, percentile {config['quantile'] * 100:g}).", flush=True)
    if validation_only:
        print('Stopped before the held-out test split was read.', flush=True)
        return {'gap_seconds': config['gap'], 'feature_set': config['feature_set'], 'test_evaluated': False}
    print('Loading held-out test now.', flush=True)
    cycle_frame, row_frames['test'] = recut_cycles(baseline.read_split(data_dir, 'test', meta), config['gap'])
    cycles['test'] = score_cycles(forest.build_cycles(cycle_frame), model, config['features'], reference)
    predictions, metrics, episodes, burden, events = forest.evaluate_sets(row_frames, cycles, params, windows, output_dir)
    stability = seed_stability(row_frames, cycles, params, windows)
    baseline.write_csv(stability, output_dir / 'seed_stability.csv')
    comparison = compare_models(results_dir, output_dir)
    figures = [plot_configuration_search(search, output_dir),
               *forest.make_figures(row_frames, predictions, cycles, params, config['threshold_search'], metrics, windows, output_dir)]
    checks = verify_results(row_frames, cycles, predictions, metrics, events, hashes, input_hashes, data_dir, meta, initial_dir, output_dir)
    summary = {'gap_seconds': config['gap'], 'feature_set': config['feature_set'], 'threshold': config['threshold'],
               'threshold_training_quantile': config['quantile'], 'test_evaluated': True,
               'input_sha256': input_hashes, 'model_sha256_before_test': hashes, 'checks_passed': int(checks.Passed.sum()),
               'label_policy': 'Reported-window proxy labels; neither confirmed normal nor complete anomaly labels',
               'score_timing': 'A cycle is scored when it ends; first_alert_in_window is retrospective, score_available columns are not',
               'episode_ids': 'Local to each split; join using split and alert_episode_id',
               'models_compared': comparison.model.tolist(),
               'versions': {'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__, 'scikit_learn': sklearn.__version__},
               'figures': [p.name for p in figures]}
    (output_dir / 'isolation_forest_refined_metadata.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(comparison.round(4).to_string(index=False), flush=True)
    return summary


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=root / 'data/processed')
    parser.add_argument('--output-dir', type=Path, default=root / 'results/latest/isolation_forest_refined')
    parser.add_argument('--initial-dir', type=Path, default=root / 'results/latest/isolation_forest')
    parser.add_argument('--results-dir', type=Path, default=root / 'results/latest')
    parser.add_argument('--validation-only', action='store_true', help='Stop before the held-out test split is read.')
    args = parser.parse_args()
    run_refined(args.data_dir, args.output_dir, args.initial_dir, args.results_dir, args.validation_only)

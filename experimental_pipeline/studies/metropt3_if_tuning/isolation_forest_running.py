"""Isolation Forest versions 3 and 4: score the operating cycle so far, at every record.

Versions 1 and 2 summarise a cycle only after it ends, so a long abnormal cycle raises its
alert hours late. Here every record gets the summaries of its cycle from the first record up to
itself (elapsed time, load fraction, running mean, standard deviation, minimum, maximum, range
and change), and the forest is fitted on these running summaries from the training period, so
a score only uses past readings (version 3). Version 4 adds the trailing median used by the
refined autoencoder. Settings are chosen on the validation split with the event rule (every
validation failure flagged, then highest F1); the test split is scored once.
Reference-window metrics are proxy-label metrics.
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
from sklearn.metrics import precision_recall_curve

import fixed_threshold_baseline as baseline
import isolation_forest_cycles as forest
import isolation_forest_refined as iref

SENSORS = baseline.FEATURES
GAPS_SECONDS = [20, 120]
WINDOWS_MINUTES = [0, 1, 2, 5, 10, 15, 30]
FEATURE_SETS = iref.FEATURE_SETS
N_ESTIMATORS = 500
QUANTILES = ([round(float(q), 2) for q in np.arange(.90, .991, .01)]
             + [round(float(q), 3) for q in np.arange(.991, .9991, .001)] + [.9995, .9999])
SELECTED = forest.SELECTED
REFERENCE = f'Isolation Forest train {forest.REFERENCE_QUANTILE:.0%}'


def running_features(frame: pd.DataFrame, max_gap_seconds: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summaries of each record's cycle from its first record up to this one; nothing later is used.

    The names match the cycle features of versions 1 and 2; duration_seconds is the time elapsed so far.
    """
    cycle_frame, row_frame = iref.recut_cycles(frame, max_gap_seconds)
    cycle = cycle_frame['operating_cycle_id']
    def by_cycle(series):
        return series.groupby(cycle, sort=False)
    count = cycle.groupby(cycle, sort=False).cumcount() + 1
    columns = {'duration_seconds': (frame['timestamp'] - by_cycle(frame['timestamp']).transform('first')).dt.total_seconds(),
               'load_fraction': by_cycle(1 - frame['COMP']).cumsum() / count}
    for sensor in SENSORS:
        x = frame[sensor].astype(float)
        mean = by_cycle(x).cumsum() / count
        spread = (by_cycle(x * x).cumsum() / count - mean ** 2).clip(lower=0)
        low, high = by_cycle(x).cummin(), by_cycle(x).cummax()
        columns.update({f'{sensor}_mean': mean, f'{sensor}_std': np.sqrt(spread), f'{sensor}_min': low,
                        f'{sensor}_max': high, f'{sensor}_range': high - low})
    for sensor in forest.CHANGE_SENSORS:
        columns[f'{sensor}_change'] = frame[sensor] - by_cycle(frame[sensor]).transform('first')
    table = pd.DataFrame(columns)[forest.CYCLE_FEATURES].reset_index(drop=True)
    if not np.isfinite(table.to_numpy(dtype=float)).all():
        raise ValueError('Running features contain non-finite values.')
    return table, row_frame.reset_index(drop=True), cycle_frame.reset_index(drop=True)


def fit_forest(train: pd.DataFrame, features: list[str], seed: int = forest.SEED) -> IsolationForest:
    settings = {**forest.FOREST_SETTINGS, 'n_estimators': N_ESTIMATORS}
    return IsolationForest(**settings, random_state=seed).fit(train[features].to_numpy(dtype=float))


def record_scores(model: IsolationForest, table: pd.DataFrame, features: list[str]) -> np.ndarray:
    return -model.score_samples(table[features].to_numpy(dtype=float))


def smooth(row_frame: pd.DataFrame, values: np.ndarray, minutes: int) -> np.ndarray:
    """Median over the trailing `minutes` of the same 20-second segment (as in the refined autoencoder)."""
    values = np.asarray(values, dtype=float)
    if minutes == 0:
        return values
    table = pd.DataFrame({'value': values, 'timestamp': row_frame['timestamp'].to_numpy(),
                          'segment_id': row_frame['segment_id'].to_numpy()})
    rolled = table.groupby('segment_id', sort=False).rolling(f'{minutes}min', on='timestamp')['value'].median()
    return rolled.reset_index(level=0, drop=True).sort_index().to_numpy()


def version_of(minutes: int) -> str:
    return '3' if minutes == 0 else '4'


def search_configs(frames: dict, windows: list[dict]) -> tuple[dict, pd.DataFrame]:
    """Event rule per configuration, then the configuration with the most failures flagged and the best F1."""
    reference = frames['validation'].reported_failure_reference
    masks = baseline.event_masks(frames['validation'].timestamp, windows)
    rows, kept = [], {}
    for gap in GAPS_SECONDS:
        running = {name: running_features(frame, gap) for name, frame in frames.items()}
        for set_name, features in FEATURE_SETS.items():
            model = fit_forest(running['train'][0], features)
            raw_train = record_scores(model, running['train'][0], features)
            raw_validation = record_scores(model, running['validation'][0], features)
            for minutes in WINDOWS_MINUTES:
                train = smooth(running['train'][1], raw_train, minutes)
                validation = smooth(running['validation'][1], raw_validation, minutes)
                threshold, table = baseline.select_threshold_events(validation, reference, masks, np.quantile(train, QUANTILES))
                table = table.rename(columns={'k': 'threshold'})
                table.insert(0, 'training_quantile', QUANTILES)
                chosen = table.loc[table.selected].iloc[0]
                f1_threshold, _ = baseline.select_threshold(validation, reference, candidates=list(np.quantile(train, QUANTILES)))
                kept[(gap, set_name, minutes)] = {'threshold_search': table}
                rows.append({'version': version_of(minutes), 'max_bridged_gap_seconds': gap, 'feature_set': set_name,
                           'features': len(features), 'window_minutes': minutes,
                           'threshold': threshold, 'training_quantile': float(chosen.training_quantile),
                           'precision': chosen.precision, 'recall': chosen.recall, 'f1': chosen.f1,
                           'average_precision_AP': baseline.point_metrics(reference, validation, threshold)['average_precision_AP'],
                           'events_detected': int(chosen.events_detected), 'events': len(masks),
                           'alert_episodes': iref.count_episodes(running['validation'][1], validation, threshold),
                           'f1_rule_threshold': f1_threshold,
                           'f1_rule_f1': baseline.point_metrics(reference, validation, f1_threshold)['f1']})
    table = pd.DataFrame(rows)
    order = ['events_detected', 'f1', 'precision', 'features', 'max_bridged_gap_seconds', 'window_minutes']
    best = table.sort_values(order, ascending=[False, False, False, True, True, True]).iloc[0]
    table['selected'] = (table.max_bridged_gap_seconds.eq(best.max_bridged_gap_seconds)
                         & table.feature_set.eq(best.feature_set) & table.window_minutes.eq(best.window_minutes))
    key = (int(best.max_bridged_gap_seconds), best.feature_set, int(best.window_minutes))
    return {'gap': key[0], 'feature_set': key[1], 'window': key[2], 'version': version_of(key[2]),
            'features': FEATURE_SETS[key[1]], 'threshold': float(best.threshold),
            'quantile': float(best.training_quantile), **kept[key]}, table


def earlier_versions_log(frames: dict, windows: list[dict]) -> pd.DataFrame:
    """Versions 1 and 2 re-scored on validation under both selection rules, for the development table."""
    reference = frames['validation'].reported_failure_reference
    masks = baseline.event_masks(frames['validation'].timestamp, windows)
    configs = [('1', 20, 'all 40', 100)] + [('2', gap, name, iref.N_ESTIMATORS) for gap in iref.GAPS_SECONDS for name in iref.FEATURE_SETS]
    rows = []
    for version, gap, set_name, trees in configs:
        recut = {name: iref.recut_cycles(frame, gap) for name, frame in frames.items()}
        cycles = {name: forest.build_cycles(cycle_frame) for name, (cycle_frame, _) in recut.items()}
        model = iref.fit_forest(cycles['train'], FEATURE_SETS[set_name], n_estimators=trees)
        train = iref.cycle_scores(model, cycles['train'], FEATURE_SETS[set_name])
        scored = cycles['validation'].assign(anomaly_score=iref.cycle_scores(model, cycles['validation'], FEATURE_SETS[set_name]))
        validation = iref.row_scores(recut['validation'][1], scored)
        candidates = list(np.quantile(train, forest.QUANTILES))
        for rule, (threshold, _) in [('record F1', baseline.select_threshold(validation, reference, candidates=candidates)),
                                     ('event', baseline.select_threshold_events(validation, reference, masks, candidates))]:
            metric = baseline.point_metrics(reference, validation, threshold)
            rows.append({'version': version, 'rule': rule, 'max_bridged_gap_seconds': gap, 'feature_set': set_name,
                         'n_estimators': trees, 'precision': metric['precision'], 'recall': metric['recall'], 'f1': metric['f1'],
                         'average_precision_AP': metric['average_precision_AP'],
                         'events_detected': sum(bool((validation[mask] > threshold).any()) for mask in masks),
                         'alert_episodes': iref.count_episodes(recut['validation'][1], validation, threshold)})
    return pd.DataFrame(rows)


def freeze_model(model: IsolationForest, config: dict, train_scores: np.ndarray, search: pd.DataFrame,
                 output_dir: Path) -> tuple[dict, dict]:
    params = {'model': f"Isolation Forest v{config['version']}", 'version': config['version'],
              'unit': 'Record; features summarise its cycle up to that record',
              'window_minutes': config['window'], 'candidate_windows_minutes': WINDOWS_MINUTES,
              'smoothing': 'Trailing median within each 20-second segment' if config['window'] else 'None',
              'max_bridged_gap_seconds': config['gap'], 'candidate_gaps_seconds': GAPS_SECONDS,
              'feature_set': config['feature_set'], 'features': config['features'],
              **forest.FOREST_SETTINGS, 'n_estimators': N_ESTIMATORS, 'random_state': forest.SEED,
              'training_records': len(train_scores), 'score': 'Negated score_samples; higher is more unusual',
              'threshold': config['threshold'], 'threshold_training_quantile': config['quantile'],
              'reference_quantile': forest.REFERENCE_QUANTILE,
              'reference_threshold': float(np.quantile(train_scores, forest.REFERENCE_QUANTILE)),
              'candidate_quantiles': QUANTILES, 'selection_split': 'validation',
              'selection_objective': 'Event rule: every validation failure flagged, then highest timestamp F1',
              'tie_break': 'Higher precision, then the larger threshold; across configurations fewer features, then the shorter gap',
              'frozen_before_test_load': True, 'frozen_at': datetime.now().astimezone().isoformat(),
              'train_end': '2020-04-17 23:59:59', 'validation_end': '2020-05-31 23:59:59',
              'score_timing': 'Known at the record itself; only readings up to that record are used', 'point_adjustment': False}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    settings_path, forest_path = output_dir / 'isolation_forest_running_model.json', output_dir / 'isolation_forest_running_model.pkl'
    settings_path.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding='utf-8')
    with forest_path.open('wb') as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    baseline.write_csv(search, output_dir / 'validation_configuration_search.csv')
    baseline.write_csv(config['threshold_search'], output_dir / 'validation_threshold_search.csv')
    return params, {'settings': baseline.sha256_file(settings_path), 'forest': baseline.sha256_file(forest_path)}


def evaluate_sets(row_frames: dict, scores: dict, params: dict, windows: list[dict],
                  output_dir: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions, episodes_all, metric_rows, burden_rows, events_all = {}, [], [], [], []
    for split in [name for name in baseline.SPLITS if name in row_frames]:
        rows = row_frames[split][baseline.CONTEXT_COLUMNS].copy()
        rows['anomaly_score'] = scores[split]
        rows['is_anomaly'] = rows['anomaly_score'].gt(params['threshold'])
        pred, episodes = baseline.build_alert_episodes(rows.assign(top_sensor=''))
        pred, episodes = pred.drop(columns='top_sensor'), episodes.drop(columns='top_sensor_at_peak')
        predictions[split] = pred
        episodes_all.append(episodes)
        baseline.write_csv(pred, Path(output_dir) / f'isolation_forest_running_{split}_predictions.csv.gz')
        for label, threshold, quantile, values in [
                (SELECTED, params['threshold'], params['threshold_training_quantile'], scores[split]),
                (REFERENCE, params['reference_threshold'], forest.REFERENCE_QUANTILE, scores[split]),
                ('Always normal', 1., None, np.zeros(len(pred)))]:
            row = baseline.point_metrics(pred.reported_failure_reference, values, threshold)
            metric_rows.append({'model': label, 'split': split, 'threshold': threshold if quantile else None,
                                'training_quantile': quantile, **row})
        inside = pred.reported_failure_reference.to_numpy(dtype=bool)
        recorded_dates = pred.loc[~inside, 'timestamp'].dt.normalize().nunique()
        outside_episodes = int(episodes['reference_observations'].eq(0).sum())
        burden_rows.append({
            'split': split, 'alert_episodes': len(episodes), 'alert_rows': int(pred.is_anomaly.sum()),
            'outside_reference_alert_rows': int((pred.is_anomaly & ~inside).sum()),
            'outside_reference_alert_episodes': outside_episodes,
            'calendar_dates_with_outside_reference_observations': int(recorded_dates),
            'outside_reference_episodes_per_observed_calendar_date': outside_episodes / recorded_dates if recorded_dates else None,
            'sustained_60_second_episodes': int(episodes.span_seconds.ge(60).sum()),
        })
        if split != 'train':
            events_all.append(baseline.event_summary(pred, windows))
    episodes = pd.concat(episodes_all, ignore_index=True)
    metrics, burden = pd.DataFrame(metric_rows), pd.DataFrame(burden_rows)
    events = pd.concat(events_all, ignore_index=True)
    for name, table in [('model_comparison_metrics', metrics), ('alert_episodes', episodes),
                        ('alert_burden', burden), ('failure_event_evaluation', events)]:
        baseline.write_csv(table, Path(output_dir) / f'{name}.csv')
    return predictions, metrics, episodes, burden, events


def seed_stability(running: dict, row_frames: dict, params: dict, windows: list[dict], seeds=forest.STABILITY_SEEDS) -> pd.DataFrame:
    """Refit the frozen configuration with other seeds; never used for selection."""
    features, rows = params['features'], []
    reference = row_frames['validation'].reported_failure_reference
    masks = {name: baseline.event_masks(row_frames[name].timestamp, windows) for name in ['validation', 'test']}
    for seed in [forest.SEED, *seeds]:
        model = fit_forest(running['train'], features, seed)
        scores = {name: smooth(row_frames[name], record_scores(model, running[name], features), params['window_minutes'])
                  for name in running}
        threshold, table = baseline.select_threshold_events(scores['validation'], reference, masks['validation'],
                                                            np.quantile(scores['train'], QUANTILES))
        row = {'seed': seed, 'primary_model': seed == forest.SEED}
        for name in ['validation', 'test']:
            metric = baseline.point_metrics(row_frames[name].reported_failure_reference, scores[name], threshold)
            row.update({f'{name}_{key}': metric[key] for key in ['precision', 'recall', 'f1', 'average_precision_AP']})
            row[f'{name}_events_detected'] = sum(bool((scores[name][mask] > threshold).any()) for mask in masks[name])
            row[f'{name}_events'] = len(masks[name])
        rows.append(row)
    return pd.DataFrame(rows)


def compare_models(results_dir: Path, output_dir: Path, version: str) -> pd.DataFrame:
    """One test-split row per model, read from each model's saved results; all use the same records."""
    results_dir = Path(results_dir)
    sources = [('Fixed Threshold (baseline)', results_dir, 'Fixed Threshold selected'),
               ('Isolation Forest v1 (initial)', results_dir / 'isolation_forest', 'Isolation Forest selected'),
               ('Isolation Forest v2 (refined)', results_dir / 'isolation_forest_refined', 'Isolation Forest selected'),
               (f'Isolation Forest v{version} (running cycle)', Path(output_dir), SELECTED),
               ('Denoising Autoencoder v1 (initial)', results_dir / 'denoising_autoencoder', 'Denoising Autoencoder selected'),
               ('Denoising Autoencoder v2 (refined)', results_dir / 'denoising_autoencoder_refined', 'Denoising Autoencoder refined')]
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
                     'first_alert_delay_minutes': '; '.join(f'{d:.0f}' if pd.notna(d) else 'missed' for d in events.first_alert_delay_minutes),
                     'alert_episodes_outside_failure_periods': int(burden.outside_reference_alert_episodes)})
    table = pd.DataFrame(rows)
    baseline.write_csv(table, Path(output_dir) / 'comparison_with_other_models.csv')
    return table


def make_figures(frames: dict, running: dict, predictions: dict, params: dict, search: pd.DataFrame,
                 metrics: pd.DataFrame, windows: list[dict], output_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    output_dir = Path(output_dir)
    paths = []
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    def save(fig, name):
        path = output_dir / name
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    threshold = params['threshold']
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout='constrained')
    position = np.arange(len(search))
    # Colour-blind-safe trio; markers repeat the identity without relying on colour.
    for metric, colour, marker in zip(['precision', 'recall', 'f1'], ['#2a78d6', '#eb6834', '#1baf7a'], ['o', 's', '^']):
        axes[0].plot(position, search[metric], color=colour, marker=marker, markersize=4, label=metric)
    axes[1].plot(position, search.events_detected, color='#326a9f', marker='o', markersize=4, label='Validation failures flagged')
    chosen = position[search.selected.to_numpy()][0]
    for ax in axes:
        ax.axvline(chosen, linestyle='--', color='black', label=f"Selected: percentile {params['threshold_training_quantile'] * 100:g}" if ax is axes[0] else None)
        ax.grid(alpha=.2)
        ax.legend()
    axes[0].set(ylabel='Proxy-label metric', ylim=(-.02, 1.02), title='Threshold chosen on validation data only (event rule)')
    axes[1].set(ylabel='Failures flagged', xlabel='Threshold as a percentile of training-record scores (candidates are not evenly spaced)')
    axes[1].set_yticks(range(int(search.events_detected.max()) + 1))
    axes[1].set_xticks(position, [f'{q * 100:g}' for q in search.training_quantile], rotation=60)
    save(fig, 'validation_threshold_selection.png')

    fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
    for split, colour in [('validation', '#326a9f'), ('test', '#b24b35')]:
        pred = predictions[split]
        p, r, _ = precision_recall_curve(pred.reported_failure_reference, pred.anomaly_score, drop_intermediate=True)
        ap = metrics.loc[metrics.model.eq(SELECTED) & metrics['split'].eq(split), 'average_precision_AP'].iloc[0]
        ax.step(r, p, where='post', color=colour, label=f'{split}: AP={ap:.4f}')
    ax.set(xlabel='Reference-point recall', ylabel='Reference-point precision', xlim=(0, 1), ylim=(0, 1.02),
           title='Precision-recall curves against reported-window references')
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, 'precision_recall_curves.png')

    test = predictions['test']
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout='constrained')
    hourly = test.set_index('timestamp').anomaly_score.resample('1h').max()
    axes[0].plot(hourly.index, hourly.values, linewidth=.8, color='#326a9f', label='Hourly maximum score (plot only)')
    axes[0].axhline(threshold, color='black', linestyle='--', label=f'Threshold {threshold:.3f}')
    daily = test.set_index('timestamp').is_anomaly.resample('1D').mean()
    axes[1].plot(daily.index, daily.values * 100, marker='.', color='#b24b35', label='Daily fraction of observed rows flagged')
    for window in windows:
        if pd.Timestamp(window['Start']) >= pd.Timestamp('2020-06-01'):
            for ax in axes:
                ax.axvspan(pd.Timestamp(window['Start']), pd.Timestamp(window['End']), alpha=.18, color='red')
    axes[0].set(ylabel='Running-cycle score', title='Held-out test timeline; red shading = reported failure periods')
    axes[1].set(ylabel='Observed rows flagged (%)', xlabel='Timestamp')
    for ax in axes:
        ax.legend(loc='upper right')
        ax.grid(alpha=.2)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    save(fig, 'test_score_timeline.png')

    for window in windows:
        start, end = pd.Timestamp(window['Start']), pd.Timestamp(window['End'])
        if start < pd.Timestamp('2020-06-01'):
            continue
        context = frames['test'].timestamp.between(start - pd.Timedelta(hours=2), end + pd.Timedelta(hours=2)).to_numpy()
        raw, pred = frames['test'].loc[context], test.loc[context]
        elapsed = running['test'].loc[context, 'duration_seconds'] / 60
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True, layout='constrained')
        for j, (_, segment) in enumerate(pred.groupby('segment_id', sort=False)):
            axes[0].plot(segment.timestamp, segment.anomaly_score, color='#326a9f', linewidth=.8)
            axes[1].plot(segment.timestamp, elapsed.loc[segment.index], color='#326a9f', linewidth=1.2,
                         label='Time since the cycle started' if j == 0 else None)
        flagged = pred.loc[pred.is_anomaly]
        axes[0].scatter(flagged.timestamp, flagged.anomaly_score, s=5, alpha=.5, color='#c14343', label='Alert observations')
        axes[0].axhline(threshold, color='black', linestyle='--', label=f'Threshold {threshold:.3f}')
        axes[0].set(ylabel='Running-cycle score', title=f"{window['Failure']} — held-out test; 2-hour context on each side")
        axes[1].set_ylabel('Cycle so far (min)')
        for ax in axes[:2]:
            ax.legend(loc='best')
        for ax, sensor in zip(axes[2:], ['TP3', 'Motor_current']):
            for j, (_, segment) in enumerate(raw.groupby('segment_id', sort=False)):
                ax.plot(segment.timestamp, segment[sensor], linewidth=.8, color='#326a9f', label=sensor if j == 0 else None)
            ax.set_ylabel(f"{sensor} ({'bar' if sensor == 'TP3' else 'A'})")
            ax.legend(loc='upper right')
        for ax in axes:
            ax.axvspan(start, end, alpha=.13, color='red')
            ax.grid(alpha=.2)
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%H:%M'))
        axes[-1].set_xlabel('Timestamp; lines are separated at recording gaps')
        save(fig, 'test_' + window['Failure'].lower().replace(' ', '_') + '.png')
    return paths


def verify_results(frames: dict, running: dict, row_frames: dict, scores: dict, predictions: dict, metrics: pd.DataFrame,
                   events: pd.DataFrame, hashes: dict, input_hashes: dict, data_dir: Path, metadata: dict,
                   output_dir: Path) -> pd.DataFrame:
    checks = []
    def check(name, passed, detail):
        checks.append({'Check': name, 'Passed': bool(passed), 'Detail': str(detail)})
    settings_path, forest_path = Path(output_dir) / 'isolation_forest_running_model.json', Path(output_dir) / 'isolation_forest_running_model.pkl'
    restored = json.loads(settings_path.read_text())
    with forest_path.open('rb') as f:
        model = pickle.load(f)
    features, gap = restored['features'], restored['max_bridged_gap_seconds']
    check('Frozen settings unchanged during test evaluation', baseline.sha256_file(settings_path) == hashes['settings'], hashes['settings'])
    check('Frozen forest unchanged during test evaluation', baseline.sha256_file(forest_path) == hashes['forest'], hashes['forest'])
    check('Model inputs are documented running features only', set(features) <= set(forest.CYCLE_FEATURES)
          and not set(features) & set(metadata['excluded_model_inputs']), f'{len(features)} features')
    check('Configuration and threshold chosen on validation only', restored['selection_split'] == 'validation'
          and restored['frozen_before_test_load'], f"gap {gap} s, {restored['feature_set']}, threshold {restored['threshold']:.4f}")
    check('Forest fitted on training records only', restored['training_records'] == len(frames['train']) == 562564
          and model.n_estimators == N_ESTIMATORS, restored['training_records'])
    manifest = {}
    for line in (Path(data_dir) / 'checksums.sha256').read_text().splitlines():
        digest, filename = line.split('  ', 1)
        manifest[filename] = digest
    for split in baseline.SPLITS:
        pred, source = predictions[split], frames[split]
        check(f'{split} row counts preserved', len(pred) == len(source) == len(running[split]), len(pred))
        half = len(source) // 2
        check(f'{split} running features use past readings only',
              running_features(source.iloc[:half], gap)[0].equals(running[split].iloc[:half]), 'First half computed alone gives the same features')
        inner = row_frames[split]['timestamp'].diff().dt.total_seconds().where(
            row_frames[split]['operating_cycle_id'].eq(row_frames[split]['operating_cycle_id'].shift()))
        check(f'{split} no cycle bridges a gap longer than {gap} s', not inner.gt(gap).any(), f'Longest bridged gap {inner.max():.0f} s')
        reloaded = pd.read_csv(Path(output_dir) / f'isolation_forest_running_{split}_predictions.csv.gz',
                               parse_dates=['timestamp'], float_precision='round_trip')
        same = list(reloaded.columns) == list(pred.columns) and len(reloaded) == len(pred)
        if same:
            same = all(np.array_equal(reloaded[column].to_numpy(), pred[column].to_numpy()) for column in pred)
        check(f'{split} saved predictions match all rows', same, f'All {len(pred.columns)} columns')
        raw = record_scores(model, running[split], features)
        check(f'{split} reloaded forest reproduces scores', np.array_equal(smooth(row_frames[split], raw, restored['window_minutes']), scores[split]), len(pred))
        check(f'{split} smoothing uses past readings only', np.array_equal(
            smooth(row_frames[split].iloc[:half], raw[:half], restored['window_minutes']), scores[split][:half]), 'First half smoothed alone gives the same scores')
        changed = source.copy()
        changed['reported_failure_reference'] = ~changed['reported_failure_reference']
        check(f'{split} features ignore reference labels', running_features(changed, gap)[0].equals(running[split]),
              'Reference flag inverted; running features unchanged')
        row = metrics.loc[metrics.model.eq(SELECTED) & metrics['split'].eq(split)].iloc[0]
        check(f'{split} confusion counts sum to rows', int(row.tn + row.fp + row.fn + row.tp) == len(pred), len(pred))
        check(f'{split} input file unchanged', baseline.sha256_file(Path(data_dir) / metadata['data_files'][split]) == input_hashes[split], input_hashes[split])
        check(f'{split} input matches verified preprocessing manifest', input_hashes[split] == manifest[metadata['data_files'][split]], 'SHA-256 matches prior exported data')
    check('Four reference events evaluated once', len(events) == 4 and events.failure.is_unique, len(events))
    check('Two held-out reference events evaluated', int(events['split'].eq('test').sum()) == 2, 'Failure 3 and Failure 4')
    check('Timestamp recall uses original point flags', not restored['point_adjustment'], 'No whole-window positive replacement')
    results = pd.DataFrame(checks)
    baseline.write_csv(results, Path(output_dir) / 'isolation_forest_running_verification.csv')
    if not results.Passed.all():
        raise AssertionError(results.loc[~results.Passed].to_string(index=False))
    return results


def run_running(data_dir: Path, output_dir: Path, results_dir: Path, validation_only: bool = False) -> dict:
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'metropt_baseline_matplotlib'))
    meta = json.loads((data_dir / 'preprocessing_metadata.json').read_text())
    windows = meta['failure_windows']
    input_hashes = {name: baseline.sha256_file(data_dir / meta['data_files'][name]) for name in baseline.SPLITS}
    frames = {name: baseline.read_split(data_dir, name, meta) for name in ['train', 'validation']}
    development = earlier_versions_log(frames, windows)
    config, search = search_configs(frames, windows)
    computed = {name: running_features(frame, config['gap']) for name, frame in frames.items()}
    running = {name: parts[0] for name, parts in computed.items()}
    row_frames = {name: parts[1] for name, parts in computed.items()}
    model = fit_forest(running['train'], config['features'])
    scores = {name: smooth(row_frames[name], record_scores(model, table, config['features']), config['window'])
              for name, table in running.items()}
    params, hashes = freeze_model(model, config, scores['train'], search, output_dir)
    order = ['events_detected', 'f1', 'precision', 'features', 'max_bridged_gap_seconds', 'window_minutes']
    best_rows = [search.loc[search.version.eq(v)].sort_values(order, ascending=[False, False, False, True, True, True]).iloc[0]
                 for v in ['3', '4']]
    development = pd.concat([development, pd.DataFrame([{
        'version': row.version, 'rule': 'event', 'max_bridged_gap_seconds': row.max_bridged_gap_seconds,
        'feature_set': row.feature_set, 'n_estimators': N_ESTIMATORS, 'window_minutes': row.window_minutes,
        **{key: row[key] for key in ['precision', 'recall', 'f1', 'average_precision_AP', 'events_detected', 'alert_episodes']}}
        for row in best_rows])], ignore_index=True)
    baseline.write_csv(development, output_dir / 'validation_development_log.csv')
    print(search.round(4).to_string(index=False), flush=True)
    print(development.round(4).to_string(index=False), flush=True)
    print(f"Frozen v{config['version']}: gaps up to {config['gap']} s bridged, {config['feature_set']} features, "
          f"{config['window']}-min median, threshold={config['threshold']:.4f} "
          f"(training-record scores, percentile {config['quantile'] * 100:g}).", flush=True)
    if validation_only:
        print('Stopped before the held-out test split was read.', flush=True)
        return {'version': config['version'], 'gap_seconds': config['gap'], 'feature_set': config['feature_set'],
                'window_minutes': config['window'], 'test_evaluated': False}
    print('Loading held-out test now.', flush=True)
    frames['test'] = baseline.read_split(data_dir, 'test', meta)
    running['test'], row_frames['test'], _ = running_features(frames['test'], config['gap'])
    scores['test'] = smooth(row_frames['test'], record_scores(model, running['test'], config['features']), config['window'])
    predictions, metrics, episodes, burden, events = evaluate_sets(row_frames, scores, params, windows, output_dir)
    stability = seed_stability(running, row_frames, params, windows)
    baseline.write_csv(stability, output_dir / 'seed_stability.csv')
    comparison = compare_models(results_dir, output_dir, config['version'])
    figures = make_figures(frames, running, predictions, params, config['threshold_search'], metrics, windows, output_dir)
    checks = verify_results(frames, running, row_frames, scores, predictions, metrics, events, hashes, input_hashes, data_dir, meta, output_dir)
    summary = {'version': config['version'], 'gap_seconds': config['gap'], 'feature_set': config['feature_set'],
               'window_minutes': config['window'], 'threshold': config['threshold'],
               'threshold_training_quantile': config['quantile'], 'test_evaluated': True,
               'input_sha256': input_hashes, 'model_sha256_before_test': hashes, 'checks_passed': int(checks.Passed.sum()),
               'label_policy': 'Reported-window proxy labels; neither confirmed normal nor complete anomaly labels',
               'score_timing': params['score_timing'],
               'episode_ids': 'Local to each split; join using split and alert_episode_id',
               'models_compared': comparison.model.tolist(),
               'versions': {'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__, 'scikit_learn': sklearn.__version__},
               'figures': [p.name for p in figures]}
    (output_dir / 'isolation_forest_running_metadata.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(comparison.round(4).to_string(index=False), flush=True)
    return summary


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=root / 'data/processed')
    parser.add_argument('--output-dir', type=Path, default=root / 'results/latest/isolation_forest_running')
    parser.add_argument('--results-dir', type=Path, default=root / 'results/latest')
    parser.add_argument('--validation-only', action='store_true', help='Stop before the held-out test split is read.')
    args = parser.parse_args()
    run_running(args.data_dir, args.output_dir, args.results_dir, args.validation_only)

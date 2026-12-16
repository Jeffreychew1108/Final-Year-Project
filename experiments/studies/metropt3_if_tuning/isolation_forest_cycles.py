"""Isolation Forest on operating-cycle features for the supplied MetroPT-3 FYP.

Training-cycle fit only; validation-selected score threshold; held-out test scoring.
Each cycle's score is copied to its timestamps so metrics use the same rows as the
Fixed Threshold baseline. Reference-window metrics are proxy-label metrics.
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

SENSORS = baseline.FEATURES
STATISTICS = ['mean', 'std', 'min', 'max', 'range']
CHANGE_SENSORS = ['TP3', 'Reservoirs', 'Oil_temperature']
CYCLE_FEATURES = (['duration_seconds', 'load_fraction']
                  + [f'{sensor}_{stat}' for sensor in SENSORS for stat in STATISTICS]
                  + [f'{sensor}_change' for sensor in CHANGE_SENSORS])
# Liu, Ting & Zhou (2008) defaults: 100 trees, 256 cycles per tree. Not tuned.
FOREST_SETTINGS = {'n_estimators': 100, 'max_samples': 256, 'max_features': 1.0, 'bootstrap': False}
SEED = 42
QUANTILES = [round(float(q), 3) for q in np.arange(.80, .9951, .005)] + [.999]
REFERENCE_QUANTILE = .99
STABILITY_SEEDS = list(range(10))
SELECTED, REFERENCE = 'Isolation Forest selected', f'Isolation Forest train {REFERENCE_QUANTILE:.0%}'


def build_cycles(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per operating cycle inside the caller's split, in raw sensor units."""
    missing = [name for name in baseline.CONTEXT_COLUMNS + SENSORS if name not in frame]
    if missing or frame.empty:
        raise ValueError(f'Empty frame or missing columns: {missing}')
    if frame['split'].nunique() != 1:
        raise ValueError('Build cycles one split at a time; a cycle is never aggregated across splits.')
    grouped = frame.groupby('operating_cycle_id', sort=True)
    cycles = grouped.agg(split=('split', 'first'), segment_id=('segment_id', 'first'),
                         start=('timestamp', 'min'), end=('timestamp', 'max'),
                         observations=('timestamp', 'size'),
                         reference_observations=('reported_failure_reference', 'sum'),
                         comp_mean=('COMP', 'mean'))
    # Cut short by a recording gap or a split boundary: kept and scored, but flagged.
    segments = frame.groupby('segment_id')['timestamp'].agg(['min', 'max'])
    cycles['incomplete'] = (cycles['start'].eq(cycles['segment_id'].map(segments['min']))
                            | cycles['end'].eq(cycles['segment_id'].map(segments['max'])))
    cycles['duration_seconds'] = (cycles['end'] - cycles['start']).dt.total_seconds()
    # COMP = 0 while the intake valve is open, i.e. the compressor is working under load.
    cycles['load_fraction'] = 1 - cycles.pop('comp_mean')
    sensors = grouped[SENSORS]
    tables = {'mean': sensors.mean(), 'std': sensors.std(ddof=0), 'min': sensors.min(), 'max': sensors.max()}
    tables['range'] = tables['max'] - tables['min']
    change = sensors.last() - sensors.first()
    values = {f'{sensor}_{stat}': tables[stat][sensor] for sensor in SENSORS for stat in STATISTICS}
    values.update({f'{sensor}_change': change[sensor] for sensor in CHANGE_SENSORS})
    cycles = cycles.join(pd.DataFrame(values))
    if not np.isfinite(cycles[CYCLE_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError('Cycle features contain non-finite values.')
    return cycles.reset_index()


def fit_forest(train_cycles: pd.DataFrame, seed: int = SEED) -> IsolationForest:
    """Fit on every cycle of the caller's training frame, with no labels."""
    if train_cycles.empty:
        raise ValueError('The training frame contains no cycles.')
    return IsolationForest(**FOREST_SETTINGS, random_state=seed).fit(train_cycles[CYCLE_FEATURES].to_numpy(dtype=float))


def cycle_scores(model: IsolationForest, cycles: pd.DataFrame) -> np.ndarray:
    """Negated scikit-learn score, so that higher means more unusual."""
    return -model.score_samples(cycles[CYCLE_FEATURES].to_numpy(dtype=float))


def fit_feature_reference(train_cycles: pd.DataFrame) -> dict:
    """Central 98% range of each feature over training cycles, used only to list what is unusual."""
    values = train_cycles[CYCLE_FEATURES]
    return {'lower': values.quantile(.01).tolist(), 'upper': values.quantile(.99).tolist()}


def score_cycles(cycles: pd.DataFrame, model: IsolationForest, reference: dict) -> pd.DataFrame:
    cycles = cycles.copy()
    cycles['anomaly_score'] = cycle_scores(model, cycles)
    values = cycles[CYCLE_FEATURES].to_numpy(dtype=float)
    outside = (values < np.asarray(reference['lower'])) | (values > np.asarray(reference['upper']))
    # Context for investigation, not a model input and not a fault diagnosis.
    cycles['unusual_feature_count'] = outside.sum(axis=1)
    cycles['unusual_features'] = [';'.join(np.asarray(CYCLE_FEATURES)[row]) for row in outside]
    return cycles


def row_positions(frame: pd.DataFrame, cycles: pd.DataFrame) -> np.ndarray:
    position = pd.Index(cycles['operating_cycle_id']).get_indexer(frame['operating_cycle_id'])
    if (position < 0).any():
        raise ValueError('Some observations have no scored cycle.')
    return position


def to_rows(frame: pd.DataFrame, cycles: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Copy each cycle's score to its observations. The score only exists once the cycle has ended."""
    position = row_positions(frame, cycles)
    rows = frame[baseline.CONTEXT_COLUMNS].copy().reset_index(drop=True)
    rows['anomaly_score'] = cycles['anomaly_score'].to_numpy()[position]
    rows['is_anomaly'] = rows['anomaly_score'].gt(float(threshold))
    rows['score_available_at'] = cycles['end'].to_numpy()[position]
    return rows


def select_threshold(train_cycle_scores, validation_scores, validation_reference,
                     quantiles=QUANTILES) -> tuple[float, float, pd.DataFrame]:
    """Apply the baseline's validation rule to quantiles of the training-cycle scores."""
    candidates = np.quantile(np.asarray(train_cycle_scores, dtype=float), quantiles)
    threshold, table = baseline.select_threshold(validation_scores, validation_reference,
                                                 candidates=[float(c) for c in candidates])
    table = table.rename(columns={'k': 'threshold'})
    table.insert(0, 'training_quantile', quantiles)
    return threshold, float(table.loc[table.selected, 'training_quantile'].iloc[0]), table


def freeze_model(model: IsolationForest, reference: dict, threshold: float, quantile: float,
                 train_cycles: pd.DataFrame, search: pd.DataFrame, output_dir: Path) -> tuple[dict, dict]:
    params = {'model': 'Isolation Forest', 'unit': 'Operating cycle inside one split',
              'features': CYCLE_FEATURES, **FOREST_SETTINGS, 'random_state': SEED,
              'training_cycles': len(train_cycles), 'score': 'Negated score_samples; higher is more unusual',
              'threshold': float(threshold), 'threshold_training_quantile': quantile,
              'reference_quantile': REFERENCE_QUANTILE,
              'reference_threshold': float(np.quantile(train_cycles['anomaly_score'], REFERENCE_QUANTILE)),
              'rule': 'cycle anomaly score > threshold, copied to every observation of the cycle',
              'candidate_quantiles': QUANTILES, 'selection_split': 'validation',
              'selection_objective': 'Timestamp F1 against reference-window proxy labels',
              'tie_break': 'Higher precision, then larger threshold', 'feature_reference': reference,
              'frozen_before_test_load': True, 'frozen_at': datetime.now().astimezone().isoformat(),
              'train_end': '2020-04-17 23:59:59', 'validation_end': '2020-05-31 23:59:59',
              'score_resolution': 'Cycle; known only when the cycle ends', 'point_adjustment': False}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    settings_path, forest_path = output_dir / 'isolation_forest_model.json', output_dir / 'isolation_forest_model.pkl'
    settings_path.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding='utf-8')
    with forest_path.open('wb') as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    baseline.write_csv(search, output_dir / 'validation_threshold_search.csv')
    return params, {'settings': baseline.sha256_file(settings_path), 'forest': baseline.sha256_file(forest_path)}


def add_score_timing(events: pd.DataFrame, cycles: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Report when an alert could first have been raised, which is the end of a flagged cycle."""
    flagged = cycles.loc[cycles['anomaly_score'].gt(threshold)]
    rows = []
    for event in events.itertuples():
        hit = flagged.loc[flagged['start'].le(event.end) & flagged['end'].ge(event.start)]
        available = hit['end'].min() if len(hit) else pd.NaT
        rows.append({'flagged_cycles_overlapping_window': len(hit), 'first_score_available_at': available,
                     'score_available_delay_minutes': float((available - event.start).total_seconds() / 60) if len(hit) else None,
                     'score_available_before_window_end': bool(len(hit) and available <= event.end)})
    return pd.concat([events, pd.DataFrame(rows, index=events.index)], axis=1)


def evaluate_sets(frames: dict[str, pd.DataFrame], cycles: dict[str, pd.DataFrame], params: dict,
                  windows: list[dict], output_dir: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions, episodes_all, metric_rows, burden_rows, events_all = {}, [], [], [], []
    for split in [name for name in baseline.SPLITS if name in frames]:
        rows = to_rows(frames[split], cycles[split], params['threshold'])
        # The baseline helper reports a label at each episode's peak; here that label is the peak cycle.
        pred, episodes = baseline.build_alert_episodes(rows.assign(top_sensor=rows['operating_cycle_id']))
        pred = pred.drop(columns='top_sensor')
        episodes = episodes.rename(columns={'top_sensor_at_peak': 'peak_cycle_id'})
        predictions[split] = pred
        episodes_all.append(episodes)
        baseline.write_csv(pred, Path(output_dir) / f'isolation_forest_{split}_predictions.csv.gz')
        baseline.write_csv(cycles[split], Path(output_dir) / f'isolation_forest_{split}_cycles.csv')
        scores = pred.anomaly_score.to_numpy()
        for label, threshold, quantile, values in [
                (SELECTED, params['threshold'], params['threshold_training_quantile'], scores),
                (REFERENCE, params['reference_threshold'], REFERENCE_QUANTILE, scores),
                ('Always normal', 1., None, np.zeros(len(pred)))]:
            row = baseline.point_metrics(pred.reported_failure_reference, values, threshold)
            metric_rows.append({'model': label, 'split': split, 'threshold': threshold if quantile else None,
                                'training_quantile': quantile, **row})
        flagged = cycles[split].loc[cycles[split]['anomaly_score'].gt(params['threshold'])]
        outside = ~pred.reported_failure_reference
        recorded_dates = pred.loc[outside, 'timestamp'].dt.normalize().nunique()
        outside_episodes = int(episodes['reference_observations'].eq(0).sum())
        burden_rows.append({
            'split': split, 'alert_episodes': len(episodes), 'alert_rows': int(pred.is_anomaly.sum()),
            'outside_reference_alert_rows': int((pred.is_anomaly & outside).sum()),
            'outside_reference_alert_episodes': outside_episodes,
            'calendar_dates_with_outside_reference_observations': int(recorded_dates),
            'outside_reference_episodes_per_observed_calendar_date': outside_episodes / recorded_dates if recorded_dates else None,
            'sustained_60_second_episodes': int(episodes.span_seconds.ge(60).sum()),
            'cycles': len(cycles[split]), 'flagged_cycles': len(flagged),
            'flagged_cycles_outside_reference': int(flagged['reference_observations'].eq(0).sum()),
            'flagged_incomplete_cycles': int(flagged['incomplete'].sum()),
        })
        if split != 'train':
            events_all.append(add_score_timing(baseline.event_summary(pred, windows), cycles[split], params['threshold']))
    episodes = pd.concat(episodes_all, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    burden = pd.DataFrame(burden_rows)
    events = pd.concat(events_all, ignore_index=True)
    for name, table in [('model_comparison_metrics', metrics), ('alert_episodes', episodes),
                        ('alert_burden', burden), ('failure_event_evaluation', events)]:
        baseline.write_csv(table, Path(output_dir) / f'{name}.csv')
    return predictions, metrics, episodes, burden, events


def seed_stability(frames: dict[str, pd.DataFrame], cycles: dict[str, pd.DataFrame],
                   windows: list[dict], seeds=STABILITY_SEEDS) -> pd.DataFrame:
    """Repeat the frozen procedure with other seeds to show run-to-run spread; never used for selection."""
    evaluated = [name for name in ['validation', 'test'] if name in frames]
    position = {name: row_positions(frames[name], cycles[name]) for name in evaluated}
    rows = []
    for seed in [SEED, *seeds]:
        model = fit_forest(cycles['train'], seed)
        scores = {name: cycle_scores(model, cycles[name]) for name in evaluated}
        threshold, quantile, _ = select_threshold(cycle_scores(model, cycles['train']),
                                                  scores['validation'][position['validation']],
                                                  frames['validation'].reported_failure_reference)
        row = {'seed': seed, 'primary_model': seed == SEED, 'threshold_training_quantile': quantile}
        for name in evaluated:
            values = scores[name][position[name]]
            metric = baseline.point_metrics(frames[name].reported_failure_reference, values, threshold)
            row.update({f'{name}_{key}': metric[key] for key in ['precision', 'recall', 'f1', 'average_precision_AP']})
            inside = [frames[name].timestamp.between(w['Start'], w['End'], inclusive='both').to_numpy() for w in windows]
            inside = [mask for mask in inside if mask.any()]
            row[f'{name}_events_detected'] = sum(bool((values[mask] > threshold).any()) for mask in inside)
            row[f'{name}_events'] = len(inside)
        rows.append(row)
    return pd.DataFrame(rows)


def compare_with_baseline(metrics: pd.DataFrame, baseline_metrics: Path, output_dir: Path) -> pd.DataFrame | None:
    """Put the saved Fixed Threshold rows beside this model; both use the same observations."""
    if not Path(baseline_metrics).is_file():
        return None
    saved = pd.read_csv(baseline_metrics)
    saved = saved.loc[saved.model.eq('Fixed Threshold selected')].rename(columns={'k': 'threshold'})
    table = pd.concat([saved, metrics.loc[metrics.model.eq(SELECTED)]], ignore_index=True)
    table = table.loc[table['split'].ne('train'), ['model', 'split', 'observations', 'reference_positive_rows', 'alert_rows',
                                                   'tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'accuracy',
                                                   'average_precision_AP', 'outside_reference_alert_rate']]
    table = table.sort_values('split', ascending=False, kind='stable').reset_index(drop=True)
    baseline.write_csv(table, Path(output_dir) / 'comparison_with_fixed_threshold.csv')
    return table


def make_figures(frames: dict, predictions: dict, cycles: dict, params: dict, search: pd.DataFrame,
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
    quantile, threshold = params['threshold_training_quantile'], params['threshold']
    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    # Colour-blind-safe trio; markers repeat the identity without relying on colour.
    for metric, colour, marker in zip(['precision', 'recall', 'f1'], ['#2a78d6', '#eb6834', '#1baf7a'], ['o', 's', '^']):
        ax.plot(search.training_quantile * 100, search[metric], color=colour, marker=marker, markersize=4, label=metric)
    ax.axvline(quantile * 100, linestyle='--', color='black', label=f'Selected: {quantile * 100:g}th percentile')
    ax.set(xlabel='Threshold as a percentile of training-cycle scores', ylabel='Proxy-label metric', ylim=(-.02, 1.02),
           title='Threshold selection on validation data only')
    ax.legend()
    ax.grid(alpha=.2)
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
    axes[0].plot(hourly.index, hourly.values, linewidth=.8, color='#326a9f', label='Hourly maximum cycle score (plot only)')
    axes[0].axhline(threshold, color='black', linestyle='--', label=f'Threshold {threshold:.3f}')
    daily = test.set_index('timestamp').is_anomaly.resample('1D').mean()
    axes[1].plot(daily.index, daily.values * 100, marker='.', color='#b24b35', label='Daily fraction of observed rows flagged')
    for window in windows:
        if pd.Timestamp(window['Start']) >= pd.Timestamp('2020-06-01'):
            for ax in axes:
                ax.axvspan(pd.Timestamp(window['Start']), pd.Timestamp(window['End']), alpha=.18, color='red')
    axes[0].set(ylabel='Isolation Forest score', title='Held-out test timeline; red shading = reported failure periods')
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
        low, high = start - pd.Timedelta(hours=2), end + pd.Timedelta(hours=2)
        context = frames['test'].timestamp.between(low, high)
        raw = frames['test'].loc[context]
        pred = test.loc[context.to_numpy()]
        shown = cycles['test'].loc[cycles['test']['start'].le(high) & cycles['test']['end'].ge(low)]
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True, layout='constrained')
        for _, segment in pred.groupby('segment_id', sort=False):
            axes[0].plot(segment.timestamp, segment.anomaly_score, color='#326a9f', linewidth=.8)
        flagged = pred.loc[pred.is_anomaly]
        axes[0].scatter(flagged.timestamp, flagged.anomaly_score, s=5, alpha=.5, color='#c14343', label='Alert observations')
        axes[0].axhline(threshold, color='black', linestyle='--', label=f'Threshold {threshold:.3f}')
        axes[0].set(ylabel='Cycle score', title=f"{window['Failure']} — held-out test; 2-hour context on each side")
        axes[0].legend(loc='best')
        axes[1].hlines(shown['duration_seconds'] / 60, shown['start'].clip(lower=low), shown['end'].clip(upper=high),
                       color='#326a9f', linewidth=2, label='Cycle duration (each bar spans one cycle)')
        axes[1].set_ylabel('Cycle duration (min)')
        axes[1].legend(loc='upper right')
        for ax, sensor in zip(axes[2:], ['TP3', 'Motor_current']):
            for j, (_, segment) in enumerate(raw.groupby('segment_id', sort=False)):
                ax.plot(segment.timestamp, segment[sensor], linewidth=.8, color='#326a9f', label=sensor if j == 0 else None)
            ax.set_ylabel(f"{sensor} ({'bar' if sensor == 'TP3' else 'A'})")
            ax.legend(loc='upper right')
        for ax in axes:
            ax.axvspan(start, end, alpha=.13, color='red')
            ax.grid(alpha=.2)
        axes[-1].set_xlim(low, high)
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%H:%M'))
        axes[-1].set_xlabel('Timestamp; lines are separated at recording gaps')
        save(fig, 'test_' + window['Failure'].lower().replace(' ', '_') + '.png')
    return paths


def verify_results(frames: dict, cycles: dict, predictions: dict, metrics: pd.DataFrame, events: pd.DataFrame,
                   hashes: dict, input_hashes: dict, data_dir: Path, metadata: dict, output_dir: Path) -> pd.DataFrame:
    checks = []
    def check(name, passed, detail):
        checks.append({'Check': name, 'Passed': bool(passed), 'Detail': str(detail)})
    settings_path, forest_path = Path(output_dir) / 'isolation_forest_model.json', Path(output_dir) / 'isolation_forest_model.pkl'
    restored = json.loads(settings_path.read_text())
    with forest_path.open('rb') as f:
        model = pickle.load(f)
    check('Frozen settings unchanged during test evaluation', baseline.sha256_file(settings_path) == hashes['settings'], hashes['settings'])
    check('Frozen forest unchanged during test evaluation', baseline.sha256_file(forest_path) == hashes['forest'], hashes['forest'])
    check('Only documented cycle features are model inputs', restored['features'] == CYCLE_FEATURES
          and not set(CYCLE_FEATURES) & set(metadata['excluded_model_inputs']), f'{len(CYCLE_FEATURES)} features')
    check('Threshold selected using validation only', restored['selection_split'] == 'validation' and restored['frozen_before_test_load'], restored['threshold'])
    check('Forest fitted on training cycles only', restored['training_cycles'] == len(cycles['train'])
          and cycles['train']['split'].eq('train').all(), restored['training_cycles'])
    crossing = len(metadata['cycles_crossing_split_boundaries'])
    total = sum(len(table) for table in cycles.values())
    check('No cycle aggregated across splits', total == metadata['counts']['operating_cycles'] + crossing,
          f'{total} split-local cycles; {crossing} source cycle(s) cut at a split boundary')
    manifest = {}
    for line in (Path(data_dir) / 'checksums.sha256').read_text().splitlines():
        digest, filename = line.split('  ', 1)
        manifest[filename] = digest
    for split in baseline.SPLITS:
        pred, source, table = predictions[split], frames[split], cycles[split]
        check(f'{split} row counts preserved', len(pred) == len(source) == int(table['observations'].sum()), len(pred))
        reloaded = pd.read_csv(Path(output_dir) / f'isolation_forest_{split}_predictions.csv.gz',
                               parse_dates=['timestamp', 'score_available_at'], float_precision='round_trip')
        same = list(reloaded.columns) == list(pred.columns) and len(reloaded) == len(pred)
        if same:
            same = all(np.array_equal(reloaded[column].to_numpy(), pred[column].to_numpy()) for column in pred)
        check(f'{split} saved predictions match all rows', same, f'All {len(pred.columns)} columns')
        check(f'{split} reloaded forest reproduces cycle scores', np.array_equal(cycle_scores(model, table), table['anomaly_score'].to_numpy()), len(table))
        changed_reference = source.copy()
        changed_reference['reported_failure_reference'] = ~changed_reference['reported_failure_reference']
        check(f'{split} features ignore reference labels', build_cycles(changed_reference)[CYCLE_FEATURES].equals(table[CYCLE_FEATURES]),
              'Reference flag inverted; cycle features unchanged')
        row = metrics.loc[metrics.model.eq(SELECTED) & metrics['split'].eq(split)].iloc[0]
        check(f'{split} confusion counts sum to rows', int(row.tn + row.fp + row.fn + row.tp) == len(pred), len(pred))
        check(f'{split} input file unchanged', baseline.sha256_file(Path(data_dir) / metadata['data_files'][split]) == input_hashes[split], input_hashes[split])
        check(f'{split} input matches verified preprocessing manifest', input_hashes[split] == manifest[metadata['data_files'][split]], 'SHA-256 matches prior exported data')
    check('Four reference events evaluated once', len(events) == 4 and events.failure.is_unique, len(events))
    check('Two held-out reference events evaluated', int(events['split'].eq('test').sum()) == 2, 'Failure 3 and Failure 4')
    check('Timestamp recall uses cycle flags only', not restored['point_adjustment'], 'No whole-window positive replacement')
    results = pd.DataFrame(checks)
    baseline.write_csv(results, Path(output_dir) / 'isolation_forest_verification.csv')
    if not results.Passed.all():
        raise AssertionError(results.loc[~results.Passed].to_string(index=False))
    return results


def run_isolation_forest(data_dir: Path, output_dir: Path, baseline_metrics: Path, validation_only: bool = False) -> dict:
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'metropt_baseline_matplotlib'))
    meta = json.loads((data_dir / 'preprocessing_metadata.json').read_text())
    input_hashes = {name: baseline.sha256_file(data_dir / meta['data_files'][name]) for name in baseline.SPLITS}
    frames = {name: baseline.read_split(data_dir, name, meta) for name in ['train', 'validation']}
    cycles = {name: build_cycles(frame) for name, frame in frames.items()}
    model, reference = fit_forest(cycles['train']), fit_feature_reference(cycles['train'])
    cycles = {name: score_cycles(table, model, reference) for name, table in cycles.items()}
    validation_scores = cycles['validation']['anomaly_score'].to_numpy()[row_positions(frames['validation'], cycles['validation'])]
    threshold, quantile, search = select_threshold(cycles['train']['anomaly_score'], validation_scores,
                                                   frames['validation'].reported_failure_reference)
    params, hashes = freeze_model(model, reference, threshold, quantile, cycles['train'], search, output_dir)
    print(f'Frozen validation-selected threshold={threshold:.4f} ({quantile * 100:g}th percentile of training cycles).', flush=True)
    shown = ['model', 'split', 'precision', 'recall', 'f1', 'accuracy', 'average_precision_AP']
    if validation_only:
        _, metrics, _, _, events = evaluate_sets(frames, cycles, params, meta['failure_windows'], output_dir)
        print(metrics.loc[metrics['split'].eq('validation'), shown].to_string(index=False), flush=True)
        print('Stopped before the held-out test split was read.', flush=True)
        return {'threshold': threshold, 'threshold_training_quantile': quantile, 'test_evaluated': False}
    print('Loading held-out test now.', flush=True)
    frames['test'] = baseline.read_split(data_dir, 'test', meta)
    cycles['test'] = score_cycles(build_cycles(frames['test']), model, reference)
    predictions, metrics, episodes, burden, events = evaluate_sets(frames, cycles, params, meta['failure_windows'], output_dir)
    stability = seed_stability(frames, cycles, meta['failure_windows'])
    baseline.write_csv(stability, output_dir / 'seed_stability.csv')
    comparison = compare_with_baseline(metrics, baseline_metrics, output_dir)
    figures = make_figures(frames, predictions, cycles, params, search, metrics, meta['failure_windows'], output_dir)
    checks = verify_results(frames, cycles, predictions, metrics, events, hashes, input_hashes, data_dir, meta, output_dir)
    summary = {'threshold': threshold, 'threshold_training_quantile': quantile, 'test_evaluated': True,
               'input_directory': str(data_dir.resolve()), 'input_sha256': input_hashes,
               'model_sha256_before_test': hashes, 'checks_passed': int(checks.Passed.sum()),
               'label_policy': 'Reported-window proxy labels; neither confirmed normal nor complete anomaly labels',
               'score_timing': 'A cycle is scored when it ends; first_alert_in_window is retrospective, score_available columns are not',
               'episode_ids': 'Local to each split; join using split and alert_episode_id',
               'baseline_metrics_compared': str(Path(baseline_metrics).resolve()) if comparison is not None else None,
               'versions': {'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__, 'scikit_learn': sklearn.__version__},
               'figures': [p.name for p in figures]}
    (output_dir / 'isolation_forest_metadata.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(metrics.loc[metrics['split'].eq('test'), shown].to_string(index=False), flush=True)
    return summary


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=root / 'data/processed')
    parser.add_argument('--output-dir', type=Path, default=root / 'results/latest/isolation_forest')
    parser.add_argument('--baseline-metrics', type=Path, default=root / 'results/latest/model_comparison_metrics.csv')
    parser.add_argument('--validation-only', action='store_true', help='Stop before the held-out test split is read.')
    args = parser.parse_args()
    run_isolation_forest(args.data_dir, args.output_dir, args.baseline_metrics, args.validation_only)

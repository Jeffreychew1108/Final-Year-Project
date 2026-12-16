"""Statistical Fixed Threshold baseline for the supplied MetroPT-3 FYP.

Training-only per-sensor mean/std; validation-selected k; held-out test scoring.
Reference-window metrics are proxy-label metrics, not verified fault accuracy.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, auc, precision_recall_curve
from sklearn.preprocessing import StandardScaler

FEATURES = ['TP2', 'TP3', 'H1', 'DV_pressure', 'Reservoirs', 'Oil_temperature', 'Motor_current']
CONTEXT_COLUMNS = ['timestamp', 'split', 'segment_id', 'operating_cycle_id', 'COMP', 'reported_failure_reference']
SPLITS = ['train', 'validation', 'test']
CANDIDATES = [float(k) for k in np.arange(1.5, 8.01, .25)] + [10., 12.]


def fit_baseline(train: pd.DataFrame) -> dict:
    """Fit the analogue channels of the caller's training frame, with no labels."""
    missing = [name for name in FEATURES if name not in train]
    if missing or train.empty:
        raise ValueError(f'Empty training frame or missing sensors: {missing}')
    if not np.isfinite(train[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError('Training sensors contain non-finite values.')
    scaler = StandardScaler().fit(train[FEATURES])
    return {'features': FEATURES.copy(), 'mean': scaler.mean_.tolist(),
            'variance': scaler.var_.tolist(), 'scale': scaler.scale_.tolist(),
            'training_rows': len(train), 'k': 3., 'rule': 'max(abs((x - train_mean) / train_std)) > k',
            'threshold_type': 'Statistical limits; not manufacturer safety limits'}


def score_frame(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    features = params['features']
    missing = [name for name in features if name not in frame]
    if missing:
        raise ValueError(f'Missing model inputs: {missing}')
    values = frame[features].to_numpy(dtype=float)
    scale = np.asarray(params['scale'], dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Scoring requires finite readings and positive scales.')
    deviations = np.abs((values - np.asarray(params['mean'], dtype=float)) / scale)
    result = frame[[name for name in CONTEXT_COLUMNS if name in frame]].copy().reset_index(drop=True)
    result['anomaly_score'] = deviations.max(axis=1)
    result['is_anomaly'] = result['anomaly_score'].gt(float(params['k']))
    result['violating_sensor_count'] = (deviations > float(params['k'])).sum(axis=1).astype('int8')
    result['top_sensor'] = np.asarray(features)[deviations.argmax(axis=1)]
    return result


def point_metrics(reference, scores, k: float) -> dict:
    y = np.asarray(reference, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    if len(y) != len(scores) or len(y) == 0 or not np.isfinite(scores).all():
        raise ValueError('Scores and references must have equal non-zero lengths and finite scores.')
    predicted = scores > k
    tp, fp = int((predicted & y).sum()), int((predicted & ~y).sum())
    fn, tn = int((~predicted & y).sum()), int((~predicted & ~y).sum())
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.
    ap = trapezoidal = None
    if y.any() and (~y).any():
        ap = float(average_precision_score(y, scores))
        p, r, _ = precision_recall_curve(y, scores)
        trapezoidal = float(auc(r, p))
    return {'observations': len(y), 'reference_positive_rows': int(y.sum()),
            'alert_rows': int(predicted.sum()), 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
            'precision': precision, 'recall': recall, 'f1': f1, 'accuracy': (tp + tn) / len(y),
            'average_precision_AP': ap, 'pr_auc_trapezoidal': trapezoidal,
            'reference_prevalence': float(y.mean()),
            'outside_reference_alert_rate': fp / int((~y).sum()) if (~y).any() else None}


def select_threshold(validation_scores, validation_reference, candidates=CANDIDATES) -> tuple[float, pd.DataFrame]:
    """Select solely on validation proxy-label F1; ties favour precision and larger k."""
    scores = np.asarray(validation_scores, dtype=float)
    y = np.asarray(validation_reference, dtype=bool)
    if len(scores) != len(y) or len(y) == 0 or not np.isfinite(scores).all() or not y.any() or y.all():
        raise ValueError('Validation needs finite scores and both reference classes.')
    rows = []
    for k in candidates:
        flagged = scores > k
        tp = int((flagged & y).sum())
        fp = int((flagged & ~y).sum())
        fn = int((~flagged & y).sum())
        rows.append({'k': float(k), 'precision': tp / (tp + fp) if tp + fp else 0.,
                     'recall': tp / (tp + fn),
                     'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                     'alert_rows': int(flagged.sum()), 'tp': tp, 'fp': fp, 'fn': fn})
    table = pd.DataFrame(rows)
    best = table.sort_values(['f1', 'precision', 'k'], ascending=[False, False, False]).iloc[0]
    table['selected'] = table['k'].eq(best['k'])
    return float(best['k']), table


def event_masks(timestamps: pd.Series, windows: list[dict]) -> list[np.ndarray]:
    """One boolean mask per reported failure that has records in this split."""
    masks = [timestamps.between(w['Start'], w['End'], inclusive='both').to_numpy() for w in windows]
    return [mask for mask in masks if mask.any()]


def select_threshold_events(validation_scores, validation_reference, masks: list[np.ndarray],
                            candidates) -> tuple[float, pd.DataFrame]:
    """Event rule: keep thresholds that flag every validation failure, then highest F1.

    Ties favour precision, then the larger threshold. If no candidate flags every failure,
    the candidates flagging the most failures are used instead.
    """
    scores = np.asarray(validation_scores, dtype=float)
    y = np.asarray(validation_reference, dtype=bool)
    if len(scores) != len(y) or not np.isfinite(scores).all() or not y.any() or y.all() or not masks:
        raise ValueError('Validation needs finite scores, both reference classes and at least one failure.')
    rows = []
    for k in candidates:
        flagged = scores > k
        tp, fp, fn = int((flagged & y).sum()), int((flagged & ~y).sum()), int((~flagged & y).sum())
        rows.append({'k': float(k), 'precision': tp / (tp + fp) if tp + fp else 0., 'recall': tp / (tp + fn),
                     'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                     'alert_rows': int(flagged.sum()), 'tp': tp, 'fp': fp, 'fn': fn,
                     'events_detected': sum(bool(flagged[mask].any()) for mask in masks)})
    table = pd.DataFrame(rows)
    pool = table.loc[table.events_detected.eq(table.events_detected.max())]
    best = pool.sort_values(['f1', 'precision', 'k'], ascending=[False, False, False]).iloc[0]
    table['selected'] = table['k'].eq(best['k'])
    return float(best['k']), table


def build_alert_episodes(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group consecutive alerts, never merging across unflagged rows, gaps or splits."""
    frame = predictions.copy().reset_index(drop=True)
    active = frame['is_anomaly'].astype(bool)
    starts = active & (~active.shift(fill_value=False)
                       | frame.segment_id.ne(frame.segment_id.shift())
                       | frame['split'].ne(frame['split'].shift()))
    frame['alert_episode_id'] = starts.cumsum().where(active, 0).astype('int32')
    alerts = frame.loc[active]
    columns = ['alert_episode_id', 'split', 'segment_id', 'start', 'end', 'alert_observations',
               'reference_observations', 'max_score', 'span_seconds', 'top_sensor_at_peak']
    if alerts.empty:
        return frame, pd.DataFrame(columns=columns)
    episodes = alerts.groupby('alert_episode_id', sort=True).agg(
        split=('split', 'first'), segment_id=('segment_id', 'first'),
        start=('timestamp', 'min'), end=('timestamp', 'max'),
        alert_observations=('timestamp', 'size'), reference_observations=('reported_failure_reference', 'sum'),
        max_score=('anomaly_score', 'max'),
    )
    peaks = alerts.groupby('alert_episode_id')['anomaly_score'].idxmax()
    episodes['span_seconds'] = (episodes['end'] - episodes['start']).dt.total_seconds()
    episodes['top_sensor_at_peak'] = alerts.loc[peaks.to_numpy(), 'top_sensor'].to_numpy()
    return frame, episodes.reset_index()[columns]


def event_summary(predictions: pd.DataFrame, windows: list[dict]) -> pd.DataFrame:
    """Keep event detection and timestamp recall distinct; report context without credit."""
    rows = []
    for event in windows:
        start, end = pd.Timestamp(event['Start']), pd.Timestamp(event['End'])
        window = predictions.loc[predictions.timestamp.between(start, end, inclusive='both')]
        if window.empty:
            continue
        flagged = window.loc[window.is_anomaly]
        first = flagged.timestamp.min() if len(flagged) else pd.NaT
        longest = 0.
        if len(flagged):
            spans = flagged.groupby('alert_episode_id').timestamp.agg(['min', 'max'])
            longest = float((spans['max'] - spans['min']).dt.total_seconds().max())
        before = predictions.loc[predictions.timestamp.ge(start - pd.Timedelta(hours=2))
                                 & predictions.timestamp.lt(start) & predictions.is_anomaly]
        first_before = before.timestamp.min() if len(before) else pd.NaT
        rows.append({
            'failure': event['Failure'], 'split': window['split'].iloc[0], 'start': start, 'end': end,
            'reference_observations': len(window), 'flagged_reference_observations': len(flagged),
            'reference_point_recall': len(flagged) / len(window),
            'detected_during_window': bool(len(flagged)), 'first_alert_in_window': first,
            'first_alert_delay_minutes': float((first - start).total_seconds() / 60) if len(flagged) else None,
            'longest_alert_span_seconds': longest, 'sustained_60_seconds': longest >= 60,
            'pre_window_2h_alert_observations': len(before), 'pre_window_2h_first_alert': first_before,
            'pre_window_context_minutes_before_start': float((start - first_before).total_seconds() / 60) if len(before) else None,
        })
    return pd.DataFrame(rows)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    compression = {'method': 'gzip', 'compresslevel': 6, 'mtime': 0} if path.name.endswith('.gz') else None
    frame.to_csv(temp, index=False, compression=compression, date_format='%Y-%m-%d %H:%M:%S', chunksize=100000)
    temp.replace(path)


def read_split(data_dir: Path, split: str, metadata: dict) -> pd.DataFrame:
    path = Path(data_dir) / metadata['data_files'][split]
    frame = pd.read_csv(path, usecols=CONTEXT_COLUMNS + FEATURES,
                        parse_dates=['timestamp'], float_precision='round_trip')
    if len(frame) != metadata['counts'][f'{split}_rows'] or not frame['split'].eq(split).all():
        raise ValueError(f'{split} data does not match the saved preprocessing metadata.')
    if not frame.timestamp.is_unique or not frame.timestamp.diff().dropna().gt(pd.Timedelta(0)).all():
        raise ValueError(f'{split} timestamps must be unique and increasing.')
    expected_refs = metadata['counts'][f'{split}_reference_rows']
    if int(frame.reported_failure_reference.sum()) != expected_refs:
        raise ValueError(f'{split} reference counts differ from the IR reconstruction.')
    return frame


def threshold_table(params: dict) -> pd.DataFrame:
    mean, scale, k = np.array(params['mean']), np.array(params['scale']), float(params['k'])
    return pd.DataFrame({'sensor': params['features'], 'training_mean': mean, 'training_std': scale,
                         'k': k, 'lower_limit': mean - k * scale, 'upper_limit': mean + k * scale,
                         'unit': ['bar'] * 5 + ['°C', 'A']})


def freeze_model(params: dict, selected_k: float, output_dir: Path, validation_table: pd.DataFrame) -> tuple[dict, str]:
    params = {**params, 'k': float(selected_k), 'candidate_grid': CANDIDATES,
              'selection_split': 'validation', 'selection_objective': 'Timestamp F1 against reference-window proxy labels',
              'tie_break': 'Higher precision, then larger k',
              'frozen_before_test_load': True, 'frozen_at': datetime.now().astimezone().isoformat(),
              'train_end': '2020-04-17 23:59:59', 'validation_end': '2020-05-31 23:59:59',
              'score_dtype': 'float64', 'point_adjustment': False}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / 'fixed_threshold_model.json'
    path.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding='utf-8')
    write_csv(validation_table, output_dir / 'validation_threshold_search.csv')
    write_csv(threshold_table(params), output_dir / 'sensor_thresholds.csv')
    return params, sha256_file(path)


def evaluate_sets(frames: dict[str, pd.DataFrame], params: dict, windows: list[dict], output_dir: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions, episodes_all, metric_rows, burden_rows, events_all = {}, [], [], [], []
    for split in SPLITS:
        source = frames[split]
        pred, episodes = build_alert_episodes(score_frame(source, params))
        predictions[split] = pred
        episodes_all.append(episodes)
        write_csv(pred, Path(output_dir) / f'fixed_threshold_{split}_predictions.csv.gz')
        for label, k, scores in [('Fixed Threshold selected', params['k'], pred.anomaly_score.to_numpy()),
                                 ('Fixed Threshold k=3', 3., pred.anomaly_score.to_numpy()),
                                 ('Always normal', 1., np.zeros(len(pred)))]:
            row = point_metrics(pred.reported_failure_reference, scores, k)
            metric_rows.append({'model': label, 'split': split, 'k': k if label != 'Always normal' else None, **row})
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
        })
        if split != 'train':
            events_all.append(event_summary(pred, windows))
    episodes = pd.concat(episodes_all, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    burden = pd.DataFrame(burden_rows)
    events = pd.concat(events_all, ignore_index=True)
    for name, table in [('model_comparison_metrics', metrics), ('alert_episodes', episodes),
                        ('alert_burden', burden), ('failure_event_evaluation', events)]:
        write_csv(table, Path(output_dir) / f'{name}.csv')
    return predictions, metrics, episodes, burden, events


def make_figures(frames: dict, predictions: dict, params: dict, search: pd.DataFrame,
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
    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    for metric in ['precision', 'recall', 'f1']:
        ax.plot(search.k, search[metric], marker='o', markersize=3, label=metric)
    ax.axvline(params['k'], linestyle='--', color='black', label=f"Selected k={params['k']:g}")
    ax.set(xlabel='k (training standard deviations)', ylabel='Proxy-label metric', ylim=(-.02, 1.02),
           title='Threshold selection on validation data only')
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, 'validation_threshold_selection.png')

    fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
    for split in ['validation', 'test']:
        pred = predictions[split]
        p, r, _ = precision_recall_curve(pred.reported_failure_reference, pred.anomaly_score, drop_intermediate=True)
        ap = metrics.loc[metrics.model.eq('Fixed Threshold selected') & metrics['split'].eq(split), 'average_precision_AP'].iloc[0]
        ax.step(r, p, where='post', label=f'{split}: AP={ap:.4f}')
    ax.set(xlabel='Reference-point recall', ylabel='Reference-point precision', xlim=(0, 1), ylim=(0, 1.02),
           title='Precision-recall curves against reported-window references')
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, 'precision_recall_curves.png')

    test_metric = metrics.loc[metrics.model.eq('Fixed Threshold selected') & metrics['split'].eq('test')].iloc[0]
    confusion = np.array([[test_metric.tn, test_metric.fp], [test_metric.fn, test_metric.tp]], dtype=int)
    fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
    ax.imshow(confusion, cmap='Blues')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{confusion[i, j]:,}', ha='center', va='center', fontsize=16,
                    color='white' if confusion[i, j] > confusion.max() / 2 else 'black')
    ax.set_xticks([0, 1], ['No alert', 'Alert'])
    ax.set_yticks([0, 1], ['Outside reference window', 'Inside reference window'])
    ax.set(xlabel='Model prediction', ylabel='Reference-window membership', title='Held-out test confusion matrix (proxy labels)')
    save(fig, 'test_confusion_matrix.png')

    test = predictions['test']
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout='constrained')
    hourly = test.set_index('timestamp').anomaly_score.resample('1h').max()
    axes[0].plot(hourly.index, hourly.values, linewidth=.8, color='#326a9f', label='Hourly maximum score (plot only)')
    axes[0].axhline(params['k'], color='black', linestyle='--', label=f"Threshold k={params['k']:g}")
    daily = test.set_index('timestamp').is_anomaly.resample('1D').mean()
    axes[1].plot(daily.index, daily.values * 100, marker='.', color='#b24b35', label='Daily fraction of observed rows flagged')
    for window in windows:
        if pd.Timestamp(window['Start']) >= pd.Timestamp('2020-06-01'):
            for ax in axes:
                ax.axvspan(pd.Timestamp(window['Start']), pd.Timestamp(window['End']), alpha=.18, color='red')
    axes[0].set(ylabel='Maximum absolute z-score', title='Held-out test timeline; red shading = reported failure periods')
    axes[1].set(ylabel='Observed rows flagged (%)', xlabel='Timestamp')
    for ax in axes:
        ax.legend(loc='upper right')
        ax.grid(alpha=.2)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    save(fig, 'test_score_timeline.png')

    bounds = threshold_table(params).set_index('sensor')
    for window in windows:
        start, end = pd.Timestamp(window['Start']), pd.Timestamp(window['End'])
        if start < pd.Timestamp('2020-06-01'):
            continue
        context = frames['test'].timestamp.between(start - pd.Timedelta(hours=2), end + pd.Timedelta(hours=2))
        raw = frames['test'].loc[context].copy()
        pred = predictions['test'].loc[context].copy()
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True, layout='constrained')
        for _, segment in pred.groupby('segment_id', sort=False):
            axes[0].plot(segment.timestamp, segment.anomaly_score, color='#326a9f', linewidth=.8)
        flagged = pred.loc[pred.is_anomaly]
        axes[0].scatter(flagged.timestamp, flagged.anomaly_score, s=5, alpha=.5, color='#c14343', label='Alert observations')
        axes[0].axhline(params['k'], color='black', linestyle='--', label=f"k={params['k']:g}")
        axes[0].set(ylabel='Anomaly score', title=f"{window['Failure']} — held-out test; 2-hour context on each side")
        axes[0].legend(loc='upper right')
        for ax, sensor in zip(axes[1:], ['TP3', 'Oil_temperature', 'Motor_current']):
            for j, (_, segment) in enumerate(raw.groupby('segment_id', sort=False)):
                ax.plot(segment.timestamp, segment[sensor], linewidth=.8, color='#326a9f', label=sensor if j == 0 else None)
            ax.axhline(bounds.loc[sensor, 'lower_limit'], color='grey', linestyle='--', label='Fixed statistical limits')
            ax.axhline(bounds.loc[sensor, 'upper_limit'], color='grey', linestyle='--')
            unit = 'bar' if sensor == 'TP3' else ('°C' if sensor == 'Oil_temperature' else 'A')
            ax.set_ylabel(f'{sensor} ({unit})')
            ax.legend(loc='upper right')
        for ax in axes:
            ax.axvspan(start, end, alpha=.13, color='red')
            ax.grid(alpha=.2)
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%H:%M'))
        axes[-1].set_xlabel('Timestamp; lines are separated at recording gaps')
        save(fig, 'test_' + window['Failure'].lower().replace(' ', '_') + '.png')
    return paths


def verify_results(frames: dict, predictions: dict, metrics: pd.DataFrame, events: pd.DataFrame,
                   params: dict, model_hash: str, input_hashes: dict, data_dir: Path,
                   metadata: dict, output_dir: Path) -> pd.DataFrame:
    checks = []
    def check(name, passed, detail):
        checks.append({'Check': name, 'Passed': bool(passed), 'Detail': str(detail)})
    path = Path(output_dir) / 'fixed_threshold_model.json'
    restored = json.loads(path.read_text())
    check('Frozen model unchanged during test evaluation', sha256_file(path) == model_hash, model_hash)
    check('Only seven raw analogue sensors are model inputs', restored['features'] == FEATURES, FEATURES)
    check('Model settings selected using validation only', restored['selection_split'] == 'validation' and restored['frozen_before_test_load'], restored['k'])
    old_scaler = json.loads((Path(data_dir) / 'scaler_parameters.json').read_text())
    manifest = {}
    for line in (Path(data_dir) / 'checksums.sha256').read_text().splitlines():
        digest, filename = line.split('  ', 1)
        manifest[filename] = digest
    check('Training statistics match preprocessing scaler', np.allclose(restored['mean'], old_scaler['mean'], atol=1e-12, rtol=0)
          and np.allclose(restored['scale'], old_scaler['scale'], atol=1e-12, rtol=0), 'Same seven sensors and training rows')
    check('Correct training sample count', restored['training_rows'] == 562564, restored['training_rows'])
    for split in SPLITS:
        pred, source = predictions[split], frames[split]
        check(f'{split} row counts preserved', len(pred) == len(source), len(pred))
        reloaded = pd.read_csv(Path(output_dir) / f'fixed_threshold_{split}_predictions.csv.gz',
                               parse_dates=['timestamp'], float_precision='round_trip')
        same = list(reloaded.columns) == list(pred.columns) and len(reloaded) == len(pred)
        if same:
            same = all(np.array_equal(reloaded[column].to_numpy(), pred[column].to_numpy()) for column in pred)
        check(f'{split} saved predictions match all rows', same, f'All {len(pred.columns)} columns')
        rescored = score_frame(source, restored)
        check(f'{split} reloaded model reproduces scores', np.array_equal(rescored.anomaly_score, pred.anomaly_score)
              and np.array_equal(rescored.is_anomaly, pred.is_anomaly), len(pred))
        changed_reference = source.copy()
        changed_reference['reported_failure_reference'] = ~changed_reference['reported_failure_reference']
        check(f'{split} scoring ignores reference labels', np.array_equal(score_frame(changed_reference, restored).anomaly_score, pred.anomaly_score), 'Reference flag inverted; scores unchanged')
        row = metrics.loc[metrics.model.eq('Fixed Threshold selected') & metrics['split'].eq(split)].iloc[0]
        check(f'{split} confusion counts sum to rows', int(row.tn + row.fp + row.fn + row.tp) == len(pred), len(pred))
        check(f'{split} input file unchanged', sha256_file(Path(data_dir) / metadata['data_files'][split]) == input_hashes[split], input_hashes[split])
        check(f'{split} input matches verified preprocessing manifest', input_hashes[split] == manifest[metadata['data_files'][split]], 'SHA-256 matches prior exported data')
    check('Four reference events evaluated once', len(events) == 4 and events.failure.is_unique, len(events))
    check('Two held-out reference events evaluated', int(events['split'].eq('test').sum()) == 2, 'Failure 3 and Failure 4')
    check('Timestamp recall uses original point flags', not restored['point_adjustment'], 'No whole-window positive replacement')
    results = pd.DataFrame(checks)
    write_csv(results, Path(output_dir) / 'baseline_verification.csv')
    if not results.Passed.all():
        raise AssertionError(results.loc[~results.Passed].to_string(index=False))
    return results


def run_baseline(data_dir: Path, output_dir: Path) -> dict:
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'metropt_baseline_matplotlib'))
    meta = json.loads((data_dir / 'preprocessing_metadata.json').read_text())
    input_hashes = {name: sha256_file(data_dir / meta['data_files'][name]) for name in SPLITS}
    frames = {name: read_split(data_dir, name, meta) for name in ['train', 'validation']}
    params = fit_baseline(frames['train'])
    validation_scores = score_frame(frames['validation'], params).anomaly_score.to_numpy()
    k, search = select_threshold(validation_scores, frames['validation'].reported_failure_reference)
    params, model_hash = freeze_model(params, k, output_dir, search)
    print(f'Frozen validation-selected k={k:g}; loading held-out test now.', flush=True)
    frames['test'] = read_split(data_dir, 'test', meta)
    predictions, metrics, episodes, burden, events = evaluate_sets(frames, params, meta['failure_windows'], output_dir)
    figures = make_figures(frames, predictions, params, search, metrics, meta['failure_windows'], output_dir)
    checks = verify_results(frames, predictions, metrics, events, params, model_hash, input_hashes, data_dir, meta, output_dir)
    summary = {'selected_k': k, 'input_directory': str(data_dir.resolve()), 'input_sha256': input_hashes,
               'model_sha256_before_test': model_hash, 'checks_passed': int(checks.Passed.sum()),
               'label_policy': 'Reported-window proxy labels; neither confirmed normal nor complete anomaly labels',
               'episode_ids': 'Local to each split; join using split and alert_episode_id',
               'versions': {'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__, 'scikit_learn': sklearn.__version__},
               'figures': [p.name for p in figures]}
    (output_dir / 'baseline_metadata.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(metrics.loc[metrics['split'].eq('test'), ['model', 'precision', 'recall', 'f1', 'accuracy', 'average_precision_AP']].to_string(index=False), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent / 'data/processed')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent / 'results/latest')
    args = parser.parse_args()
    run_baseline(args.data_dir, args.output_dir)

"""Refined Denoising Autoencoder: the initial network, with its score smoothed over time.

Loads the network frozen by DAE_tune_version1.py and checks its hash, so the only change
from the initial model is the scoring. Each record's reconstruction error becomes the median
over a trailing time window inside its continuous segment, so a score only uses readings up to
that record. The window and the threshold are chosen on the validation split; the test split is
scored once. Reference-window metrics are proxy-label metrics.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import platform
import tempfile

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from implemented_pipeline.training import denoising_autoencoder as dae
from implemented_pipeline.training import fixed_threshold_baseline as baseline

keras = dae.keras
SENSORS = dae.SENSORS
WINDOWS_MINUTES = [1, 2, 5, 10, 15, 30]
SELECTED = 'Denoising Autoencoder refined'
REFERENCE = f'Denoising Autoencoder refined, train {dae.REFERENCE_QUANTILE:.0%}'


def load_initial_network(initial_dir: Path) -> tuple[keras.Model, str]:
    """Load the network frozen by the initial run, refusing a file that changed since then."""
    initial_dir = Path(initial_dir)
    network_path = initial_dir / 'denoising_autoencoder.keras'
    metadata_path = initial_dir / 'denoising_autoencoder_metadata.json'
    if not network_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError('Run DAE_tune_version1.py first; the refined model reuses its network.')
    recorded = json.loads(metadata_path.read_text())['model_sha256_before_test']['network']
    if baseline.sha256_file(network_path) != recorded:
        raise ValueError('The saved network differs from the one the initial run froze.')
    return keras.saving.load_model(network_path), recorded


def smooth(frame: pd.DataFrame, values: np.ndarray, minutes: int) -> np.ndarray:
    """Median over the trailing `minutes` of the same segment, so only past readings are used."""
    values = np.asarray(values, dtype=float)
    if minutes == 0:
        return values
    wide = values if values.ndim == 2 else values[:, None]
    columns = [f'v{i}' for i in range(wide.shape[1])]
    table = pd.DataFrame(wide, columns=columns)
    table['timestamp'] = frame['timestamp'].to_numpy()
    table['segment_id'] = frame['segment_id'].to_numpy()
    rolled = table.groupby('segment_id', sort=False).rolling(f'{minutes}min', on='timestamp')[columns].median()
    result = rolled.reset_index(level=0, drop=True).sort_index()[columns].to_numpy()
    if len(result) != len(frame):
        raise ValueError('Smoothing changed the number of records.')
    return result if values.ndim == 2 else result[:, 0]


def score_frame(frame: pd.DataFrame, scores: np.ndarray, sensor_scores: np.ndarray, threshold: float) -> pd.DataFrame:
    result = frame[baseline.CONTEXT_COLUMNS].copy().reset_index(drop=True)
    result['anomaly_score'] = scores
    result['is_anomaly'] = result['anomaly_score'].gt(float(threshold))
    # Largest smoothed error, as a pointer for investigation; it is not a fault diagnosis.
    result['top_sensor'] = np.asarray(SENSORS)[sensor_scores.argmax(axis=1)]
    result['top_sensor_error_share'] = sensor_scores.max(axis=1) / np.maximum(sensor_scores.sum(axis=1), np.finfo('float32').tiny)
    return result


def count_episodes(frame: pd.DataFrame, scores: np.ndarray, threshold: float) -> int:
    rows = frame[baseline.CONTEXT_COLUMNS].copy().reset_index(drop=True)
    rows['anomaly_score'] = scores
    rows['is_anomaly'] = rows['anomaly_score'].gt(float(threshold))
    rows['top_sensor'] = ''
    return len(baseline.build_alert_episodes(rows)[1])


def search_windows(frames: dict[str, pd.DataFrame], errors: dict[str, np.ndarray]) -> tuple[int, float, float, pd.DataFrame]:
    """Pick the threshold per window with the usual rule, then the window with the best validation F1."""
    reference = frames['validation'].reported_failure_reference
    rows = []
    for minutes in [0, *WINDOWS_MINUTES]:
        train = smooth(frames['train'], dae.row_scores(errors['train']), minutes)
        validation = smooth(frames['validation'], dae.row_scores(errors['validation']), minutes)
        threshold, quantile, _ = dae.select_threshold(train, validation, reference)
        metric = baseline.point_metrics(reference, validation, threshold)
        rows.append({'window_minutes': minutes, 'selectable': minutes > 0, 'threshold': threshold,
                     'training_quantile': quantile,
                     **{key: metric[key] for key in ['precision', 'recall', 'f1', 'average_precision_AP', 'alert_rows']},
                     'alert_episodes': count_episodes(frames['validation'], validation, threshold)})
    table = pd.DataFrame(rows)
    best = (table.loc[table.selectable]
            .sort_values(['f1', 'precision', 'window_minutes'], ascending=[False, False, True]).iloc[0])
    table['selected'] = table['window_minutes'].eq(best['window_minutes'])
    return int(best['window_minutes']), float(best['threshold']), float(best['training_quantile']), table


def freeze_settings(network_hash: str, minutes: int, threshold: float, quantile: float, train_scores: np.ndarray,
                    search: pd.DataFrame, output_dir: Path) -> tuple[dict, str]:
    params = {'model': SELECTED, 'network': 'Initial network from DAE_tune_version1.py, reused unchanged',
              'network_sha256': network_hash, 'features': SENSORS,
              'smoothing': 'Trailing median of the reconstruction error within each continuous segment',
              'window_minutes': minutes, 'candidate_windows_minutes': WINDOWS_MINUTES,
              'score': 'Smoothed mean squared reconstruction error over the seven sensors',
              'threshold': float(threshold), 'threshold_training_quantile': quantile,
              'reference_quantile': dae.REFERENCE_QUANTILE,
              'reference_threshold': float(np.quantile(train_scores, dae.REFERENCE_QUANTILE)),
              'candidate_quantiles': dae.QUANTILES, 'rule': 'smoothed anomaly score > threshold',
              'selection_split': 'validation',
              'selection_objective': 'Timestamp F1 against reference-window proxy labels: threshold per window, then window',
              'tie_break': 'Higher precision, then the shorter window',
              'frozen_before_test_load': True, 'frozen_at': datetime.now().astimezone().isoformat(),
              'train_end': '2020-04-17 23:59:59', 'validation_end': '2020-05-31 23:59:59', 'point_adjustment': False}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / 'denoising_autoencoder_refined_model.json'
    path.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding='utf-8')
    baseline.write_csv(search, output_dir / 'validation_window_search.csv')
    return params, baseline.sha256_file(path)


def smoothed_scores(frames: dict, errors: dict, minutes: int) -> tuple[dict, dict]:
    scores = {name: smooth(frames[name], dae.row_scores(errors[name]), minutes) for name in frames}
    sensor_scores = {name: smooth(frames[name], errors[name], minutes) for name in frames}
    return scores, sensor_scores


def evaluate_sets(frames: dict, scores: dict, sensor_scores: dict, params: dict, windows: list[dict],
                  output_dir: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions, episodes_all, metric_rows, burden_rows, events_all = {}, [], [], [], []
    for split in [name for name in baseline.SPLITS if name in frames]:
        pred, episodes = baseline.build_alert_episodes(score_frame(frames[split], scores[split], sensor_scores[split], params['threshold']))
        predictions[split] = pred
        episodes_all.append(episodes)
        baseline.write_csv(pred, Path(output_dir) / f'denoising_autoencoder_refined_{split}_predictions.csv.gz')
        for label, threshold, quantile, values in [
                (SELECTED, params['threshold'], params['threshold_training_quantile'], scores[split]),
                (REFERENCE, params['reference_threshold'], dae.REFERENCE_QUANTILE, scores[split]),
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


def compare_models(results_dir: Path, output_dir: Path) -> pd.DataFrame:
    """One test-split row per model, read from each model's saved results; all use the same records."""
    results_dir = Path(results_dir)
    sources = [('Fixed Threshold (baseline)', results_dir, 'Fixed Threshold selected'),
               ('Isolation Forest (initial)', results_dir / 'isolation_forest', 'Isolation Forest selected'),
               ('Denoising Autoencoder (initial)', results_dir / 'denoising_autoencoder', 'Denoising Autoencoder selected'),
               ('Denoising Autoencoder (refined)', Path(output_dir), SELECTED)]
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


def seed_stability(frames: dict, values: dict, errors: dict, windows: list[dict], seeds=dae.STABILITY_SEEDS) -> pd.DataFrame:
    """Retrain with other seeds and repeat the whole refined procedure; never used for selection."""
    rows = []
    for seed in [dae.SEED, *seeds]:
        if seed == dae.SEED:
            seed_errors, epochs = errors, None
        else:
            model, history = dae.fit_autoencoder(values['train'], seed)
            seed_errors, epochs = {name: dae.sensor_errors(model, array) for name, array in values.items()}, len(history)
            print(f'Seed {seed}: {epochs} epochs.', flush=True)
        minutes, threshold, quantile, _ = search_windows(frames, seed_errors)
        test = smooth(frames['test'], dae.row_scores(seed_errors['test']), minutes)
        metric = baseline.point_metrics(frames['test'].reported_failure_reference, test, threshold)
        inside = [frames['test'].timestamp.between(w['Start'], w['End'], inclusive='both').to_numpy() for w in windows]
        inside = [mask for mask in inside if mask.any()]
        rows.append({'seed': seed, 'primary_model': seed == dae.SEED, 'epochs_run': epochs, 'window_minutes': minutes,
                     'threshold_training_quantile': quantile,
                     **{f'test_{key}': metric[key] for key in ['precision', 'recall', 'f1', 'average_precision_AP']},
                     'test_events_detected': sum(bool((test[mask] > threshold).any()) for mask in inside),
                     'test_events': len(inside),
                     'test_alert_episodes': count_episodes(frames['test'], test, threshold)})
    return pd.DataFrame(rows)


def make_figures(frames: dict, predictions: dict, initial_scores: dict, params: dict, search: pd.DataFrame,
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
    threshold, minutes = params['threshold'], params['window_minutes']
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout='constrained')
    position = np.arange(len(search))
    chosen = position[search.selected.to_numpy()][0]
    # Colour-blind-safe trio; markers repeat the identity without relying on colour.
    for metric, colour, marker in zip(['precision', 'recall', 'f1'], ['#2a78d6', '#eb6834', '#1baf7a'], ['o', 's', '^']):
        axes[0].plot(position, search[metric], color=colour, marker=marker, markersize=5, label=metric)
    axes[1].plot(position, search.alert_episodes, color='#326a9f', marker='o', markersize=5, label='Validation alert episodes')
    for ax in axes:
        ax.axvline(chosen, linestyle='--', color='black', label=f'Selected: {minutes} min' if ax is axes[0] else None)
        ax.grid(alpha=.2)
        ax.legend()
    axes[0].set(ylabel='Proxy-label metric', ylim=(-.02, 1.02), title='Smoothing window chosen on validation data only')
    axes[1].set(ylabel='Alert episodes (log scale)', yscale='log', xlabel='Trailing median window (minutes; 0 = initial model, no smoothing)')
    axes[1].set_xticks(position, [str(m) for m in search.window_minutes])
    save(fig, 'validation_window_selection.png')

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

    test_metric = metrics.loc[metrics.model.eq(SELECTED) & metrics['split'].eq('test')].iloc[0]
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
    axes[0].plot(hourly.index, hourly.values, linewidth=.8, color='#326a9f', label='Hourly maximum smoothed score (plot only)')
    axes[0].axhline(threshold, color='black', linestyle='--', label=f'Threshold {threshold:.3g}')
    daily = test.set_index('timestamp').is_anomaly.resample('1D').mean()
    axes[1].plot(daily.index, daily.values * 100, marker='.', color='#b24b35', label='Daily fraction of observed rows flagged')
    for window in windows:
        if pd.Timestamp(window['Start']) >= pd.Timestamp('2020-06-01'):
            for ax in axes:
                ax.axvspan(pd.Timestamp(window['Start']), pd.Timestamp(window['End']), alpha=.18, color='red')
    axes[0].set(ylabel='Smoothed reconstruction error (log scale)', yscale='log',
                title='Held-out test timeline; red shading = reported failure periods')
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
        raw = frames['test'].loc[context]
        pred = test.loc[context]
        before = initial_scores['test'][context]
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True, layout='constrained')
        for j, (_, segment) in enumerate(pred.groupby('segment_id', sort=False)):
            rows = segment.index.to_numpy() - pred.index[0]
            axes[0].plot(segment.timestamp, before[rows], color='#a0a0a0', linewidth=.6,
                         label='Initial score (no smoothing)' if j == 0 else None)
            axes[0].plot(segment.timestamp, segment.anomaly_score, color='#326a9f', linewidth=1.2,
                         label=f'Refined score ({minutes}-min median)' if j == 0 else None)
        flagged = pred.loc[pred.is_anomaly]
        axes[0].scatter(flagged.timestamp, flagged.anomaly_score, s=5, alpha=.5, color='#c14343', label='Alert observations')
        axes[0].axhline(threshold, color='black', linestyle='--', label=f'Threshold {threshold:.3g}')
        axes[0].set(ylabel='Reconstruction error (log)', yscale='log',
                    title=f"{window['Failure']} — held-out test; 2-hour context on each side")
        axes[0].legend(loc='best')
        for ax, sensor in zip(axes[1:], ['TP3', 'Oil_temperature', 'Motor_current']):
            for j, (_, segment) in enumerate(raw.groupby('segment_id', sort=False)):
                ax.plot(segment.timestamp, segment[sensor], linewidth=.8, color='#326a9f', label=sensor if j == 0 else None)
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


def verify_results(frames: dict, values: dict, errors: dict, predictions: dict, metrics: pd.DataFrame, events: pd.DataFrame,
                   params: dict, settings_hash: str, input_hashes: dict, data_dir: Path, initial_dir: Path,
                   metadata: dict, output_dir: Path) -> pd.DataFrame:
    checks = []
    def check(name, passed, detail):
        checks.append({'Check': name, 'Passed': bool(passed), 'Detail': str(detail)})
    settings_path = Path(output_dir) / 'denoising_autoencoder_refined_model.json'
    restored = json.loads(settings_path.read_text())
    network, network_hash = load_initial_network(initial_dir)
    scaler = json.loads((Path(data_dir) / 'scaler_parameters.json').read_text())
    minutes, threshold = restored['window_minutes'], restored['threshold']
    check('Frozen settings unchanged during test evaluation', baseline.sha256_file(settings_path) == settings_hash, settings_hash)
    check('Network is the one frozen by the initial run', network_hash == restored['network_sha256'], network_hash)
    check('Window and threshold chosen on validation only', restored['selection_split'] == 'validation'
          and restored['frozen_before_test_load'], f'{minutes} min, {threshold:.6g}')
    manifest = {}
    for line in (Path(data_dir) / 'checksums.sha256').read_text().splitlines():
        digest, filename = line.split('  ', 1)
        manifest[filename] = digest
    for split in baseline.SPLITS:
        pred, source = predictions[split], frames[split]
        check(f'{split} row counts preserved', len(pred) == len(source) == len(values[split]), len(pred))
        reloaded = pd.read_csv(Path(output_dir) / f'denoising_autoencoder_refined_{split}_predictions.csv.gz',
                               parse_dates=['timestamp'], float_precision='round_trip')
        same = list(reloaded.columns) == list(pred.columns) and len(reloaded) == len(pred)
        if same:
            same = all(np.array_equal(reloaded[column].to_numpy(), pred[column].to_numpy()) for column in pred)
        check(f'{split} saved predictions match all rows', same, f'All {len(pred.columns)} columns')
        rebuilt = smooth(source, dae.row_scores(dae.sensor_errors(network, values[split])), minutes)
        check(f'{split} reloaded network and smoothing reproduce scores', np.array_equal(rebuilt, pred.anomaly_score.to_numpy()), len(pred))
        raw = dae.row_scores(errors[split])
        first = source['segment_id'].ne(source['segment_id'].shift()).to_numpy()
        check(f'{split} smoothing restarts at every recording gap', np.array_equal(pred.anomaly_score.to_numpy()[first], raw[first]),
              f'{int(first.sum())} segment starts')
        half = len(source) // 2
        check(f'{split} smoothing uses past readings only', np.array_equal(smooth(source.iloc[:half], raw[:half], minutes),
                                                                           pred.anomaly_score.to_numpy()[:half]),
              'First half smoothed alone gives the same scores')
        changed_reference = source.copy()
        changed_reference['reported_failure_reference'] = ~changed_reference['reported_failure_reference']
        check(f'{split} inputs ignore reference labels', np.array_equal(dae.standardise(changed_reference, scaler), values[split]),
              'Reference flag inverted; model inputs unchanged')
        row = metrics.loc[metrics.model.eq(SELECTED) & metrics['split'].eq(split)].iloc[0]
        check(f'{split} confusion counts sum to rows', int(row.tn + row.fp + row.fn + row.tp) == len(pred), len(pred))
        check(f'{split} input file unchanged', baseline.sha256_file(Path(data_dir) / metadata['data_files'][split]) == input_hashes[split], input_hashes[split])
        check(f'{split} input matches verified preprocessing manifest', input_hashes[split] == manifest[metadata['data_files'][split]], 'SHA-256 matches prior exported data')
    check('Four reference events evaluated once', len(events) == 4 and events.failure.is_unique, len(events))
    check('Two held-out reference events evaluated', int(events['split'].eq('test').sum()) == 2, 'Failure 3 and Failure 4')
    check('Timestamp recall uses original point flags', not restored['point_adjustment'], 'No whole-window positive replacement')
    results = pd.DataFrame(checks)
    baseline.write_csv(results, Path(output_dir) / 'denoising_autoencoder_refined_verification.csv')
    if not results.Passed.all():
        raise AssertionError(results.loc[~results.Passed].to_string(index=False))
    return results


def run_refined(data_dir: Path, output_dir: Path, initial_dir: Path, results_dir: Path,
                validation_only: bool = False, with_seed_stability: bool = False) -> dict:
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'metropt_baseline_matplotlib'))
    meta = json.loads((data_dir / 'preprocessing_metadata.json').read_text())
    scaler = json.loads((data_dir / 'scaler_parameters.json').read_text())
    input_hashes = {name: baseline.sha256_file(data_dir / meta['data_files'][name]) for name in baseline.SPLITS}
    network, network_hash = load_initial_network(initial_dir)
    frames = {name: baseline.read_split(data_dir, name, meta) for name in ['train', 'validation']}
    values = {name: dae.standardise(frame, scaler) for name, frame in frames.items()}
    errors = {name: dae.sensor_errors(network, array) for name, array in values.items()}
    minutes, threshold, quantile, search = search_windows(frames, errors)
    train_scores = smooth(frames['train'], dae.row_scores(errors['train']), minutes)
    params, settings_hash = freeze_settings(network_hash, minutes, threshold, quantile, train_scores, search, output_dir)
    print(search.round(4).to_string(index=False), flush=True)
    print(f'Frozen validation-selected window={minutes} min, threshold={threshold:.4g} '
          f'(training-record scores, percentile {quantile * 100:g}).', flush=True)
    if validation_only:
        print('Stopped before the held-out test split was read.', flush=True)
        return {'window_minutes': minutes, 'threshold': threshold, 'test_evaluated': False}
    print('Loading held-out test now.', flush=True)
    frames['test'] = baseline.read_split(data_dir, 'test', meta)
    values['test'] = dae.standardise(frames['test'], scaler)
    errors['test'] = dae.sensor_errors(network, values['test'])
    scores, sensor_scores = smoothed_scores(frames, errors, minutes)
    predictions, metrics, episodes, burden, events = evaluate_sets(frames, scores, sensor_scores, params, meta['failure_windows'], output_dir)
    comparison = compare_models(results_dir, output_dir)
    initial_scores = {name: dae.row_scores(array) for name, array in errors.items()}
    figures = make_figures(frames, predictions, initial_scores, params, search, metrics, meta['failure_windows'], output_dir)
    if with_seed_stability:
        stability = seed_stability(frames, values, errors, meta['failure_windows'])
        baseline.write_csv(stability, output_dir / 'seed_stability.csv')
    checks = verify_results(frames, values, errors, predictions, metrics, events, params, settings_hash, input_hashes,
                            data_dir, initial_dir, meta, output_dir)
    summary = {'window_minutes': minutes, 'threshold': threshold, 'threshold_training_quantile': quantile, 'test_evaluated': True,
               'network_sha256': network_hash, 'input_sha256': input_hashes, 'settings_sha256_before_test': settings_hash,
               'checks_passed': int(checks.Passed.sum()), 'seed_stability_run': with_seed_stability,
               'label_policy': 'Reported-window proxy labels; neither confirmed normal nor complete anomaly labels',
               'score_timing': 'Trailing window: each score uses only readings up to that record',
               'episode_ids': 'Local to each split; join using split and alert_episode_id',
               'models_compared': comparison.model.tolist(),
               'versions': {'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__,
                            'scikit_learn': sklearn.__version__, 'keras': keras.__version__,
                            'keras_backend': keras.backend.backend(), 'device': os.environ['KERAS_TORCH_DEVICE']},
               'figures': [p.name for p in figures]}
    (output_dir / 'denoising_autoencoder_refined_metadata.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(comparison.round(4).to_string(index=False), flush=True)
    return summary


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=root / 'data/processed')
    parser.add_argument('--output-dir', type=Path, default=root / 'results/latest/denoising_autoencoder_refined')
    parser.add_argument('--initial-dir', type=Path, default=root / 'results/latest/denoising_autoencoder')
    parser.add_argument('--results-dir', type=Path, default=root / 'results/latest')
    parser.add_argument('--validation-only', action='store_true', help='Stop before the held-out test split is read.')
    parser.add_argument('--seed-stability', action='store_true',
                        help='Retrain the network with 5 other seeds and repeat the procedure (slow).')
    args = parser.parse_args()
    run_refined(args.data_dir, args.output_dir, args.initial_dir, args.results_dir, args.validation_only, args.seed_stability)

"""Denoising Autoencoder on timestamp-level sensor readings for the supplied MetroPT-3 FYP.

Training-period fit only; validation-selected reconstruction-error threshold; held-out
test scoring. Inputs are the same seven analogue sensors as the Fixed Threshold
baseline, in training standard deviations. Reference-window metrics are proxy-label metrics.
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

# Keras 3 on the PyTorch backend; the CPU keeps training repeatable on this machine.
os.environ.setdefault('KERAS_BACKEND', 'torch')
os.environ.setdefault('KERAS_TORCH_DEVICE', 'cpu')

import keras
from keras import layers
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_curve
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experimental_pipeline.studies.metropt3_dae_tuning.source import fixed_threshold_baseline as baseline

SENSORS = baseline.FEATURES
ENCODER_UNITS = [16, 8]
BOTTLENECK_UNITS = 3
NOISE_STD = .1
LEARNING_RATE = 1e-3
BATCH_SIZE = 512
MAX_EPOCHS = 50
PATIENCE = 5
MONITOR_FRACTION = .15
SEED = 42
QUANTILES = ([round(float(q), 2) for q in np.arange(.90, .991, .01)]
             + [round(float(q), 3) for q in np.arange(.991, .9991, .001)] + [.9995, .9999])
REFERENCE_QUANTILE = .99
STABILITY_SEEDS = list(range(5))
SELECTED, REFERENCE = 'Denoising Autoencoder selected', f'Denoising Autoencoder train {REFERENCE_QUANTILE:.0%}'


def standardise(frame: pd.DataFrame, scaler: dict) -> np.ndarray:
    """Seven analogue sensors in training standard deviations, using the saved preprocessing scaler."""
    missing = [name for name in SENSORS if name not in frame]
    if missing or scaler['feature_order'] != SENSORS:
        raise ValueError(f'Missing sensors {missing} or a scaler fitted on a different sensor order.')
    values = (frame[SENSORS].to_numpy(dtype=float) - np.asarray(scaler['mean'])) / np.asarray(scaler['scale'])
    if not np.isfinite(values).all():
        raise ValueError('Model inputs contain non-finite values.')
    return values.astype('float32')


def build_autoencoder(seed: int = SEED) -> keras.Model:
    keras.utils.set_random_seed(seed)
    model = keras.Sequential([keras.Input((len(SENSORS),)), layers.GaussianNoise(NOISE_STD),
                              *[layers.Dense(units, activation='relu') for units in ENCODER_UNITS],
                              layers.Dense(BOTTLENECK_UNITS),
                              *[layers.Dense(units, activation='relu') for units in reversed(ENCODER_UNITS)],
                              layers.Dense(len(SENSORS))], name='denoising_autoencoder')
    model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE), loss='mse')
    return model


def fit_autoencoder(train_values: np.ndarray, seed: int = SEED) -> tuple[keras.Model, pd.DataFrame]:
    """Reconstruct clean rows from noise-corrupted rows of the caller's training array, with no labels."""
    cut = int(len(train_values) * (1 - MONITOR_FRACTION))
    if cut == 0 or cut == len(train_values):
        raise ValueError('The training array is too short to hold back rows for early stopping.')
    # The last rows of the training period only decide when to stop; they are never a failure period.
    fitted, monitor = train_values[:cut], train_values[cut:]
    model = build_autoencoder(seed)
    stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)
    history = model.fit(fitted, fitted, validation_data=(monitor, monitor), batch_size=BATCH_SIZE,
                        epochs=MAX_EPOCHS, shuffle=True, callbacks=[stop], verbose=0).history
    table = pd.DataFrame({'epoch': np.arange(1, len(history['loss']) + 1),
                          'noisy_input_fit_loss': history['loss'], 'clean_monitor_loss': history['val_loss']})
    table['restored'] = table['clean_monitor_loss'].eq(table['clean_monitor_loss'].min())
    return model, table


def sensor_errors(model: keras.Model, values: np.ndarray) -> np.ndarray:
    """Squared reconstruction error of every sensor, in squared training standard deviations."""
    return np.square(values - model.predict(values, batch_size=8192, verbose=0))


def row_scores(errors: np.ndarray) -> np.ndarray:
    return errors.mean(axis=1, dtype='float64')


def score_frame(frame: pd.DataFrame, errors: np.ndarray, threshold: float) -> pd.DataFrame:
    result = frame[baseline.CONTEXT_COLUMNS].copy().reset_index(drop=True)
    result['anomaly_score'] = row_scores(errors)
    result['is_anomaly'] = result['anomaly_score'].gt(float(threshold))
    # The worst-reconstructed sensor shows where to look; it is not a fault diagnosis.
    result['top_sensor'] = np.asarray(SENSORS)[errors.argmax(axis=1)]
    result['top_sensor_error_share'] = (errors.max(axis=1).astype('float64')
                                        / np.maximum(errors.sum(axis=1, dtype='float64'), np.finfo('float32').tiny))
    return result


def select_threshold(train_scores, validation_scores, validation_reference,
                     quantiles=QUANTILES) -> tuple[float, float, pd.DataFrame]:
    """Apply the baseline's validation rule to quantiles of the training-row scores."""
    candidates = np.quantile(np.asarray(train_scores, dtype=float), quantiles)
    threshold, table = baseline.select_threshold(validation_scores, validation_reference,
                                                 candidates=[float(c) for c in candidates])
    table = table.rename(columns={'k': 'threshold'})
    table.insert(0, 'training_quantile', quantiles)
    return threshold, float(table.loc[table.selected, 'training_quantile'].iloc[0]), table


def freeze_model(model: keras.Model, threshold: float, quantile: float, train_scores: np.ndarray,
                 history: pd.DataFrame, search: pd.DataFrame, scaler: dict, output_dir: Path) -> tuple[dict, dict]:
    restored = history.loc[history.restored].iloc[0]
    params = {'model': 'Denoising Autoencoder', 'unit': 'One timestamp', 'features': SENSORS,
              'input_scaling': {'mean': scaler['mean'], 'scale': scaler['scale']},
              'layers': [*ENCODER_UNITS, BOTTLENECK_UNITS, *reversed(ENCODER_UNITS), len(SENSORS)],
              'hidden_activation': 'relu', 'bottleneck_activation': 'linear', 'output_activation': 'linear',
              'gaussian_noise_std': NOISE_STD, 'loss': 'Mean squared error against the clean input',
              'optimiser': 'Adam', 'learning_rate': LEARNING_RATE, 'batch_size': BATCH_SIZE,
              'max_epochs': MAX_EPOCHS, 'early_stopping_patience': PATIENCE, 'random_state': SEED,
              'training_rows': len(train_scores), 'fitted_rows': int(len(train_scores) * (1 - MONITOR_FRACTION)),
              'early_stopping_rows': 'Last 15% of the training period by time; no reported failures',
              'epochs_run': len(history), 'restored_epoch': int(restored.epoch),
              'clean_monitor_loss': float(restored.clean_monitor_loss),
              'score': 'Mean squared reconstruction error over the seven sensors',
              'threshold': float(threshold), 'threshold_training_quantile': quantile,
              'reference_quantile': REFERENCE_QUANTILE,
              'reference_threshold': float(np.quantile(train_scores, REFERENCE_QUANTILE)),
              'rule': 'anomaly score > threshold', 'candidate_quantiles': QUANTILES,
              'selection_split': 'validation', 'selection_objective': 'Timestamp F1 against reference-window proxy labels',
              'tie_break': 'Higher precision, then larger threshold',
              'frozen_before_test_load': True, 'frozen_at': datetime.now().astimezone().isoformat(),
              'train_end': '2020-04-17 23:59:59', 'validation_end': '2020-05-31 23:59:59', 'point_adjustment': False}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    settings_path, network_path = output_dir / 'denoising_autoencoder_model.json', output_dir / 'denoising_autoencoder.keras'
    settings_path.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding='utf-8')
    model.save(network_path)
    baseline.write_csv(history, output_dir / 'training_history.csv')
    baseline.write_csv(search, output_dir / 'validation_threshold_search.csv')
    return params, {'settings': baseline.sha256_file(settings_path), 'network': baseline.sha256_file(network_path)}


def evaluate_sets(frames: dict[str, pd.DataFrame], errors: dict[str, np.ndarray], params: dict, windows: list[dict],
                  output_dir: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions, episodes_all, metric_rows, burden_rows, events_all, sensor_rows = {}, [], [], [], [], []
    for split in [name for name in baseline.SPLITS if name in frames]:
        pred, episodes = baseline.build_alert_episodes(score_frame(frames[split], errors[split], params['threshold']))
        predictions[split] = pred
        episodes_all.append(episodes)
        baseline.write_csv(pred, Path(output_dir) / f'denoising_autoencoder_{split}_predictions.csv.gz')
        scores = pred.anomaly_score.to_numpy()
        for label, threshold, quantile, values in [
                (SELECTED, params['threshold'], params['threshold_training_quantile'], scores),
                (REFERENCE, params['reference_threshold'], REFERENCE_QUANTILE, scores),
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
        for flag, mask in [(False, ~inside), (True, inside)]:
            if mask.any():
                sensor_rows.append({'split': split, 'inside_reference_window': flag, 'observations': int(mask.sum()),
                                    **dict(zip(SENSORS, errors[split][mask].mean(axis=0, dtype='float64')))})
        if split != 'train':
            events_all.append(baseline.event_summary(pred, windows))
    episodes = pd.concat(episodes_all, ignore_index=True)
    metrics, burden, sensor_table = pd.DataFrame(metric_rows), pd.DataFrame(burden_rows), pd.DataFrame(sensor_rows)
    events = pd.concat(events_all, ignore_index=True)
    for name, table in [('model_comparison_metrics', metrics), ('alert_episodes', episodes), ('alert_burden', burden),
                        ('failure_event_evaluation', events), ('sensor_error_summary', sensor_table)]:
        baseline.write_csv(table, Path(output_dir) / f'{name}.csv')
    return predictions, metrics, episodes, burden, events, sensor_table


def seed_stability(frames: dict[str, pd.DataFrame], values: dict[str, np.ndarray], primary_errors: dict[str, np.ndarray],
                   primary_epochs: int, windows: list[dict], seeds=STABILITY_SEEDS) -> pd.DataFrame:
    """Repeat the frozen procedure with other seeds to show run-to-run spread; never used for selection."""
    evaluated = [name for name in ['validation', 'test'] if name in frames]
    rows = []
    for seed in [SEED, *seeds]:
        if seed == SEED:
            scores, epochs = {name: row_scores(primary_errors[name]) for name in values}, primary_epochs
        else:
            model, history = fit_autoencoder(values['train'], seed)
            scores, epochs = {name: row_scores(sensor_errors(model, values[name])) for name in values}, len(history)
            print(f'Seed {seed}: {epochs} epochs.', flush=True)
        threshold, quantile, _ = select_threshold(scores['train'], scores['validation'],
                                                  frames['validation'].reported_failure_reference)
        row = {'seed': seed, 'primary_model': seed == SEED, 'epochs_run': epochs, 'threshold_training_quantile': quantile}
        for name in evaluated:
            metric = baseline.point_metrics(frames[name].reported_failure_reference, scores[name], threshold)
            row.update({f'{name}_{key}': metric[key] for key in ['precision', 'recall', 'f1', 'average_precision_AP']})
            inside = [frames[name].timestamp.between(w['Start'], w['End'], inclusive='both').to_numpy() for w in windows]
            inside = [mask for mask in inside if mask.any()]
            row[f'{name}_events_detected'] = sum(bool((scores[name][mask] > threshold).any()) for mask in inside)
            row[f'{name}_events'] = len(inside)
        rows.append(row)
    return pd.DataFrame(rows)


def compare_models(metrics: pd.DataFrame, other_metrics: list[Path], output_dir: Path) -> pd.DataFrame:
    """Put the saved rows of the other models beside this one; all use the same observations."""
    columns = ['model', 'split', 'observations', 'reference_positive_rows', 'alert_rows', 'tp', 'fp', 'fn',
               'precision', 'recall', 'f1', 'accuracy', 'average_precision_AP', 'outside_reference_alert_rate']
    tables = [pd.read_csv(path) for path in other_metrics if Path(path).is_file()] + [metrics]
    table = pd.concat([t.loc[t.model.str.endswith(' selected') & t['split'].ne('train'), columns] for t in tables],
                      ignore_index=True)
    table = table.sort_values('split', ascending=False, kind='stable').reset_index(drop=True)
    baseline.write_csv(table, Path(output_dir) / 'comparison_with_other_models.csv')
    return table


def make_figures(frames: dict, predictions: dict, params: dict, search: pd.DataFrame, history: pd.DataFrame,
                 metrics: pd.DataFrame, sensor_table: pd.DataFrame, windows: list[dict], output_dir: Path) -> list[Path]:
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
    ax.plot(history.epoch, history.noisy_input_fit_loss, color='#326a9f', marker='o', markersize=4, label='Fitted rows, noisy input')
    ax.plot(history.epoch, history.clean_monitor_loss, color='#b24b35', marker='s', markersize=4, label='Held-back training rows, clean input')
    ax.axvline(params['restored_epoch'], linestyle='--', color='black', label=f"Restored weights: epoch {params['restored_epoch']}")
    ax.set(xlabel='Epoch', ylabel='Mean squared reconstruction error', yscale='log', title='Training history; no failure period is used')
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, 'training_history.png')

    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    position = np.arange(len(search))
    # Colour-blind-safe trio; markers repeat the identity without relying on colour.
    for metric, colour, marker in zip(['precision', 'recall', 'f1'], ['#2a78d6', '#eb6834', '#1baf7a'], ['o', 's', '^']):
        ax.plot(position, search[metric], color=colour, marker=marker, markersize=4, label=metric)
    ax.axvline(position[search.selected.to_numpy()][0], linestyle='--', color='black', label=f'Selected: {quantile * 100:g}th percentile')
    ax.set_xticks(position, [f'{q * 100:g}' for q in search.training_quantile], rotation=60)
    ax.set(xlabel='Threshold as a percentile of training-row scores (candidates are not evenly spaced)',
           ylabel='Proxy-label metric', ylim=(-.02, 1.02), title='Threshold selection on validation data only')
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

    held_out = sensor_table.loc[sensor_table['split'].eq('test')].set_index('inside_reference_window')[SENSORS]
    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    rows = np.arange(len(SENSORS))
    ax.hlines(rows, held_out.loc[False], held_out.loc[True], color='grey', linewidth=1)
    ax.scatter(held_out.loc[False], rows, color='#326a9f', marker='o', s=50, zorder=3, label='Outside reported windows')
    ax.scatter(held_out.loc[True], rows, color='#b24b35', marker='s', s=50, zorder=3, label='Inside reported windows')
    ax.set_yticks(rows, SENSORS)
    ax.invert_yaxis()
    ax.set(xscale='log', xlabel='Mean squared reconstruction error (squared training standard deviations, log scale)',
           title='Held-out test: which sensors are reconstructed worse during reported failures')
    ax.legend()
    ax.grid(axis='x', alpha=.2)
    save(fig, 'test_sensor_reconstruction_error.png')

    test = predictions['test']
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout='constrained')
    hourly = test.set_index('timestamp').anomaly_score.resample('1h').max()
    axes[0].plot(hourly.index, hourly.values, linewidth=.8, color='#326a9f', label='Hourly maximum score (plot only)')
    axes[0].axhline(threshold, color='black', linestyle='--', label=f'Threshold {threshold:.3g}')
    daily = test.set_index('timestamp').is_anomaly.resample('1D').mean()
    axes[1].plot(daily.index, daily.values * 100, marker='.', color='#b24b35', label='Daily fraction of observed rows flagged')
    for window in windows:
        if pd.Timestamp(window['Start']) >= pd.Timestamp('2020-06-01'):
            for ax in axes:
                ax.axvspan(pd.Timestamp(window['Start']), pd.Timestamp(window['End']), alpha=.18, color='red')
    axes[0].set(ylabel='Reconstruction error (log scale)', yscale='log', title='Held-out test timeline; red shading = reported failure periods')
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
        context = frames['test'].timestamp.between(start - pd.Timedelta(hours=2), end + pd.Timedelta(hours=2))
        raw = frames['test'].loc[context]
        pred = test.loc[context.to_numpy()]
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True, layout='constrained')
        for _, segment in pred.groupby('segment_id', sort=False):
            axes[0].plot(segment.timestamp, segment.anomaly_score, color='#326a9f', linewidth=.8)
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
                   hashes: dict, input_hashes: dict, data_dir: Path, metadata: dict, output_dir: Path) -> pd.DataFrame:
    checks = []
    def check(name, passed, detail):
        checks.append({'Check': name, 'Passed': bool(passed), 'Detail': str(detail)})
    settings_path, network_path = Path(output_dir) / 'denoising_autoencoder_model.json', Path(output_dir) / 'denoising_autoencoder.keras'
    restored = json.loads(settings_path.read_text())
    model = keras.saving.load_model(network_path)
    scaler = json.loads((Path(data_dir) / 'scaler_parameters.json').read_text())
    check('Frozen settings unchanged during test evaluation', baseline.sha256_file(settings_path) == hashes['settings'], hashes['settings'])
    check('Frozen network unchanged during test evaluation', baseline.sha256_file(network_path) == hashes['network'], hashes['network'])
    check('Only seven analogue sensors are model inputs', restored['features'] == SENSORS and model.input_shape == (None, len(SENSORS)), SENSORS)
    check('Threshold selected using validation only', restored['selection_split'] == 'validation' and restored['frozen_before_test_load'], restored['threshold'])
    check('Input scaling matches preprocessing scaler', np.allclose(restored['input_scaling']['mean'], scaler['mean'], atol=1e-12, rtol=0)
          and np.allclose(restored['input_scaling']['scale'], scaler['scale'], atol=1e-12, rtol=0), 'Training-period mean and standard deviation')
    check('Network fitted on training rows only', restored['training_rows'] == len(frames['train']) == 562564
          and frames['train']['split'].eq('train').all(), restored['training_rows'])
    check('Training inputs are standardised', np.allclose(values['train'].mean(axis=0, dtype='float64'), 0, atol=1e-4)
          and np.allclose(values['train'].std(axis=0, dtype='float64'), 1, atol=1e-4), 'Mean 0 and standard deviation 1, tolerance 1e-4')
    manifest = {}
    for line in (Path(data_dir) / 'checksums.sha256').read_text().splitlines():
        digest, filename = line.split('  ', 1)
        manifest[filename] = digest
    for split in baseline.SPLITS:
        pred, source = predictions[split], frames[split]
        check(f'{split} row counts preserved', len(pred) == len(source) == len(values[split]), len(pred))
        reloaded = pd.read_csv(Path(output_dir) / f'denoising_autoencoder_{split}_predictions.csv.gz',
                               parse_dates=['timestamp'], float_precision='round_trip')
        same = list(reloaded.columns) == list(pred.columns) and len(reloaded) == len(pred)
        if same:
            same = all(np.array_equal(reloaded[column].to_numpy(), pred[column].to_numpy()) for column in pred)
        check(f'{split} saved predictions match all rows', same, f'All {len(pred.columns)} columns')
        check(f'{split} reloaded network reproduces scores', np.array_equal(row_scores(sensor_errors(model, values[split])), pred.anomaly_score.to_numpy()), len(pred))
        changed_reference = source.copy()
        changed_reference['reported_failure_reference'] = ~changed_reference['reported_failure_reference']
        check(f'{split} inputs ignore reference labels', np.array_equal(standardise(changed_reference, scaler), values[split]),
              'Reference flag inverted; model inputs unchanged')
        row = metrics.loc[metrics.model.eq(SELECTED) & metrics['split'].eq(split)].iloc[0]
        check(f'{split} confusion counts sum to rows', int(row.tn + row.fp + row.fn + row.tp) == len(pred), len(pred))
        check(f'{split} input file unchanged', baseline.sha256_file(Path(data_dir) / metadata['data_files'][split]) == input_hashes[split], input_hashes[split])
        check(f'{split} input matches verified preprocessing manifest', input_hashes[split] == manifest[metadata['data_files'][split]], 'SHA-256 matches prior exported data')
    check('Four reference events evaluated once', len(events) == 4 and events.failure.is_unique, len(events))
    check('Two held-out reference events evaluated', int(events['split'].eq('test').sum()) == 2, 'Failure 3 and Failure 4')
    check('Timestamp recall uses original point flags', not restored['point_adjustment'], 'No whole-window positive replacement')
    results = pd.DataFrame(checks)
    baseline.write_csv(results, Path(output_dir) / 'denoising_autoencoder_verification.csv')
    if not results.Passed.all():
        raise AssertionError(results.loc[~results.Passed].to_string(index=False))
    return results


def run_autoencoder(data_dir: Path, output_dir: Path, other_metrics: list[Path], validation_only: bool = False) -> dict:
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'metropt_baseline_matplotlib'))
    meta = json.loads((data_dir / 'preprocessing_metadata.json').read_text())
    scaler = json.loads((data_dir / 'scaler_parameters.json').read_text())
    input_hashes = {name: baseline.sha256_file(data_dir / meta['data_files'][name]) for name in baseline.SPLITS}
    frames = {name: baseline.read_split(data_dir, name, meta) for name in ['train', 'validation']}
    values = {name: standardise(frame, scaler) for name, frame in frames.items()}
    model, history = fit_autoencoder(values['train'])
    errors = {name: sensor_errors(model, array) for name, array in values.items()}
    train_scores = row_scores(errors['train'])
    threshold, quantile, search = select_threshold(train_scores, row_scores(errors['validation']),
                                                   frames['validation'].reported_failure_reference)
    params, hashes = freeze_model(model, threshold, quantile, train_scores, history, search, scaler, output_dir)
    print(f"Trained {params['epochs_run']} epochs; restored epoch {params['restored_epoch']}.", flush=True)
    print(f'Frozen validation-selected threshold={threshold:.4g} ({quantile * 100:g}th percentile of training rows).', flush=True)
    shown = ['model', 'split', 'precision', 'recall', 'f1', 'accuracy', 'average_precision_AP']
    if validation_only:
        _, metrics, *_ = evaluate_sets(frames, errors, params, meta['failure_windows'], output_dir)
        print(metrics.loc[metrics['split'].eq('validation'), shown].to_string(index=False), flush=True)
        print('Stopped before the held-out test split was read.', flush=True)
        return {'threshold': threshold, 'threshold_training_quantile': quantile, 'test_evaluated': False}
    print('Loading held-out test now.', flush=True)
    frames['test'] = baseline.read_split(data_dir, 'test', meta)
    values['test'] = standardise(frames['test'], scaler)
    errors['test'] = sensor_errors(model, values['test'])
    predictions, metrics, episodes, burden, events, sensor_table = evaluate_sets(frames, errors, params, meta['failure_windows'], output_dir)
    stability = seed_stability(frames, values, errors, params['epochs_run'], meta['failure_windows'])
    baseline.write_csv(stability, output_dir / 'seed_stability.csv')
    comparison = compare_models(metrics, other_metrics, output_dir)
    figures = make_figures(frames, predictions, params, search, history, metrics, sensor_table, meta['failure_windows'], output_dir)
    checks = verify_results(frames, values, errors, predictions, metrics, events, hashes, input_hashes, data_dir, meta, output_dir)
    summary = {'threshold': threshold, 'threshold_training_quantile': quantile, 'test_evaluated': True,
               'input_directory': str(data_dir.resolve()), 'input_sha256': input_hashes,
               'model_sha256_before_test': hashes, 'checks_passed': int(checks.Passed.sum()),
               'label_policy': 'Reported-window proxy labels; neither confirmed normal nor complete anomaly labels',
               'episode_ids': 'Local to each split; join using split and alert_episode_id',
               'models_compared': sorted(comparison.model.unique()),
               'versions': {'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__,
                            'scikit_learn': sklearn.__version__, 'keras': keras.__version__,
                            'keras_backend': keras.backend.backend(), 'torch': torch.__version__,
                            'device': os.environ['KERAS_TORCH_DEVICE']},
               'figures': [p.name for p in figures]}
    (output_dir / 'denoising_autoencoder_metadata.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(metrics.loc[metrics['split'].eq('test'), shown].to_string(index=False), flush=True)
    return summary


if __name__ == '__main__':
    root = REPO_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=root / 'data/processed')
    parser.add_argument('--output-dir', type=Path, default=root / 'results/latest/denoising_autoencoder')
    parser.add_argument('--other-metrics', type=Path, nargs='*',
                        default=[root / 'results/latest/model_comparison_metrics.csv',
                                 root / 'results/latest/isolation_forest/model_comparison_metrics.csv'])
    parser.add_argument('--validation-only', action='store_true', help='Stop before the held-out test split is read.')
    args = parser.parse_args()
    run_autoencoder(args.data_dir, args.output_dir, args.other_metrics, args.validation_only)

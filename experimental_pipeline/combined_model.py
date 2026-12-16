"""Combined model: the refined Isolation Forest and the refined Denoising Autoencoder together.

Both component scores are recomputed from their frozen models (hash-checked) and turned into
their percentile among the training records, so they share a 0-1 scale. Three ways of merging
the two percentiles (mean, maximum, minimum) are compared on the validation split, each with
its threshold chosen by the same rule as every other model; the test split is scored once.
An "either model alerts" rule at each model's own threshold is reported beside it as a reference.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import pickle
import platform
import tempfile

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from implemented_pipeline.training import denoising_autoencoder as dae
import DAE_tune_version2 as dref
from implemented_pipeline.training import fixed_threshold_baseline as baseline
import IF_tune_version1 as forest
import IF_tune_version2 as iref

RULES = {'mean': lambda a, b: (a + b) / 2, 'maximum': np.maximum, 'minimum': np.minimum}
SELECTED = 'Combined selected'
REFERENCE = f'Combined train {dae.REFERENCE_QUANTILE:.0%}'
EITHER = 'Either model alerts'


def load_components(results_dir: Path) -> dict:
    """Load both frozen refined models, refusing any file that changed after its own run."""
    results_dir = Path(results_dir)
    folder = results_dir / 'isolation_forest_refined'
    settings_path, forest_path = folder / 'isolation_forest_refined_model.json', folder / 'isolation_forest_refined_model.pkl'
    if not forest_path.is_file():
        raise FileNotFoundError('Run IF_tune_version2.py first.')
    recorded = json.loads((folder / 'isolation_forest_refined_metadata.json').read_text())['model_sha256_before_test']
    if baseline.sha256_file(settings_path) != recorded['settings'] or baseline.sha256_file(forest_path) != recorded['forest']:
        raise ValueError('The refined Isolation Forest files differ from the ones its run froze.')
    with forest_path.open('rb') as f:
        forest_model = pickle.load(f)
    folder = results_dir / 'denoising_autoencoder_refined'
    dae_settings_path = folder / 'denoising_autoencoder_refined_model.json'
    if not dae_settings_path.is_file():
        raise FileNotFoundError('Run DAE_tune_version2.py first.')
    recorded_settings = json.loads((folder / 'denoising_autoencoder_refined_metadata.json').read_text())['settings_sha256_before_test']
    if baseline.sha256_file(dae_settings_path) != recorded_settings:
        raise ValueError('The refined Denoising Autoencoder settings differ from the ones its run froze.')
    network, network_hash = dref.load_initial_network(results_dir / 'denoising_autoencoder')
    return {'forest': forest_model, 'forest_params': json.loads(settings_path.read_text()),
            'forest_hashes': recorded, 'network': network, 'network_sha256': network_hash,
            'dae_params': json.loads(dae_settings_path.read_text()), 'dae_settings_sha256': recorded_settings}


def component_scores(frame: pd.DataFrame, components: dict, scaler: dict) -> dict:
    """Each record's refined Isolation Forest and refined autoencoder scores, plus its cycle's end."""
    forest_params, dae_params = components['forest_params'], components['dae_params']
    cycle_frame, row_frame = iref.recut_cycles(frame, forest_params['max_bridged_gap_seconds'])
    cycles = forest.build_cycles(cycle_frame)
    cycles['anomaly_score'] = iref.cycle_scores(components['forest'], cycles, forest_params['features'])
    position = forest.row_positions(row_frame, cycles)
    errors = dae.sensor_errors(components['network'], dae.standardise(frame, scaler))
    return {'forest': cycles['anomaly_score'].to_numpy()[position],
            'cycle_end': cycles['end'].to_numpy()[position],
            'autoencoder': dref.smooth(frame, dae.row_scores(errors), dae_params['window_minutes'])}


def percentile(train_values: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Share of training records with a score at or below each value (0 to 1)."""
    ordered = np.sort(np.asarray(train_values, dtype=float))
    return np.searchsorted(ordered, values, side='right') / len(ordered)


def to_percentiles(scores: dict, train_scores: dict) -> dict:
    return {name: {'forest': percentile(train_scores['forest'], part['forest']),
                   'autoencoder': percentile(train_scores['autoencoder'], part['autoencoder'])}
            for name, part in scores.items()}


def either_alerts(part: dict, components: dict) -> np.ndarray:
    return ((part['forest'] > components['forest_params']['threshold'])
            | (part['autoencoder'] > components['dae_params']['threshold'])).astype(float)


def search_rules(frames: dict, scores: dict, shares: dict, components: dict, windows: list[dict]) -> tuple[str, float, float, pd.DataFrame, pd.DataFrame]:
    """Threshold per rule with the usual validation rule, then the rule with the best validation F1."""
    reference = frames['validation'].reported_failure_reference
    def events_detected(values, threshold):
        masks = [frames['validation'].timestamp.between(w['Start'], w['End'], inclusive='both').to_numpy() for w in windows]
        return sum(bool((values[mask] > threshold).any()) for mask in masks if mask.any())
    rows, tables = [], {}
    for rule, merge in RULES.items():
        train = merge(shares['train']['forest'], shares['train']['autoencoder'])
        validation = merge(shares['validation']['forest'], shares['validation']['autoencoder'])
        threshold, quantile, table = dae.select_threshold(train, validation, reference)
        tables[rule] = table
        metric = baseline.point_metrics(reference, validation, threshold)
        rows.append({'model': f'Combined, {rule}', 'rule': rule, 'selectable': True, 'threshold': threshold,
                     'training_quantile': quantile,
                     **{key: metric[key] for key in ['precision', 'recall', 'f1', 'average_precision_AP', 'alert_rows']},
                     'alert_episodes': dref.count_episodes(frames['validation'], validation, threshold),
                     'events_detected': events_detected(validation, threshold)})
    # References, not selectable: each component alone and "either model alerts", all at their frozen thresholds.
    for name, values, threshold in [
            ('Isolation Forest (refined) alone', scores['validation']['forest'], components['forest_params']['threshold']),
            ('Denoising Autoencoder (refined) alone', scores['validation']['autoencoder'], components['dae_params']['threshold']),
            (EITHER, either_alerts(scores['validation'], components), .5)]:
        metric = baseline.point_metrics(reference, values, threshold)
        rows.append({'model': name, 'rule': None, 'selectable': False, 'threshold': threshold, 'training_quantile': None,
                     **{key: metric[key] for key in ['precision', 'recall', 'f1', 'average_precision_AP', 'alert_rows']},
                     'alert_episodes': dref.count_episodes(frames['validation'], values, threshold),
                     'events_detected': events_detected(values, threshold)})
    table = pd.DataFrame(rows)
    best = table.loc[table.selectable].sort_values(['f1', 'precision'], ascending=[False, False]).iloc[0]
    table['selected'] = table['model'].eq(best['model'])
    return best['rule'], float(best['threshold']), float(best['training_quantile']), table, tables[best['rule']]


def freeze_settings(rule: str, threshold: float, quantile: float, components: dict, train_scores: dict,
                    combined_train: np.ndarray, search: pd.DataFrame, threshold_search: pd.DataFrame,
                    output_dir: Path) -> tuple[dict, str]:
    params = {'model': 'Combined', 'components': ['Isolation Forest (refined)', 'Denoising Autoencoder (refined)'],
              'component_files': {'isolation_forest_refined': components['forest_hashes'],
                                  'denoising_autoencoder_network': components['network_sha256'],
                                  'denoising_autoencoder_refined_settings': components['dae_settings_sha256']},
              'scaling': 'Each component score becomes its percentile among the training records',
              'training_records': len(train_scores['forest']), 'rule': rule, 'candidate_rules': list(RULES),
              'score': f'{rule} of the two training percentiles', 'threshold': float(threshold),
              'threshold_training_quantile': quantile, 'reference_quantile': dae.REFERENCE_QUANTILE,
              'reference_threshold': float(np.quantile(combined_train, dae.REFERENCE_QUANTILE)),
              'candidate_quantiles': dae.QUANTILES, 'selection_split': 'validation',
              'selection_objective': 'Timestamp F1 against reference-window proxy labels: threshold per rule, then rule',
              'tie_break': 'Higher precision', 'frozen_before_test_load': True,
              'frozen_at': datetime.now().astimezone().isoformat(),
              'score_timing': 'The Isolation Forest part is known when its cycle ends; under the maximum rule the autoencoder part alone can alert at once',
              'train_end': '2020-04-17 23:59:59', 'validation_end': '2020-05-31 23:59:59', 'point_adjustment': False}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / 'combined_model.json'
    path.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding='utf-8')
    baseline.write_csv(search, output_dir / 'validation_rule_search.csv')
    baseline.write_csv(threshold_search, output_dir / 'validation_threshold_search.csv')
    np.savez_compressed(output_dir / 'training_score_reference.npz', forest=np.sort(train_scores['forest']),
                        autoencoder=np.sort(train_scores['autoencoder']))
    return params, baseline.sha256_file(path)


def score_frame(frame: pd.DataFrame, part: dict, share: dict, params: dict) -> pd.DataFrame:
    result = frame[baseline.CONTEXT_COLUMNS].copy().reset_index(drop=True)
    result['forest_percentile'] = share['forest']
    result['autoencoder_percentile'] = share['autoencoder']
    result['anomaly_score'] = RULES[params['rule']](share['forest'], share['autoencoder'])
    result['is_anomaly'] = result['anomaly_score'].gt(params['threshold'])
    result['driver'] = np.where(share['forest'] >= share['autoencoder'], 'Isolation Forest', 'Denoising Autoencoder')
    # When the alert could really be raised: the forest part waits for its cycle to end.
    alone = (params['rule'] == 'maximum') & (share['autoencoder'] > params['threshold'])
    result['alert_available_at'] = np.where(alone, result['timestamp'].to_numpy(), part['cycle_end'])
    return result


def add_alert_timing(events: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for event in events.itertuples():
        inside = pred.loc[pred.timestamp.between(event.start, event.end, inclusive='both') & pred.is_anomaly]
        available = inside['alert_available_at'].min() if len(inside) else pd.NaT
        rows.append({'first_alert_available_at': available,
                     'alert_available_delay_minutes': float((available - event.start).total_seconds() / 60) if len(inside) else None,
                     'alert_available_before_window_end': bool(len(inside) and available <= event.end)})
    return pd.concat([events, pd.DataFrame(rows, index=events.index)], axis=1)


def evaluate_sets(frames: dict, scores: dict, shares: dict, params: dict, components: dict, windows: list[dict],
                  output_dir: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions, episodes_all, metric_rows, burden_rows, events_all = {}, [], [], [], []
    for split in [name for name in baseline.SPLITS if name in frames]:
        rows = score_frame(frames[split], scores[split], shares[split], params)
        pred, episodes = baseline.build_alert_episodes(rows.rename(columns={'driver': 'top_sensor'}))
        pred = pred.rename(columns={'top_sensor': 'driver'})
        episodes = episodes.rename(columns={'top_sensor_at_peak': 'driver_at_peak'})
        predictions[split] = pred
        episodes_all.append(episodes)
        baseline.write_csv(pred, Path(output_dir) / f'combined_{split}_predictions.csv.gz')
        for label, threshold, quantile, values in [
                (SELECTED, params['threshold'], params['threshold_training_quantile'], pred.anomaly_score.to_numpy()),
                (REFERENCE, params['reference_threshold'], dae.REFERENCE_QUANTILE, pred.anomaly_score.to_numpy()),
                (EITHER, .5, None, either_alerts(scores[split], components)),
                ('Always normal', 1., None, np.zeros(len(pred)))]:
            row = baseline.point_metrics(pred.reported_failure_reference, values, threshold)
            metric_rows.append({'model': label, 'split': split, 'threshold': threshold if label != 'Always normal' else None,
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
            'alert_rows_driven_by_forest': int((pred.is_anomaly & pred.driver.eq('Isolation Forest')).sum()),
        })
        if split != 'train':
            events_all.append(add_alert_timing(baseline.event_summary(pred, windows), pred))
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
               ('Isolation Forest (refined)', results_dir / 'isolation_forest_refined', 'Isolation Forest selected'),
               ('Denoising Autoencoder (initial)', results_dir / 'denoising_autoencoder', 'Denoising Autoencoder selected'),
               ('Denoising Autoencoder (refined)', results_dir / 'denoising_autoencoder_refined', 'Denoising Autoencoder refined'),
               ('Combined', Path(output_dir), SELECTED)]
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


def make_figures(frames: dict, predictions: dict, params: dict, search: pd.DataFrame, metrics: pd.DataFrame,
                 windows: list[dict], output_dir: Path) -> list[Path]:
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
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True, layout='constrained')
    position = np.arange(len(search))[::-1]
    colours = np.where(search.selected, '#b24b35', np.where(search.selectable, '#326a9f', '#a0a0a0'))
    for ax, column, label in [(axes[0], 'f1', 'Validation F1'), (axes[1], 'alert_episodes', 'Validation alert episodes')]:
        ax.hlines(position, 0, search[column], color='#d0d0d0', linewidth=1)
        ax.scatter(search[column], position, color=colours, s=60, zorder=3)
        for y, value in zip(position, search[column]):
            ax.text(value, y + .28, f'{value:.3f}' if column == 'f1' else f'{int(value)}', ha='center', fontsize=9,
                    color='var(--cds-text-primary)' if False else '#333333')
        ax.set(xlabel=label)
        ax.grid(axis='x', alpha=.2)
    axes[0].set_xlim(0, 1)
    axes[0].set_yticks(position, search.model)
    fig.suptitle('Merging rule chosen on validation data only (red = selected, grey = reference, not selectable)')
    save(fig, 'validation_rule_selection.png')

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
    axes[0].plot(hourly.index, hourly.values, linewidth=.8, color='#326a9f', label='Hourly maximum combined score (plot only)')
    axes[0].axhline(threshold, color='black', linestyle='--', label=f'Threshold {threshold:.4f}')
    daily = test.set_index('timestamp').is_anomaly.resample('1D').mean()
    axes[1].plot(daily.index, daily.values * 100, marker='.', color='#b24b35', label='Daily fraction of observed rows flagged')
    for window in windows:
        if pd.Timestamp(window['Start']) >= pd.Timestamp('2020-06-01'):
            for ax in axes:
                ax.axvspan(pd.Timestamp(window['Start']), pd.Timestamp(window['End']), alpha=.18, color='red')
    axes[0].set(ylabel='Combined score (training percentile)', title='Held-out test timeline; red shading = reported failure periods')
    axes[1].set(ylabel='Observed rows flagged (%)', xlabel='Timestamp')
    for ax in axes:
        ax.legend(loc='lower right')
        ax.grid(alpha=.2)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    save(fig, 'test_score_timeline.png')

    for window in windows:
        start, end = pd.Timestamp(window['Start']), pd.Timestamp(window['End'])
        if start < pd.Timestamp('2020-06-01'):
            continue
        context = frames['test'].timestamp.between(start - pd.Timedelta(hours=2), end + pd.Timedelta(hours=2)).to_numpy()
        raw, pred = frames['test'].loc[context], test.loc[context]
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True, layout='constrained')
        for j, (_, segment) in enumerate(pred.groupby('segment_id', sort=False)):
            axes[0].plot(segment.timestamp, segment.anomaly_score, color='#326a9f', linewidth=1.2, label='Combined score' if j == 0 else None)
            axes[1].plot(segment.timestamp, segment.forest_percentile, color='#326a9f', linewidth=1.2,
                         label='Isolation Forest (refined) percentile' if j == 0 else None)
            axes[1].plot(segment.timestamp, segment.autoencoder_percentile, color='#b24b35', linewidth=1.2, linestyle='--',
                         label='Denoising Autoencoder (refined) percentile' if j == 0 else None)
        flagged = pred.loc[pred.is_anomaly]
        axes[0].scatter(flagged.timestamp, flagged.anomaly_score, s=5, alpha=.5, color='#c14343', label='Alert observations')
        axes[0].axhline(threshold, color='black', linestyle='--', label=f'Threshold {threshold:.4f}')
        axes[0].set(ylabel='Combined score', title=f"{window['Failure']} — held-out test; 2-hour context on each side")
        axes[1].set(ylabel='Training percentile')
        for ax in axes[:2]:
            ax.legend(loc='lower left')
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


def verify_results(frames: dict, scores: dict, predictions: dict, metrics: pd.DataFrame, events: pd.DataFrame,
                   settings_hash: str, input_hashes: dict, data_dir: Path, results_dir: Path, metadata: dict,
                   output_dir: Path) -> pd.DataFrame:
    checks = []
    def check(name, passed, detail):
        checks.append({'Check': name, 'Passed': bool(passed), 'Detail': str(detail)})
    settings_path = Path(output_dir) / 'combined_model.json'
    restored = json.loads(settings_path.read_text())
    components = load_components(results_dir)
    scaler = json.loads((Path(data_dir) / 'scaler_parameters.json').read_text())
    check('Frozen settings unchanged during test evaluation', baseline.sha256_file(settings_path) == settings_hash, settings_hash)
    check('Component models are the frozen refined models', restored['component_files']['isolation_forest_refined'] == components['forest_hashes']
          and restored['component_files']['denoising_autoencoder_network'] == components['network_sha256'], 'Hashes match both runs')
    check('Rule and threshold chosen on validation only', restored['selection_split'] == 'validation'
          and restored['frozen_before_test_load'], f"{restored['rule']}, {restored['threshold']:.6g}")
    check('Percentiles use training records only', restored['training_records'] == len(frames['train']) == 562564, restored['training_records'])
    saved = {'forest': (Path(results_dir) / 'isolation_forest_refined', 'isolation_forest_{}_predictions.csv.gz'),
             'autoencoder': (Path(results_dir) / 'denoising_autoencoder_refined', 'denoising_autoencoder_refined_{}_predictions.csv.gz')}
    manifest = {}
    for line in (Path(data_dir) / 'checksums.sha256').read_text().splitlines():
        digest, filename = line.split('  ', 1)
        manifest[filename] = digest
    for split in baseline.SPLITS:
        pred, source = predictions[split], frames[split]
        check(f'{split} row counts preserved', len(pred) == len(source), len(pred))
        for part, (folder, pattern) in saved.items():
            other = pd.read_csv(folder / pattern.format(split), usecols=['timestamp', 'anomaly_score'],
                                parse_dates=['timestamp'], float_precision='round_trip')
            same = np.array_equal(other.timestamp.to_numpy(), pred.timestamp.to_numpy()) and np.array_equal(other.anomaly_score.to_numpy(), scores[split][part])
            check(f'{split} {part} scores match its own saved predictions', same, f'{len(other):,} records')
        reloaded = pd.read_csv(Path(output_dir) / f'combined_{split}_predictions.csv.gz',
                               parse_dates=['timestamp', 'alert_available_at'], float_precision='round_trip')
        same = list(reloaded.columns) == list(pred.columns) and len(reloaded) == len(pred)
        if same:
            same = all(np.array_equal(reloaded[column].to_numpy(), pred[column].to_numpy()) for column in pred)
        check(f'{split} saved predictions match all rows', same, f'All {len(pred.columns)} columns')
        changed = source.copy()
        changed['reported_failure_reference'] = ~changed['reported_failure_reference']
        rescored = component_scores(changed, components, scaler)
        check(f'{split} scores ignore reference labels', np.array_equal(rescored['forest'], scores[split]['forest'])
              and np.array_equal(rescored['autoencoder'], scores[split]['autoencoder']), 'Reference flag inverted; both scores unchanged')
        row = metrics.loc[metrics.model.eq(SELECTED) & metrics['split'].eq(split)].iloc[0]
        check(f'{split} confusion counts sum to rows', int(row.tn + row.fp + row.fn + row.tp) == len(pred), len(pred))
        check(f'{split} input file unchanged', baseline.sha256_file(Path(data_dir) / metadata['data_files'][split]) == input_hashes[split], input_hashes[split])
        check(f'{split} input matches verified preprocessing manifest', input_hashes[split] == manifest[metadata['data_files'][split]], 'SHA-256 matches prior exported data')
    check('Four reference events evaluated once', len(events) == 4 and events.failure.is_unique, len(events))
    check('Two held-out reference events evaluated', int(events['split'].eq('test').sum()) == 2, 'Failure 3 and Failure 4')
    check('Timestamp recall uses original point flags', not restored['point_adjustment'], 'No whole-window positive replacement')
    results = pd.DataFrame(checks)
    baseline.write_csv(results, Path(output_dir) / 'combined_verification.csv')
    if not results.Passed.all():
        raise AssertionError(results.loc[~results.Passed].to_string(index=False))
    return results


def run_combined(data_dir: Path, output_dir: Path, results_dir: Path, validation_only: bool = False) -> dict:
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'metropt_baseline_matplotlib'))
    meta = json.loads((data_dir / 'preprocessing_metadata.json').read_text())
    scaler = json.loads((data_dir / 'scaler_parameters.json').read_text())
    windows = meta['failure_windows']
    input_hashes = {name: baseline.sha256_file(data_dir / meta['data_files'][name]) for name in baseline.SPLITS}
    components = load_components(results_dir)
    frames = {name: baseline.read_split(data_dir, name, meta) for name in ['train', 'validation']}
    scores = {name: component_scores(frame, components, scaler) for name, frame in frames.items()}
    shares = to_percentiles(scores, scores['train'])
    rule, threshold, quantile, search, threshold_search = search_rules(frames, scores, shares, components, windows)
    combined_train = RULES[rule](shares['train']['forest'], shares['train']['autoencoder'])
    params, settings_hash = freeze_settings(rule, threshold, quantile, components, scores['train'], combined_train,
                                            search, threshold_search, output_dir)
    print(search.round(4).to_string(index=False), flush=True)
    print(f'Frozen validation-selected rule={rule}, threshold={threshold:.4f} (training-record scores, percentile {quantile * 100:g}).', flush=True)
    if validation_only:
        print('Stopped before the held-out test split was read.', flush=True)
        return {'rule': rule, 'threshold': threshold, 'test_evaluated': False}
    print('Loading held-out test now.', flush=True)
    frames['test'] = baseline.read_split(data_dir, 'test', meta)
    scores['test'] = component_scores(frames['test'], components, scaler)
    shares = to_percentiles(scores, scores['train'])
    predictions, metrics, episodes, burden, events = evaluate_sets(frames, scores, shares, params, components, windows, output_dir)
    comparison = compare_models(results_dir, output_dir)
    figures = make_figures(frames, predictions, params, search, metrics, windows, output_dir)
    checks = verify_results(frames, scores, predictions, metrics, events, settings_hash, input_hashes, data_dir, results_dir, meta, output_dir)
    summary = {'rule': rule, 'threshold': threshold, 'threshold_training_quantile': quantile, 'test_evaluated': True,
               'input_sha256': input_hashes, 'settings_sha256_before_test': settings_hash, 'checks_passed': int(checks.Passed.sum()),
               'label_policy': 'Reported-window proxy labels; neither confirmed normal nor complete anomaly labels',
               'score_timing': params['score_timing'],
               'episode_ids': 'Local to each split; join using split and alert_episode_id',
               'models_compared': comparison.model.tolist(),
               'versions': {'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__, 'scikit_learn': sklearn.__version__},
               'figures': [p.name for p in figures]}
    (output_dir / 'combined_metadata.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(comparison.round(4).to_string(index=False), flush=True)
    return summary


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=root / 'data/processed')
    parser.add_argument('--output-dir', type=Path, default=root / 'results/latest/combined')
    parser.add_argument('--results-dir', type=Path, default=root / 'results/latest')
    parser.add_argument('--validation-only', action='store_true', help='Stop before the held-out test split is read.')
    args = parser.parse_args()
    run_combined(args.data_dir, args.output_dir, args.results_dir, args.validation_only)

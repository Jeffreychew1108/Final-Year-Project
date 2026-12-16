"""Validation-only precision tuning; frozen-model exploratory test evaluation.

Higher scores are unusual and alerts use strict ``score > threshold``. Failure
windows are proxy labels, not complete fault ground truth. Search never parses
test readings; evaluate verifies the immutable search manifest first.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import fixed_threshold_baseline as baseline
import if_precision_features as engineering
import isolation_forest_running as running

ROOT = Path(__file__).resolve().parent
QUANTILES = np.unique(np.round(np.concatenate([np.arange(.50, .95, .01),
    np.arange(.95, .99, .001), np.arange(.99, .999, .0002), [.97, .999, .9995, .9999]]), 8))
N_ESTIMATORS = 500
PRESETS = {'global256': dict(max_samples=256, max_features=1.),
           'global1024': dict(max_samples=1024, max_features=.75),
           'COMP1024': dict(max_samples=1024, max_features=1.)}


def threshold_table(scores, reference, thresholds, timestamps, deadlines, minimum_tp, minimum_f1):
    """Count every cutoff in O(n log n + k log n), including exact score ties."""
    scores, y, thresholds = np.asarray(scores, float), np.asarray(reference, bool), np.asarray(thresholds, float)
    if scores.ndim != 1 or len(scores) != len(y) or not len(scores) or not np.isfinite(scores).all():
        raise ValueError('Finite, equally sized scores and references are required.')
    if not np.isfinite(thresholds).all():
        raise ValueError('Thresholds must be finite.')
    positive, negative = np.sort(scores[y]), np.sort(scores[~y])
    tp = len(positive) - np.searchsorted(positive, thresholds, side='right')
    fp = len(negative) - np.searchsorted(negative, thresholds, side='right')
    fn, tn = len(positive) - tp, len(negative) - fp
    p = np.divide(tp, tp + fp, out=np.zeros(len(thresholds)), where=(tp + fp) > 0)
    recall = tp / len(positive) if len(positive) else np.zeros(len(thresholds))
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(len(thresholds)), where=(2 * tp + fp + fn) > 0)
    detected, timely = np.zeros(len(thresholds), int), np.zeros(len(thresholds), int)
    times = pd.DatetimeIndex(timestamps)
    for event in pd.DataFrame(deadlines).to_dict('records'):
        start, end, deadline = pd.Timestamp(event['start']), pd.Timestamp(event['end']), pd.Timestamp(event['first_alert_in_window'])
        mask = (times >= start) & (times <= end)
        early = mask & (times <= deadline)
        if mask.any():
            detected += scores[mask].max() > thresholds
        if early.any():
            timely += scores[early].max() > thresholds
    maintenance = (tp >= minimum_tp) & (f1 >= minimum_f1 - 1e-12) & (timely == len(deadlines))
    return pd.DataFrame(dict(threshold=thresholds, tp=tp, fp=fp, fn=fn, tn=tn,
        alert_rows=tp + fp, precision=p, recall=recall, f1=f1,
        events_detected=detected, events_timely=timely, maintenance_ok=maintenance,
        target_met=maintenance & (p >= .90)))


def select_candidate(table):
    """Refuse a precision gain that sacrifices predeclared maintenance constraints."""
    pool = table.loc[table.maintenance_ok.astype(bool)]
    if pool.empty:
        raise ValueError('No candidate preserves the predeclared performance constraints.')
    order = [('precision', False), ('f1', False), ('recall', False), ('features', True),
             ('window_minutes', True), ('smoothing_minutes', True), ('threshold', False), ('config_id', True)]
    present = [(key, ascending) for key, ascending in order if key in pool]
    return pool.sort_values([key for key, _ in present], ascending=[flag for _, flag in present], kind='stable').iloc[0]


def load_development(data_dir, metadata):
    return {split: baseline.read_split(data_dir, split, metadata) for split in ('train', 'validation')}


def causal_smooth(frame, values, minutes):
    reset = frame.segment_id.ne(frame.segment_id.shift()) | frame.timestamp.diff().dt.total_seconds().gt(20)
    return running.smooth(frame.assign(segment_id=reset.cumsum()), np.asarray(values, float), minutes)


def fit_bundle(frame, features, family, window, preset, seed, n_estimators=None):
    settings = PRESETS[preset]
    n_estimators = N_ESTIMATORS if n_estimators is None else n_estimators
    bundle = dict(kind='forest', family=family, window_minutes=window, preset=preset,
                  smoothing_minutes=0, seed=seed, features=features.columns.tolist(), models={}, normalisation={})
    groups = (0, 1) if preset.startswith('COMP') else ('all',)
    for state in groups:
        mask = np.ones(len(frame), bool) if state == 'all' else frame.COMP.eq(state).to_numpy()
        if not mask.any():
            raise ValueError(f'No training records for COMP={state}.')
        model = IsolationForest(n_estimators=n_estimators, max_samples=min(settings['max_samples'], int(mask.sum())),
            max_features=settings['max_features'], bootstrap=False, random_state=seed, n_jobs=-1)
        values = features.loc[mask].to_numpy(dtype=np.float32)
        model.fit(values)
        bundle['models'][state] = model
        if state != 'all':
            raw = -model.score_samples(values)
            median, upper = np.quantile(raw, [.50, .95])
            width = max(float(upper - median), np.finfo(float).eps * max(1., abs(float(median))))
            bundle['normalisation'][state] = dict(median=float(median), width=width)
    return bundle


def raw_scores(bundle, frame, features):
    values = features[bundle['features']].to_numpy(dtype=np.float32)
    scores = np.empty(len(frame), float)
    for state, model in bundle['models'].items():
        mask = np.ones(len(frame), bool) if state == 'all' else frame.COMP.eq(state).to_numpy()
        if mask.any():
            result = -model.score_samples(values[mask])
            if state != 'all':
                normal = bundle['normalisation'][state]
                result = (result - normal['median']) / normal['width']
            scores[mask] = result
    if not frame.COMP.isin([0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError('COMP and scores must be finite and supported.')
    return scores


def score_bundle(bundle, frame, features=None):
    if bundle['kind'] == 'control':
        prior = bundle['prior_params']
        features, rows, _ = running.running_features(frame, prior['max_bridged_gap_seconds'])
        raw = running.record_scores(bundle['models']['all'], features, prior['features'])
        return running.smooth(rows, raw, prior['window_minutes'])
    if features is None:
        features = engineering.build_features(frame, bundle['window_minutes'], bundle['family'])
    return causal_smooth(frame, raw_scores(bundle, frame, features), bundle['smoothing_minutes'])


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, (Path, pd.Timestamp)):
            return str(item)
        raise TypeError(type(item).__name__)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, default=convert, allow_nan=False) + '\n')
    temp.replace(path)


def save_bundle(path, bundle):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_bytes(pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL))
    temp.replace(path)


def prior_root(directory):
    directory = Path(directory)
    return directory if (directory / 'isolation_forest_running_model.json').exists() else directory / 'isolation_forest_running_v4'


def previous_scores(directory, split, frame):
    prior = pd.read_csv(directory / f'isolation_forest_running_{split}_predictions.csv.gz',
                        usecols=['timestamp', 'anomaly_score'], parse_dates=['timestamp'], float_precision='round_trip')
    if len(prior) != len(frame) or not np.array_equal(prior.timestamp.to_numpy(), frame.timestamp.to_numpy()):
        raise ValueError(f'Previous {split} score timestamps differ from unchanged inputs.')
    return prior.anomaly_score.to_numpy()


def save_evaluation(frame, scores, threshold, windows, output, split):
    pred = frame[baseline.CONTEXT_COLUMNS].copy().reset_index(drop=True)
    pred = pred.assign(anomaly_score=scores, is_anomaly=np.asarray(scores) > threshold, top_sensor='')
    pred, episodes = baseline.build_alert_episodes(pred)
    pred, episodes = pred.drop(columns='top_sensor'), episodes.drop(columns='top_sensor_at_peak')
    metric = dict(split=split, threshold=threshold, **baseline.point_metrics(pred.reported_failure_reference, scores, threshold))
    events = baseline.event_summary(pred, windows)
    outside_dates = pred.loc[~pred.reported_failure_reference, 'timestamp'].dt.normalize().nunique()
    outside_episodes = int(episodes.reference_observations.eq(0).sum())
    burden = dict(split=split, alert_rows=int(pred.is_anomaly.sum()), alert_episodes=len(episodes),
        outside_reference_alert_rows=int((pred.is_anomaly & ~pred.reported_failure_reference).sum()),
        outside_reference_alert_episodes=outside_episodes,
        sustained_60_second_episodes=int(episodes.span_seconds.ge(60).sum()),
        calendar_dates_with_outside_reference_observations=int(outside_dates),
        outside_reference_episodes_per_observed_calendar_date=outside_episodes / outside_dates if outside_dates else None)
    for suffix, table in [('predictions.csv.gz', pred), ('metrics.csv', pd.DataFrame([metric])),
        ('failure_events.csv', events), ('alert_episodes.csv', episodes), ('alert_burden.csv', pd.DataFrame([burden]))]:
        baseline.write_csv(table, output / f'{split}_{suffix}')
    return pred, metric, events, burden


def search(args):
    """Fit train only; choose on validation, then freeze before any test parser call."""
    output, data_dir, prior = Path(args.output_dir), Path(args.data_dir), prior_root(args.previous_dir)
    if (output / 'search_manifest.json').exists():
        raise FileExistsError('Search is already frozen; choose a fresh output directory for another experiment.')
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((data_dir / 'preprocessing_metadata.json').read_text())
    source_hashes = {str(path): baseline.sha256_file(path) for path in sorted(ROOT.glob('*.py'))}
    paths = [data_dir / 'preprocessing_metadata.json', *(data_dir / metadata['data_files'][split] for split in baseline.SPLITS)]
    paths += [prior / name for name in ['isolation_forest_running_model.json', 'isolation_forest_running_model.pkl',
        'model_comparison_metrics.csv', 'failure_event_evaluation.csv',
        *(f'isolation_forest_running_{split}_predictions.csv.gz' for split in baseline.SPLITS)]]
    input_hashes = {str(path): baseline.sha256_file(path) for path in paths}
    state = dict(source_hashes=source_hashes, input_hashes=input_hashes, seed=args.seed, n_estimators=N_ESTIMATORS,
        families=list(engineering.FAMILIES), windows=[2, 10, 30], smoothing=[0, 2, 5], presets=PRESETS, quantiles=QUANTILES.tolist())
    state_path = output / 'search_state.json'
    if state_path.exists() and json.loads(state_path.read_text()) != state:
        raise ValueError('Checkpoint source/input/settings hash mismatch; use a fresh output directory.')
    write_json(state_path, state)
    frames = load_development(data_dir, metadata)
    previous_metrics = pd.read_csv(prior / 'model_comparison_metrics.csv')
    previous_metrics = previous_metrics.loc[previous_metrics.model.eq(running.SELECTED)].set_index('split')
    deadlines = pd.read_csv(prior / 'failure_event_evaluation.csv')
    deadlines = deadlines.loc[deadlines.split.eq('validation')]
    minimum_tp, minimum_f1 = int(previous_metrics.loc['validation', 'tp']), float(previous_metrics.loc['validation', 'f1'])
    previous_params = json.loads((prior / 'isolation_forest_running_model.json').read_text())
    tables, rows, best = [], [], None

    def register(bundle, config_id, raw, smoothing, supplied=False):
        nonlocal best
        for minutes in smoothing:
            scores = raw if supplied else {split: causal_smooth(frames[split], raw[split], minutes) for split in frames}
            cuts = np.quantile(scores['train'], QUANTILES)
            quantiles = QUANTILES.copy()
            if supplied:
                cuts = np.append(cuts, previous_params['threshold'])
                quantiles = np.append(quantiles, previous_params['threshold_training_quantile'])
            table = threshold_table(scores['validation'], frames['validation'].reported_failure_reference,
                cuts, frames['validation'].timestamp, deadlines, minimum_tp, minimum_f1)
            table['training_quantile'] = quantiles
            for key, value in dict(config_id=config_id, family=bundle['family'], preset=bundle['preset'],
                features=len(bundle['features']), window_minutes=bundle['window_minutes'], smoothing_minutes=minutes).items():
                table[key] = value
            chosen = select_candidate(table) if table.maintenance_ok.any() else table.sort_values(['f1', 'precision'], ascending=False).iloc[0]
            rows.append(chosen.to_dict())
            tables.append(table)
            if chosen.maintenance_ok and (best is None or select_candidate(pd.DataFrame([best, chosen.to_dict()])).to_dict() == chosen.to_dict()):
                best = chosen.to_dict()
                bundle = {**bundle, 'smoothing_minutes': minutes, 'threshold': float(chosen.threshold),
                    'training_quantile': float(chosen.training_quantile),
                    'calibration': dict(quantiles=quantiles.tolist(), thresholds=cuts.tolist())}
                save_bundle(output / 'selected_bundle.pkl', bundle)
                np.savez_compressed(output / 'selected_development_scores.npz', **scores)
        baseline.write_csv(pd.concat(tables, ignore_index=True), output / 'validation_threshold_search.csv')
        baseline.write_csv(pd.DataFrame(rows), output / 'validation_configuration_search.csv')

    control = dict(kind='control', family='previous_v4', preset='CONTROL', window_minutes=0,
        smoothing_minutes=previous_params['window_minutes'], features=previous_params['features'],
        prior_params=previous_params, models={'all': pickle.loads((prior / 'isolation_forest_running_model.pkl').read_bytes())})
    control_scores = {split: previous_scores(prior, split, frame) for split, frame in frames.items()}
    register(control, 'CONTROL', control_scores, [previous_params['window_minutes']], supplied=True)
    total = len(engineering.FAMILIES) * 3 * len(PRESETS)
    completed = 0
    for family in engineering.FAMILIES:
        for window in [2, 10, 30]:
            features = {split: engineering.build_features(frame, window, family) for split, frame in frames.items()}
            for preset in PRESETS:
                config_id = f'{family}_{window}min_{preset}'
                checkpoint = output / 'checkpoints' / config_id
                model_path, scores_path = checkpoint / 'bundle.pkl', checkpoint / 'raw_scores.npz'
                receipt = checkpoint / 'checkpoint.json'
                if model_path.exists() and scores_path.exists() and receipt.exists():
                    for filename, expected in json.loads(receipt.read_text()).items():
                        if baseline.sha256_file(checkpoint / filename) != expected:
                            raise ValueError(f'Checkpoint hash mismatch: {config_id}/{filename}')
                    bundle = pickle.loads(model_path.read_bytes())
                    with np.load(scores_path) as saved:
                        raw = {split: saved[split] for split in frames}
                else:
                    bundle = fit_bundle(frames['train'], features['train'], family, window, preset, args.seed)
                    raw = {split: raw_scores(bundle, frames[split], features[split]) for split in frames}
                    save_bundle(model_path, bundle)
                    temporary = checkpoint / 'raw_scores.tmp.npz'
                    np.savez_compressed(temporary, **raw)
                    temporary.replace(scores_path)
                    write_json(receipt, {path.name: baseline.sha256_file(path) for path in [model_path, scores_path]})
                register(bundle, config_id, raw, [0, 2, 5])
                completed += 1
                write_json(output / 'progress.json', dict(completed_fits=completed, planned_fits=total, last_config=config_id,
                    best_validation=best, test_values_read=False))
                print(f'[{completed}/{total}] {config_id}; best preserving precision={best["precision"]:.6f}', flush=True)
            del features
    table = pd.concat(tables, ignore_index=True)
    selected_mask = (table.config_id.eq(best['config_id']) & table.smoothing_minutes.eq(best['smoothing_minutes'])
                     & table.threshold.eq(best['threshold']))
    table['selected'] = selected_mask
    baseline.write_csv(table, output / 'validation_threshold_search.csv')
    configs = pd.DataFrame(rows)
    configs['selected'] = configs.config_id.eq(best['config_id']) & configs.smoothing_minutes.eq(best['smoothing_minutes'])
    baseline.write_csv(configs, output / 'validation_configuration_search.csv')
    baseline.write_csv(configs.sort_values(['maintenance_ok', 'precision', 'f1'], ascending=False).drop_duplicates('config_id'),
                       output / 'validation_fitted_configuration_search.csv')
    pareto = table.sort_values(['recall', 'precision'], ascending=False)
    pareto = pareto.loc[pareto.precision.gt(pareto.precision.cummax().shift(fill_value=-1))]
    baseline.write_csv(pareto, output / 'validation_pareto.csv')
    diagnostics = dict(selected=best, unconstrained_max_f1=table.loc[table.f1.idxmax()].to_dict(),
        unconstrained_max_precision=table.loc[table.precision.idxmax()].to_dict(),
        target_precision_max_recall=None if not table.precision.ge(.9).any() else table.loc[table.precision.ge(.9)].sort_values('recall', ascending=False).iloc[0].to_dict())
    write_json(output / 'validation_diagnostics.json', diagnostics)
    selected_bundle = pickle.loads((output / 'selected_bundle.pkl').read_bytes())
    params = dict(**best, feature_names=selected_bundle['features'],
        normalisation=selected_bundle.get('normalisation', {}), calibration=selected_bundle['calibration'],
        selection_split='validation', minimum_validation_tp=minimum_tp, minimum_validation_f1=minimum_f1,
        target_precision=.90, test_minimum_tp=int(previous_metrics.loc['test', 'tp']),
        test_minimum_f1=float(previous_metrics.loc['test', 'f1']), frozen_before_test_load=True,
        test_evaluation='Exploratory: this test set has been observed in earlier experiments',
        score_timing='Causal; known at each record, with no future credit', point_adjustment=False,
        seed=args.seed, n_estimators=N_ESTIMATORS, frozen_at=datetime.now().astimezone().isoformat())
    write_json(output / 'parameters.json', params)
    with np.load(output / 'selected_development_scores.npz') as saved:
        save_evaluation(frames['validation'], saved['validation'], best['threshold'], metadata['failure_windows'], output, 'validation')
    frozen = [path for path in output.iterdir() if path.is_file() and path.name != 'progress.json']
    manifest = dict(**state, frozen_at=params['frozen_at'], selection_split='validation', test_values_read=False,
        previous_dir=str(prior.resolve()), data_dir=str(data_dir.resolve()),
        artifact_hashes={str(path.resolve()): baseline.sha256_file(path) for path in frozen})
    write_json(output / 'search_manifest.json', manifest)
    print(json.dumps(dict(selected=best, frozen=True)), flush=True)
    return params


def verify_frozen(manifest):
    for group in ['source_hashes', 'input_hashes', 'artifact_hashes']:
        for filename, expected in manifest[group].items():
            if not Path(filename).is_file() or baseline.sha256_file(Path(filename)) != expected:
                raise ValueError(f'Frozen {group} hash mismatch: {filename}')


def evaluate(args):
    output = Path(args.output_dir)
    manifest = json.loads((output / 'search_manifest.json').read_text())
    verify_frozen(manifest)
    data_dir, prior = Path(manifest['data_dir']), Path(manifest['previous_dir'])
    metadata = json.loads((data_dir / 'preprocessing_metadata.json').read_text())
    params = json.loads((output / 'parameters.json').read_text())
    bundle = pickle.loads((output / 'selected_bundle.pkl').read_bytes())
    frame = baseline.read_split(data_dir, 'test', metadata)
    # The previous control has fixed saved scores; no control refit or test cutoff selection.
    scores = previous_scores(prior, 'test', frame) if bundle['kind'] == 'control' else score_bundle(bundle, frame)
    pred, metric, events, burden = save_evaluation(frame, scores, params['threshold'], metadata['failure_windows'], output, 'test')
    old_metrics = pd.read_csv(prior / 'model_comparison_metrics.csv')
    old_metrics = old_metrics.loc[old_metrics.model.eq(running.SELECTED) & old_metrics.split.isin(['validation', 'test'])]
    selected_metrics = pd.concat([pd.read_csv(output / 'validation_metrics.csv'), pd.DataFrame([metric])], ignore_index=True)
    selected_metrics['model'] = 'Precision experiment selected'
    baseline.write_csv(pd.concat([selected_metrics, old_metrics.assign(model='Previous v4 control')], ignore_index=True),
                       output / 'model_comparison_metrics.csv')
    old_events = pd.read_csv(prior / 'failure_event_evaluation.csv')
    timing = events.merge(old_events.loc[old_events.split.eq('test'), ['failure', 'first_alert_delay_minutes']], on='failure', suffixes=('', '_previous'))
    constraints = [dict(constraint='precision >= 0.90', actual=metric['precision'], required=.90, passed=metric['precision'] >= .90),
        dict(constraint='TP preserved', actual=metric['tp'], required=params['test_minimum_tp'], passed=metric['tp'] >= params['test_minimum_tp']),
        dict(constraint='F1 preserved', actual=metric['f1'], required=params['test_minimum_f1'], passed=metric['f1'] >= params['test_minimum_f1'] - 1e-12),
        dict(constraint='all events detected', actual=int(events.detected_during_window.sum()), required=len(old_events.loc[old_events.split.eq('test')]),
             passed=int(events.detected_during_window.sum()) == len(old_events.loc[old_events.split.eq('test')]))]
    for event in timing.to_dict('records'):
        constraints.append(dict(constraint=f'{event["failure"]} delay preserved', actual=event['first_alert_delay_minutes'],
            required=event['first_alert_delay_minutes_previous'],
            passed=pd.notna(event['first_alert_delay_minutes']) and event['first_alert_delay_minutes'] <= event['first_alert_delay_minutes_previous'] + 1e-12))
    baseline.write_csv(pd.DataFrame(constraints), output / 'test_constraints.csv')
    baseline.write_csv(timing, output / 'event_timing_comparison.csv')
    baseline.write_csv(pd.concat([pd.read_csv(output / 'validation_failure_events.csv'), events]), output / 'failure_event_evaluation.csv')
    baseline.write_csv(pd.concat([pd.read_csv(output / 'validation_alert_burden.csv'), pd.DataFrame([burden])]), output / 'alert_burden.csv')
    prefix = frame.iloc[:min(2048, len(frame))]
    reload_scores = score_bundle(pickle.loads((output / 'selected_bundle.pkl').read_bytes()), prefix)
    tp = int((pred.is_anomaly & pred.reported_failure_reference).sum())
    fp = int((pred.is_anomaly & ~pred.reported_failure_reference).sum())
    checks = [dict(check='frozen input/source/model hashes', passed=True, detail='All manifest hashes verified before reading test values'),
        dict(check='unchanged test row count', passed=len(pred) == metadata['counts']['test_rows'], detail=str(len(pred))),
        dict(check='genuine TP/FP counts', passed=tp == metric['tp'] and fp == metric['fp'], detail=f'TP={tp}; FP={fp}'),
        dict(check='reloaded causal-prefix scores', passed=bool(np.allclose(reload_scores, scores[:len(prefix)], rtol=1e-10, atol=1e-10)), detail=f'{len(prefix)} prefix records'),
        dict(check='strict threshold flags', passed=bool(np.array_equal(pred.is_anomaly, scores > params['threshold'])), detail='score > threshold; no point adjustment')]
    verify_frozen(manifest)
    baseline.write_csv(pd.DataFrame(checks), output / 'verification.csv')
    result = dict(exploratory=True, all_test_constraints_met=all(row['passed'] for row in constraints),
        all_verification_checks_passed=all(row['passed'] for row in checks), test=metric)
    write_json(output / 'evaluation_summary.json', result)
    print(json.dumps(result), flush=True)
    if not result['all_verification_checks_passed']:
        raise ValueError('Evaluation verification failed; inspect verification.csv.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['search', 'evaluate'], required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT.parents[2] / 'outputs/metropt3_preprocessing')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/2026-10-26-precision')
    parser.add_argument('--previous-dir', type=Path, default=ROOT / 'results/2026-10-26')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    (search if args.phase == 'search' else evaluate)(args)


if __name__ == '__main__':
    main()

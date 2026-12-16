"""Protocol-bound DAE search, pre-test seed gate, and separate frozen evaluation.

Run --phase search only after every seed42 model cache is ready. Search reads
train/validation values and may hash raw test bytes. Evaluate verifies every frozen
artifact before parsing test values and never changes a model or cutoff.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / 'results/2026-10-27'
PROTOCOL_PATH = DEFAULT_OUTPUT / 'protocol.json'
QUANTILES = np.unique(np.round(np.concatenate([np.arange(.50, .95, .01),
    np.arange(.95, .99, .001), np.arange(.99, .999, .0002), [.97, .999, .9995, .9999]]), 8))
ORIGINAL_QUANTILES = ([round(float(q), 2) for q in np.arange(.90, .991, .01)]
    + [round(float(q), 3) for q in np.arange(.991, .9991, .001)] + [.9995, .9999])


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (Path, pd.Timestamp)):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load_development(data_dir, baseline):
    """The only sensor-value loader used in search; the test path is not opened."""
    data_dir = Path(data_dir)
    meta_path, scaler_path = data_dir/'preprocessing_metadata.json', data_dir/'scaler_parameters.json'
    meta, scaler = json.loads(meta_path.read_text()), json.loads(scaler_path.read_text())
    frames = {name: baseline.read_split(data_dir, name, meta) for name in ['train', 'validation']}
    hashes = {name: sha256(data_dir/meta['data_files'][name]) for name in frames}
    hashes.update(scaler=sha256(scaler_path), metadata=sha256(meta_path))
    return frames, meta, scaler, hashes


def high_recall_checks(row, floors):
    """Inclusive maxima already encode a strict reduction from retained IF counts."""
    ap = row.get('ap', row.get('average_precision_AP', float('nan')))
    checks = dict(tp=row['tp'] >= floors['tp'], precision=row['precision'] >= floors['precision'],
        f1=row['f1'] >= floors['f1'], ap=ap >= floors['ap'],
        total_episodes=row['total_episodes'] <= floors['max_total_episodes'],
        pure_outside_episodes=row['pure_outside_episodes'] <= floors['max_pure_outside_episodes'],
        any_outside_episodes=row['any_outside_episodes'] <= floors['max_any_outside_episodes'])
    for i, minimum in enumerate(floors['window_tp']):
        checks[f'window_tp_{i}'] = row[f'window_tp_{i}'] >= minimum
        checks[f'timely_{i}'] = bool(row[f'timely_{i}'])
    return {key: bool(value) for key, value in checks.items()}


def rank_high_recall(table):
    columns = ['precision', 'f1', 'pure_outside_episodes', 'any_outside_episodes',
        'total_episodes', 'window_minutes', 'architecture_size', 'config_id', 'kind', 'training_quantile']
    return table.sort_values(columns, ascending=[False, False, True, True, True, True, True, True, True, False], kind='stable')


def choose_high_recall(table, floors):
    if table.empty:
        return None
    eligible = table.loc[table.apply(lambda row: all(high_recall_checks(row, floors).values()), axis=1)]
    return None if eligible.empty else rank_high_recall(eligible).iloc[0].to_dict()


def choose_f1(table):
    table = table.loc[table.events_detected.eq(2)]
    if table.empty:
        return None
    return table.sort_values(['f1', 'precision', 'window_minutes', 'architecture_size',
        'config_id', 'kind', 'training_quantile'], ascending=[False, False, True, True, True, True, False],
        kind='stable').iloc[0].to_dict()


def candidate_key(row):
    return f"{row['config_id']}__{row['kind']}__w{int(row['window_minutes'])}__q{float(row['training_quantile']):.8g}"


def select_robust_primary(candidates, gate, seeds):
    """Try only the predeclared tested shortlist; never choose a favourable seed."""
    for row in candidates:
        key_column = 'candidate_id' if 'candidate_id' in gate else 'config_id'
        key = candidate_key(row) if key_column == 'candidate_id' else row['config_id']
        observed = gate.loc[gate[key_column].eq(key)]
        passing = set(observed.loc[observed.passes_high_recall, 'seed'].astype(int))
        if set(seeds).issubset(passing):
            return row, True
    return (candidates[0], False) if candidates else (None, False)


def verify_frozen(manifest):
    if manifest.get('test_values_read') is not False:
        raise ValueError('Manifest does not attest to a pre-test freeze.')
    for filename, expected in manifest['artifact_sha256'].items():
        path = Path(filename)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Frozen artifact changed: {filename}')


def dependencies(protocol):
    sys.path.insert(0, str(ROOT))
    import dae_model as model
    import dae_selection as selection
    path = Path(protocol['source_dir'])/'fixed_threshold_baseline.py'
    spec = importlib.util.spec_from_file_location('dae_original_baseline', path)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    return model, selection, baseline


def read_cache(output_dir, config_id, seed, input_hashes, protocol_hash):
    folder = Path(output_dir)/'models'/config_id/f'seed_{seed}'
    manifest_path, ready_path = folder/'manifest.json', folder/'ready.json'
    if not manifest_path.is_file() or not ready_path.is_file():
        raise RuntimeError(f'Model cache not ready; refusing an implicit primary fit: {folder}')
    state, receipt = json.loads(manifest_path.read_text()), json.loads(ready_path.read_text())
    if not state.get('complete') or receipt.get('manifest_sha256') != sha256(manifest_path):
        raise ValueError(f'Model ready receipt mismatch: {folder}')
    if state['config_id'] != config_id or state['seed'] != seed:
        raise ValueError(f'Model identity mismatch: {folder}')
    lineage = state['lineage']
    if lineage['protocol_sha256'] != protocol_hash or lineage['input_sha256'] != input_hashes:
        raise ValueError(f'Cache inputs/protocol mismatch: {folder}')
    if lineage['model_core_sha256'] != sha256(ROOT/'dae_model.py'):
        raise ValueError(f'Model core changed since fitting: {folder}')
    for name, expected in lineage['original_source_sha256'].items():
        if sha256(Path(json.loads(PROTOCOL_PATH.read_text())['source_dir'])/name) != expected:
            raise ValueError(f'Original model source changed: {name}')
    for name, digest in state['artifact_sha256'].items():
        if sha256(folder/name) != digest:
            raise ValueError(f'Model cache artifact mismatch: {folder/name}')
    return state


def architecture_size(config):
    widths = [7, *config['encoder'], config['bottleneck'], *reversed(config['encoder']), 7]
    return sum((left+1)*right for left, right in zip(widths[:-1], widths[1:]))


def grid_rows(config, errors, scales, frames, protocol, model, selection, quantiles=QUANTILES,
              kinds=None, windows=None):
    """All cutoffs for a model; this function has no access to a test frame."""
    if set(frames) != {'train', 'validation'} or set(errors) != {'train', 'validation'}:
        raise ValueError('Search accepts exactly train and validation splits.')
    reference_windows = protocol['reference_windows']
    deadlines = protocol['high_recall_validation_floors']['first_alert_deadlines']
    tables = []
    for kind in (kinds or protocol['error_scores']):
        raw = {name: model.score_errors(array, kind, scales) for name, array in errors.items()}
        for minutes in (protocol['smoothing_minutes'] if windows is None else windows):
            scores = {name: selection.smooth(frames[name], values, minutes) for name, values in raw.items()}
            thresholds = np.quantile(scores['train'], quantiles)
            table = selection.threshold_metrics(frames['validation'], scores['validation'], thresholds, reference_windows, deadlines)
            table.insert(0, 'training_quantile', quantiles)
            table.insert(0, 'window_minutes', minutes)
            table.insert(0, 'kind', kind)
            table.insert(0, 'config_id', config['id'])
            table['architecture_size'] = architecture_size(config)
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def fixed_candidate_metrics(row, state, frames, protocol, model, selection):
    with np.load(state['errors_path']) as archive:
        errors = {name: archive[name] for name in ['train', 'validation']}
    raw = {name: model.score_errors(array, row['kind'], state['scales']) for name, array in errors.items()}
    scores = {name: selection.smooth(frames[name], values, int(row['window_minutes'])) for name, values in raw.items()}
    cutoff = float(np.quantile(scores['train'], float(row['training_quantile'])))
    values = selection.threshold_metrics(frames['validation'], scores['validation'], [cutoff],
        protocol['reference_windows'], protocol['high_recall_validation_floors']['first_alert_deadlines']).iloc[0].to_dict()
    values.update(config_id=row['config_id'], kind=row['kind'], window_minutes=int(row['window_minutes']),
        training_quantile=float(row['training_quantile']), candidate_id=candidate_key(row), seed=state['seed'])
    checks = high_recall_checks(values, protocol['high_recall_validation_floors'])
    values.update(passes_high_recall=all(checks.values()), **{f'passes_{key}': value for key, value in checks.items()})
    return values, scores


def search(args):
    output, data_dir = Path(args.output_dir).resolve(), Path(args.data_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output/'frozen_manifest.json').exists():
        raise FileExistsError('This search is frozen. Evaluate it or select a new output directory.')
    protocol = json.loads(PROTOCOL_PATH.read_text())
    model, selection, baseline = dependencies(protocol)
    frames, meta, scaler, input_hashes = load_development(data_dir, baseline)
    protocol = {**protocol, 'reference_windows': meta['failure_windows']}
    protocol_hash = sha256(PROTOCOL_PATH)
    expected_source = {name: sha256(Path(protocol['source_dir'])/name) for name in
        ['denoising_autoencoder.py', 'fixed_threshold_baseline.py', 'denoising_autoencoder_refined.py']}
    states, tables, summaries = {}, [], []
    for config in protocol['configs']:
        state = read_cache(output, config['id'], 42, input_hashes, protocol_hash)
        states[(config['id'], 42)] = state
        with np.load(state['errors_path']) as archive:
            errors = {name: archive[name] for name in ['train', 'validation']}
        if any(errors[name].shape != (len(frames[name]), 7) for name in frames):
            raise ValueError('Model errors do not preserve every sensor row.')
        table = grid_rows(config, errors, state['scales'], frames, protocol, model, selection)
        tables.append(table)
        summaries.append(dict(config_id=config['id'], **state['history'], manifest_path=state['manifest_path']))
        print(f"SEARCH_READY config={config['id']} candidates={len(table)} best_f1={table.f1.max():.6f}", flush=True)
    search_table = pd.concat(tables, ignore_index=True)
    floors = protocol['high_recall_validation_floors']
    checks = search_table.apply(lambda row: high_recall_checks(row, floors), axis=1)
    search_table['eligible_high_recall'] = [all(check.values()) for check in checks]
    for key in checks.iloc[0]:
        search_table[f'passes_{key}'] = [check[key] for check in checks]
    baseline.write_csv(search_table, output/'validation_search.csv')
    baseline.write_csv(pd.DataFrame(summaries), output/'model_summary.csv')
    # Reproduce the source controls using their original threshold grid and rules.
    base_state = states[(protocol['baseline_id'], 42)]
    with np.load(base_state['errors_path']) as archive:
        original_errors = {name: archive[name] for name in ['train', 'validation']}
    base_config = next(config for config in protocol['configs'] if config['id']==protocol['baseline_id'])
    control_table = grid_rows(base_config, original_errors, base_state['scales'], frames, protocol,
        model, selection, quantiles=ORIGINAL_QUANTILES, kinds=['mse'])
    def control_best(table):
        return table.sort_values(['f1', 'precision', 'window_minutes', 'threshold'],
            ascending=[False, False, True, False], kind='stable').iloc[0].to_dict()
    original = control_best(control_table.loc[control_table.window_minutes.eq(0)])
    refined = control_best(control_table.loc[control_table.window_minutes.gt(0)])
    baseline.write_csv(control_table, output/'validation_control_search.csv')
    f1 = choose_f1(search_table)
    eligible = search_table.loc[search_table.eligible_high_recall]
    shortlist = [] if eligible.empty else rank_high_recall(eligible).drop_duplicates('config_id').head(2).to_dict('records')
    settings = list(shortlist)
    if f1 is not None and candidate_key(f1) not in {candidate_key(row) for row in settings}:
        settings.append(f1)
    config_ids = list(dict.fromkeys(row['config_id'] for row in settings))
    if len(config_ids)>3:
        raise AssertionError('Seed gate exceeds predeclared three network configurations.')
    gate_rows = []
    for identifier in config_ids:
        for seed in protocol['seed_stability_gate']['seeds']:
            print(f'SEED_GATE_PREPARE config={identifier} seed={seed}', flush=True)
            prepared = model.prepare_model(identifier, output, seed=seed)
            states[(identifier, seed)] = read_cache(output, identifier, seed, input_hashes, protocol_hash)
            if prepared['manifest_path'] != states[(identifier, seed)]['manifest_path']:
                raise ValueError('Prepared cache identity changed.')
    for row in settings:
        for seed in [42, *protocol['seed_stability_gate']['seeds']]:
            metric, _ = fixed_candidate_metrics(row, states[(row['config_id'], seed)], frames, protocol, model, selection)
            metric['role'] = 'high_recall_shortlist' if any(candidate_key(row)==candidate_key(item) for item in shortlist) else 'f1_track'
            gate_rows.append(metric)
    gate = pd.DataFrame(gate_rows)
    baseline.write_csv(gate, output/'validation_seed_gate.csv')
    high, robust = select_robust_primary(shortlist, gate, [42, *protocol['seed_stability_gate']['seeds']])
    tracks = dict(original_baseline=original, refined_baseline=refined)
    if high is not None:
        tracks['high_recall_candidate'] = {**high, 'robust_high_recall': robust,
            'status': 'passes_all_seed_gates' if robust else 'unstable_exploratory'}
    if f1 is not None:
        tracks['best_f1_candidate'] = {**f1, 'status': 'best_validation_f1_with_two_events',
            'passes_high_recall_seed42': all(high_recall_checks(f1, floors).values())}
    selected = {}
    for name, row in tracks.items():
        state = states[(row['config_id'], 42)]
        metric, scores = fixed_candidate_metrics(row, state, frames, protocol, model, selection)
        if not np.isclose(metric['threshold'], row['threshold'], rtol=0, atol=1e-12):
            raise AssertionError('Fixed candidate threshold changed after selection.')
        selected[name] = {**row, 'track': name, 'seed': 42, 'model_path': state['model_path'],
            'errors_path': state['errors_path'], 'scales_path': state['scales_path'], 'scales': state['scales'],
            'manifest_path': state['manifest_path'], 'validation': metric}
        np.savez_compressed(output/f'{name}_development_scores.npz', **scores)
    state_summary = dict(created_at=datetime.now(timezone.utc).isoformat(), selection_split='validation',
        test_values_read=False, previously_examined_test=True, point_adjustment=False,
        high_recall_candidate_exists=high is not None, robust_high_recall=robust,
        high_recall_shortlist=shortlist, seed_tested_config_ids=config_ids, seed_gate_settings=settings,
        high_recall_validation_floors=floors, target_precision=protocol['primary_target_precision'],
        tracks=selected, source_commit=protocol['source_commit'], source_sha256=expected_source,
        recommendation='DAE high-Recall candidate is validation-robust; test audit pending' if robust else
            'Retain IF recommendation; DAE high-Recall gate absent or unstable; F1 track is exploratory')
    write_json(output/'selection.json', state_summary)
    write_json(output/'parameters.json', dict(protocol=protocol, quantiles=QUANTILES,
        original_quantiles=ORIGINAL_QUANTILES, selected_tracks=selected))
    # Hash test bytes only after selection. No test sensor parser is called in search.
    paths = {str((data_dir/meta['data_files'][name]).resolve()) for name in ['train', 'validation', 'test']}
    paths.update(str((data_dir/name).resolve()) for name in ['scaler_parameters.json', 'preprocessing_metadata.json', 'checksums.sha256'])
    paths.update(str(path.resolve()) for path in ROOT.glob('*.py'))
    paths.update(str(path.resolve()) for path in Path(protocol['source_dir']).iterdir() if path.is_file())
    paths.add(str(PROTOCOL_PATH.resolve()))
    for state in states.values():
        folder = Path(state['cache_dir'])
        paths.update(str((folder/name).resolve()) for name in [*state['artifact_sha256'], 'manifest.json', 'ready.json'])
    for path in output.iterdir():
        if path.is_file() and path.name not in ['protocol.json', 'progress.json']:
            paths.add(str(path.resolve()))
    prior = Path(protocol['prior_if_directory'])
    for name in ['validation_metrics.csv', 'validation_failure_events.csv', 'validation_alert_burden.csv',
                 'test_metrics.csv', 'test_failure_events.csv', 'test_alert_burden.csv']:
        paths.add(str((prior/name).resolve()))
    manifest = dict(frozen_at=datetime.now(timezone.utc).isoformat(), test_values_read=False,
        selection_split='validation', data_dir=str(data_dir), output_dir=str(output),
        protocol_path=str(PROTOCOL_PATH.resolve()), protocol_sha256=protocol_hash,
        input_sha256=input_hashes, tracks=list(selected), artifact_sha256={name:sha256(name) for name in sorted(paths)})
    write_json(output/'frozen_manifest.json', manifest)
    verify_frozen(manifest)
    print(json.dumps(json_safe(dict(phase='search', frozen=True, tracks=list(selected),
        high_recall_exists=high is not None, robust_high_recall=robust))), flush=True)
    return state_summary


def save_evaluation(frame, scores, errors, row, output, split, windows, baseline, selection, deadlines):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pred = frame[baseline.CONTEXT_COLUMNS].copy().reset_index(drop=True)
    contribution = errors if row['kind']=='mse' else errors/np.asarray(row['scales'])
    contribution = selection.smooth(frame, contribution, int(row['window_minutes']))
    pred['anomaly_score'] = scores
    pred['is_anomaly'] = scores>row['threshold']
    pred['top_sensor'] = np.asarray(baseline.FEATURES)[contribution.argmax(axis=1)]
    pred, episodes = baseline.build_alert_episodes(pred)
    point = baseline.point_metrics(pred.reported_failure_reference, scores, row['threshold'])
    exact = selection.threshold_metrics(frame, scores, [row['threshold']], windows, deadlines).iloc[0].to_dict()
    if len(episodes)!=exact['total_episodes']:
        raise ValueError('Episode export disagrees with exact gap-aware threshold metrics.')
    metric = dict(track=row['track'], split=split, **point, **exact)
    events = baseline.event_summary(pred, windows)
    burden = dict(track=row['track'], split=split, alert_rows=exact['alert_rows'],
        alert_episodes=exact['total_episodes'], outside_reference_alert_rows=exact['fp'],
        outside_reference_alert_episodes=exact['pure_outside_episodes'],
        any_outside_reference_alert_episodes=exact['any_outside_episodes'],
        sustained_60_second_episodes=int(episodes.span_seconds.ge(60).sum()))
    for suffix, table in [('predictions.csv.gz',pred),('metrics.csv',pd.DataFrame([metric])),
        ('failure_events.csv',events),('alert_episodes.csv',episodes),('alert_burden.csv',pd.DataFrame([burden]))]:
        baseline.write_csv(table, output/f'{split}_{suffix}')
    return metric, events, burden


def test_constraints(metric, events, goals):
    checks = dict(precision_90=metric['precision']>=goals['precision'], tp=metric['tp']>=goals['tp'],
        f1=metric['f1']>=goals['f1'], ap=metric['ap']>=goals['ap'],
        total_episodes=metric['total_episodes']<=goals['max_total_episodes'],
        pure_outside_episodes=metric['pure_outside_episodes']<=goals['max_pure_outside_episodes'])
    for i, minimum in enumerate(goals['window_tp']):
        checks[f'window_tp_{i}'] = metric[f'window_tp_{i}']>=minimum
        delay = events.iloc[i]['first_alert_delay_minutes']
        checks[f'first_alert_delay_{i}'] = pd.notna(delay) and delay<=goals['first_alert_delays_minutes'][i]+1e-12
    checks['events_detected'] = metric['events_detected']==len(goals['window_tp'])
    return {key:bool(value) for key,value in checks.items()}


def evaluate(args):
    output = Path(args.output_dir).resolve()
    manifest = json.loads((output/'frozen_manifest.json').read_text())
    verify_frozen(manifest)  # Must precede even test metadata/value loader dispatch.
    if (output/'evaluation_summary.json').exists():
        raise FileExistsError('Frozen tracks have already been evaluated; no repeat/tuning is allowed.')
    selection_state = json.loads((output/'selection.json').read_text())
    params = json.loads((output/'parameters.json').read_text())
    protocol = params['protocol']
    model, selection, baseline = dependencies(protocol)
    data_dir = Path(manifest['data_dir'])
    if Path(args.data_dir).resolve()!=data_dir:
        raise ValueError('Evaluation data directory differs from the pre-test freeze.')
    meta = json.loads((data_dir/'preprocessing_metadata.json').read_text())
    scaler = json.loads((data_dir/'scaler_parameters.json').read_text())
    write_json(output/'evaluation_started.json', dict(frozen_manifest_sha256=sha256(output/'frozen_manifest.json'),
        started_at=datetime.now(timezone.utc).isoformat(), settings_changed=False))
    # First new test sensor parsing in the entire experiment.
    test = baseline.read_split(data_dir, 'test', meta)
    values = model.standardise(test, scaler)
    errors_by_network, metric_rows, constraint_rows, event_rows, burden_rows = {}, [], [], [], []
    test_windows = [window for window in meta['failure_windows'] if test.timestamp.between(window['Start'],window['End']).any()]
    deadlines = [str(pd.Timestamp(window['Start'])+pd.Timedelta(minutes=delay))
        for window,delay in zip(test_windows,protocol['test_goals_audit_only']['first_alert_delays_minutes'])]
    for name, row in selection_state['tracks'].items():
        key = row['model_path']
        if key not in errors_by_network:
            network = model.keras.saving.load_model(key)
            errors_by_network[key] = model.sensor_errors(network, values)
        errors = errors_by_network[key]
        raw = model.score_errors(errors,row['kind'],row['scales'])
        scores = selection.smooth(test,raw,int(row['window_minutes']))
        metric, events, burden = save_evaluation(test,scores,errors,row,output/'evaluation'/name,
            'test',meta['failure_windows'],baseline,selection,deadlines)
        metric_rows.append(metric)
        event_rows.append(events.assign(track=name))
        burden_rows.append(burden)
        audits = test_constraints(metric,events,protocol['test_goals_audit_only'])
        constraint_rows.append(dict(track=name,**audits,all_target_checks=all(audits.values())))
        # Export frozen validation decisions beside test without changing their thresholds.
        validation = baseline.read_split(data_dir,'validation',meta)
        with np.load(row['errors_path']) as archive:
            validation_errors=archive['validation']
        with np.load(output/f'{name}_development_scores.npz') as archive:
            validation_scores=archive['validation']
        save_evaluation(validation,validation_scores,validation_errors,row,output/'evaluation'/name,
            'validation',meta['failure_windows'],baseline,selection,protocol['high_recall_validation_floors']['first_alert_deadlines'])
        print(f"TEST_EVALUATED track={name} P={metric['precision']:.6f} R={metric['recall']:.6f} F1={metric['f1']:.6f} EP={metric['total_episodes']}",flush=True)
    metrics=pd.DataFrame(metric_rows)
    baseline.write_csv(metrics,output/'test_comparison_metrics.csv')
    baseline.write_csv(pd.DataFrame(constraint_rows),output/'test_target_checks.csv')
    baseline.write_csv(pd.concat(event_rows,ignore_index=True),output/'test_event_comparison.csv')
    baseline.write_csv(pd.DataFrame(burden_rows),output/'test_alert_comparison.csv')
    prior=Path(protocol['prior_if_directory'])
    prior_metrics=pd.read_csv(prior/'test_metrics.csv').assign(track='retained_IF')
    baseline.write_csv(pd.concat([prior_metrics,metrics],ignore_index=True),output/'comparison_with_retained_if.csv')
    verify_frozen(manifest)
    summary=dict(completed_at=datetime.now(timezone.utc).isoformat(),test_previously_examined=True,
        independent_generalisation_claim=False,selection_split='validation',no_test_retuning=True,
        frozen_manifest_sha256=sha256(output/'frozen_manifest.json'),tracks=metric_rows,
        target_checks=constraint_rows,unique_test_network_inferences=len(errors_by_network),
        robust_high_recall=selection_state['robust_high_recall'],
        primary_seed=42,seed_selection=False,point_adjustment=False)
    write_json(output/'evaluation_summary.json',summary)
    evaluation_files=[path for path in (output/'evaluation').rglob('*') if path.is_file()]
    evaluation_files.extend(output/name for name in ['test_comparison_metrics.csv','test_target_checks.csv',
        'test_event_comparison.csv','test_alert_comparison.csv','comparison_with_retained_if.csv','evaluation_summary.json'])
    write_json(output/'evaluation_manifest.json',dict(frozen_manifest_sha256=sha256(output/'frozen_manifest.json'),
        artifact_sha256={str(path.resolve()):sha256(path) for path in evaluation_files}))
    return summary


def main():
    protocol=json.loads(PROTOCOL_PATH.read_text())
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['search','evaluate'],required=True)
    parser.add_argument('--data-dir',type=Path,default=Path(protocol['data_dir']))
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args()
    (search if args.phase=='search' else evaluate)(args)


if __name__=='__main__':
    main()

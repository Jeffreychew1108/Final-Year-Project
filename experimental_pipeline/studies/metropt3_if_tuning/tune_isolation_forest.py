"""Run the preplanned v3/v4 IF experiment; the previously examined test is exploratory."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import tempfile

import numpy as np
import pandas as pd
import sklearn

import fixed_threshold_baseline as baseline
import isolation_forest_running as running

ORDER = ['events_detected', 'f1', 'precision', 'features', 'max_bridged_gap_seconds', 'window_minutes']
ASCENDING = [False, False, False, True, True, True]
SOURCE_COMMIT = '5fa22e1c000ef47d1caf92fa5fc803bfda4ee446'


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding='utf-8')


def verify_inputs(data_dir: Path, metadata: dict) -> dict:
    manifest = dict((name, digest) for digest, name in
                    (line.split('  ', 1) for line in (data_dir / 'checksums.sha256').read_text().splitlines()))
    required = ['preprocessing_metadata.json', *[metadata['data_files'][s] for s in baseline.SPLITS]]
    hashes = {name: baseline.sha256_file(data_dir / name) for name in required}
    for name, digest in hashes.items():
        if name not in manifest or digest != manifest[name]:
            raise ValueError(f'Input does not match the preprocessing manifest: {name}')
    return hashes


def comparison(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, timing_tables = [], []
    sources = [('Fixed Threshold', output_dir, 'Fixed Threshold selected'),
               ('Isolation Forest v1', output_dir / 'isolation_forest', running.SELECTED)]
    sources += [(f'Isolation Forest v{v}', output_dir / f'isolation_forest_running_v{v}', running.SELECTED)
                for v in ['3', '4']]
    for name, folder, label in sources:
        metrics = pd.read_csv(folder / 'model_comparison_metrics.csv', float_precision='round_trip')
        burdens = pd.read_csv(folder / 'alert_burden.csv').set_index('split')
        events = pd.read_csv(folder / 'failure_event_evaluation.csv')
        complete_cycle = 'score_available_delay_minutes' in events
        events['first_alert_available_at'] = events['first_score_available_at' if complete_cycle else 'first_alert_in_window']
        events['actual_alert_delay_minutes'] = events['score_available_delay_minutes' if complete_cycle else 'first_alert_delay_minutes']
        events['available_before_window_end'] = (events.score_available_before_window_end if complete_cycle
                                                else events.detected_during_window)
        events.insert(0, 'model', name)
        timing_tables.append(events)
        for split in ['validation', 'test']:
            metric = metrics.loc[metrics.model.eq(label) & metrics['split'].eq(split)].iloc[0]
            subset = events.loc[events['split'].eq(split)]
            rows.append({**metric.drop(labels=['model']).to_dict(), 'model': name,
                         **burdens.loc[split].to_dict(), 'events': len(subset),
                         'events_detected': int(subset.detected_during_window.sum()),
                         'events_available_before_window_end': int(subset.available_before_window_end.sum()),
                         'sustained_60_second_events': int(subset.sustained_60_seconds.sum()),
                         'actual_alert_delay_minutes_by_event': json.dumps(subset.actual_alert_delay_minutes.fillna('missed').tolist())})
    table, timing = pd.DataFrame(rows), pd.concat(timing_tables, ignore_index=True)
    baseline.write_csv(table, output_dir / 'comparison.csv')
    baseline.write_csv(timing, output_dir / 'event_timing_comparison.csv')
    return table, timing


def run(data_dir: Path, output_dir: Path, seed_count: int) -> dict:
    if not 0 <= seed_count <= 42:
        raise ValueError('--seed-count must be between 0 and 42; seed 42 is included separately.')
    data_dir, output_dir = data_dir.resolve(), output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'metropt_if_tuning_matplotlib'))
    print('Stage 1: verify preprocessing inputs and load training/validation only.', flush=True)
    meta = json.loads((data_dir / 'preprocessing_metadata.json').read_text())
    all_input_hashes = verify_inputs(data_dir, meta)
    input_hashes = {s: all_input_hashes[meta['data_files'][s]] for s in baseline.SPLITS}
    source_dir = Path(__file__).resolve().parent
    source_hashes = {name: baseline.sha256_file(source_dir / name) for name in
                     ['fixed_threshold_baseline.py', 'isolation_forest_cycles.py', 'isolation_forest_refined.py',
                      'isolation_forest_running.py', Path(__file__).name]}
    frames = {s: baseline.read_split(data_dir, s, meta) for s in ['train', 'validation']}
    print('Stage 2: search the existing 28 configurations on validation; no test selection.', flush=True)
    primary, search = running.search_configs(frames, meta['failure_windows'])
    if len(search) != 28 or int(search.selected.sum()) != 1:
        raise AssertionError('Expected the existing 28-configuration search and exactly one primary choice.')
    baseline.write_csv(search, output_dir / 'validation_configuration_search.csv')
    computed, states = {}, {}
    masks = baseline.event_masks(frames['validation'].timestamp, meta['failure_windows'])
    print('Stage 3: fit and freeze both best-within-version models before loading test values.', flush=True)
    for version in ['3', '4']:
        best = search.loc[search.version.astype(str).eq(version)].sort_values(ORDER, ascending=ASCENDING).iloc[0]
        gap, minutes = int(best.max_bridged_gap_seconds), int(best.window_minutes)
        features = running.FEATURE_SETS[best.feature_set]
        if gap not in computed:
            computed[gap] = {s: running.running_features(frame, gap) for s, frame in frames.items()}
        tables = {s: part[0] for s, part in computed[gap].items()}
        row_frames = {s: part[1] for s, part in computed[gap].items()}
        model = running.fit_forest(tables['train'], features)
        scores = {s: running.smooth(row_frames[s], running.record_scores(model, table, features), minutes)
                  for s, table in tables.items()}
        threshold, threshold_search = baseline.select_threshold_events(
            scores['validation'], frames['validation'].reported_failure_reference, masks,
            np.quantile(scores['train'], running.QUANTILES))
        threshold_search = threshold_search.rename(columns={'k': 'threshold'})
        threshold_search.insert(0, 'training_quantile', running.QUANTILES)
        quantile = float(threshold_search.loc[threshold_search.selected, 'training_quantile'].iloc[0])
        if threshold != float(best.threshold) or quantile != float(best.training_quantile):
            raise AssertionError('Refitted seed-42 model does not reproduce its validation-selected threshold.')
        config = {'gap': gap, 'feature_set': best.feature_set, 'features': features, 'window': minutes,
                  'version': version, 'threshold': threshold, 'quantile': quantile, 'threshold_search': threshold_search}
        local_search = search.copy().rename(columns={'selected': 'selected_primary'})
        local_search['selected'] = local_search.index == best.name
        folder = output_dir / f'isolation_forest_running_v{version}'
        params, hashes = running.freeze_model(model, config, scores['train'], local_search, folder)
        states[version] = dict(model=model, tables=tables, rows=row_frames, scores=scores, params=params,
                               hashes=hashes, folder=folder, threshold_search=threshold_search)
        print(f'Frozen v{version}: gap={gap}s, {best.feature_set}, median={minutes}min, threshold={threshold:.6g}.', flush=True)
    manifest = {'source_commit': SOURCE_COMMIT, 'created_at': datetime.now().astimezone().isoformat(),
                'exploratory_test': True, 'test_values_loaded': False, 'selection_split': 'validation',
                'selection_order': ORDER, 'primary_version': primary['version'],
                'primary_validation_choice': search.loc[search.selected].iloc[0].to_dict(),
                'input_sha256': all_input_hashes, 'preprocessing_manifest_sha256': baseline.sha256_file(data_dir / 'checksums.sha256'),
                'source_sha256': source_hashes,
                'frozen_models': {v: {'hashes': s['hashes'], 'parameters': s['params']} for v, s in states.items()}}
    write_json(output_dir / 'experiment_manifest.json', manifest)
    manifest_hash = baseline.sha256_file(output_dir / 'experiment_manifest.json')
    print(f"Stage 4: both models frozen; primary is v{primary['version']} by validation. Load test once.", flush=True)
    frames['test'] = baseline.read_split(data_dir, 'test', meta)
    results = {}
    for version, state in states.items():
        print(f'Stage 5: evaluate, plot and verify v{version}.', flush=True)
        params, folder = state['params'], state['folder']
        table, row_frame, _ = running.running_features(frames['test'], params['max_bridged_gap_seconds'])
        state['tables']['test'], state['rows']['test'] = table, row_frame
        state['scores']['test'] = running.smooth(row_frame, running.record_scores(state['model'], table, params['features']), params['window_minutes'])
        predictions, metrics, _, _, events = running.evaluate_sets(state['rows'], state['scores'], params, meta['failure_windows'], folder)
        figures = running.make_figures(frames, state['tables'], predictions, params, state['threshold_search'], metrics, meta['failure_windows'], folder)
        checks = running.verify_results(frames, state['tables'], state['rows'], state['scores'], predictions, metrics,
                                        events, state['hashes'], input_hashes, data_dir, meta, folder)
        results[version] = {'parameters': params, 'model_sha256_before_test': state['hashes'],
                            'checks_passed': int(checks.Passed.sum()), 'figures': [p.name for p in figures]}
        if version == primary['version']:
            print(f'Stage 6: primary v{version} seed stability, seeds 42 and 0–{seed_count - 1}; no best-seed selection.', flush=True)
            stability = running.seed_stability(state['tables'], state['rows'], params, meta['failure_windows'], seeds=list(range(seed_count)))
            baseline.write_csv(stability, folder / 'seed_stability.csv')
        del predictions
    print('Stage 7: compare preplanned models, recheck all inputs and frozen-selection provenance.', flush=True)
    if verify_inputs(data_dir, meta) != all_input_hashes:
        raise AssertionError('A source input changed during the experiment.')
    if baseline.sha256_file(data_dir / 'checksums.sha256') != manifest['preprocessing_manifest_sha256']:
        raise AssertionError('The preprocessing checksum manifest changed.')
    if baseline.sha256_file(output_dir / 'experiment_manifest.json') != manifest_hash:
        raise AssertionError('The pre-test experiment manifest changed.')
    if any(baseline.sha256_file(source_dir / name) != digest for name, digest in source_hashes.items()):
        raise AssertionError('An experiment source module changed during execution.')
    table, _ = comparison(output_dir)
    summary = {'source_commit': SOURCE_COMMIT, 'exploratory_test': True, 'test_evaluated': True,
               'test_status': 'Previously examined test; exploratory development, not untouched evaluation.',
               'label_policy': 'Incomplete reported-window proxy labels; outside-window alerts are not confirmed false alarms.',
               'primary_version': primary['version'], 'selection_split': 'validation', 'seed_stability_seeds': [42, *range(seed_count)],
               'input_directory': str(data_dir), 'input_sha256': all_input_hashes, 'source_sha256': source_hashes,
               'pre_test_manifest_sha256': manifest_hash, 'models': results,
               'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__},
               'comparison': json.loads(table.to_json(orient='records', double_precision=15))}
    write_json(output_dir / 'summary.json', summary)
    print(table[['model', 'split', 'precision', 'recall', 'f1', 'events_available_before_window_end']].to_string(index=False), flush=True)
    print(f'Complete. Results: {output_dir}', flush=True)
    return summary


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=root.parents[2] / 'outputs/metropt3_preprocessing')
    parser.add_argument('--output-dir', type=Path, default=root / 'results/2026-10-26')
    parser.add_argument('--seed-count', type=int, default=10, help='Additional seeds 0..N-1 for the validation-chosen primary only.')
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.seed_count)

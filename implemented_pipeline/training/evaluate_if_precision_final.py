"""Freeze the joint validation winner, then genuinely score its unchanged test set.

Both completed searches must be immutable. No test parser is called by freeze.
The later evaluation always uses the selected saved estimators, including running
feature ablations represented by kind='control'. Test results stay exploratory.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import pickle
import shutil
import sys

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1] / 'experimental_pipeline/studies/metropt3_if_tuning'
sys.path.insert(0, str(ROOT))
import tune_if_precision as runner

COPY_FILES = ['selected_bundle.pkl', 'selected_development_scores.npz',
    'validation_predictions.csv.gz', 'validation_metrics.csv', 'validation_failure_events.csv',
    'validation_alert_burden.csv', 'validation_alert_episodes.csv']
RANK_FIELDS = ['config_id', 'family', 'preset', 'features', 'window_minutes', 'smoothing_minutes',
    'threshold', 'training_quantile', 'precision', 'recall', 'f1', 'tp', 'fp', 'fn', 'tn',
    'maintenance_ok', 'target_met']


def absolute_manifest(manifest):
    """Original main search ran from ROOT; preserve its hashes while resolving keys."""
    result = dict(manifest)
    for group in ['source_hashes', 'input_hashes', 'artifact_hashes']:
        result[group] = {str((Path(name) if Path(name).is_absolute() else ROOT / name).resolve()): value
                         for name, value in manifest[group].items()}
    return result


def merge_hashes(*groups):
    result = {}
    for group in groups:
        for path, expected in group.items():
            if path in result and result[path] != expected:
                raise ValueError(f'Conflicting frozen hashes: {path}')
            result[path] = expected
    return result


def freeze(main_dir, ablation_dir=None, output_dir=None):
    main = Path(main_dir).resolve()
    ablation = Path(ablation_dir).resolve() if ablation_dir else main / 'ablation'
    output = Path(output_dir).resolve() if output_dir else main / 'final'
    if (output / 'search_manifest.json').exists():
        raise FileExistsError('Final selection is already frozen; no reselection permitted.')
    directories = dict(main=main, ablation=ablation)
    manifests, source_params, candidate_rows = {}, {}, []
    for name, directory in directories.items():
        manifests[name] = absolute_manifest(json.loads((directory / 'search_manifest.json').read_text()))
        runner.verify_frozen(manifests[name])
        if manifests[name]['selection_split'] != 'validation' or manifests[name].get('test_values_read', False):
            raise ValueError(f'{name} was not frozen with validation-only selection.')
        source_params[name] = json.loads((directory / 'parameters.json').read_text())
        candidate_rows.append(dict(**{key: source_params[name][key] for key in RANK_FIELDS}, source_experiment=name))
    chosen = runner.select_candidate(pd.DataFrame(candidate_rows)).to_dict()
    source = chosen['source_experiment']
    selected_dir = directories[source]
    prior = Path(manifests['main']['previous_dir'])
    old_metrics = pd.read_csv(prior / 'model_comparison_metrics.csv', float_precision='round_trip')
    old_metrics = old_metrics.loc[old_metrics.model.eq(runner.running.SELECTED)].set_index('split')
    output.mkdir(parents=True, exist_ok=True)
    for filename in COPY_FILES:
        shutil.copy2(selected_dir / filename, output / filename)
    bundle = pickle.loads((output / 'selected_bundle.pkl').read_bytes())
    if bundle['features'] != source_params[source]['feature_names'] or bundle['threshold'] != chosen['threshold']:
        raise ValueError('Selected bundle and validation parameters disagree.')
    params = dict(source_params[source])
    params.update(source_experiment=source, selected_source_dir=str(selected_dir), selection_split='validation',
        minimum_validation_tp=int(old_metrics.loc['validation', 'tp']),
        minimum_validation_f1=float(old_metrics.loc['validation', 'f1']),
        test_minimum_tp=int(old_metrics.loc['test', 'tp']), test_minimum_f1=float(old_metrics.loc['test', 'f1']),
        seed=42, n_estimators=500, point_adjustment=False, frozen_before_test_load=True, test_values_read=False,
        score_contract='Always score the frozen bundle; no cached old-control scores',
        test_evaluation='Exploratory: this test set was observed in earlier experiments',
        frozen_at=datetime.now().astimezone().isoformat())
    runner.write_json(output / 'parameters.json', params)
    runner.baseline.write_csv(pd.DataFrame(candidate_rows), output / 'validation_source_selection.csv')
    for filename in ['validation_threshold_search.csv', 'validation_configuration_search.csv']:
        tables = [pd.read_csv(directory / filename, float_precision='round_trip').assign(source_experiment=name)
                  for name, directory in directories.items()]
        table = pd.concat(tables, ignore_index=True)
        table['selected'] = (table.source_experiment.eq(source) & table.config_id.eq(params['config_id'])
            & table.smoothing_minutes.eq(params['smoothing_minutes']) & table.threshold.eq(params['threshold']))
        runner.baseline.write_csv(table, output / filename)
    if (main / 'precision_target.json').exists():
        shutil.copy2(main / 'precision_target.json', output / 'precision_target.json')
    source_manifests = {str(directory / 'search_manifest.json'): runner.baseline.sha256_file(directory / 'search_manifest.json')
                        for directory in directories.values()}
    sources = merge_hashes(*(manifest['source_hashes'] for manifest in manifests.values()),
        {str(Path(__file__).resolve()): runner.baseline.sha256_file(Path(__file__))})
    ablation_script = WORK / 'run_if_precision_ablation.py'
    if ablation_script.exists():
        sources = merge_hashes(sources, {str(ablation_script): runner.baseline.sha256_file(ablation_script)})
    inputs = merge_hashes(*(manifest['input_hashes'] for manifest in manifests.values()), source_manifests,
        {str(prior / 'model_comparison_metrics.csv'): runner.baseline.sha256_file(prior / 'model_comparison_metrics.csv')})
    own_files = [output / name for name in [*COPY_FILES, 'parameters.json', 'validation_source_selection.csv',
        'validation_threshold_search.csv', 'validation_configuration_search.csv', 'precision_target.json'] if (output / name).exists()]
    artifacts = merge_hashes(*(manifest['artifact_hashes'] for manifest in manifests.values()),
        {str(path): runner.baseline.sha256_file(path) for path in own_files})
    manifest = dict(source_hashes=sources, input_hashes=inputs, artifact_hashes=artifacts,
        data_dir=manifests['main']['data_dir'], previous_dir=str(prior), source_manifests=source_manifests,
        selection_split='validation', test_values_read=False, frozen_at=params['frozen_at'],
        source_experiment=source, selected_decision=chosen, selected_source_dir=str(selected_dir),
        validation_context='Copied unchanged; running-cycle artifacts retain their recut cycle IDs',
        evaluation_performed=False)
    runner.verify_frozen(manifest)
    runner.write_json(output / 'search_manifest.json', manifest)
    print(json.dumps(dict(frozen=True, source_experiment=source, config_id=params['config_id'],
        threshold=params['threshold'], precision=params['precision'], output_dir=str(output))), flush=True)
    return params


def evaluate(output_dir):
    output = Path(output_dir).resolve()
    manifest = json.loads((output / 'search_manifest.json').read_text())
    runner.verify_frozen(manifest)
    params = json.loads((output / 'parameters.json').read_text())
    bundle = pickle.loads((output / 'selected_bundle.pkl').read_bytes())
    data_dir, prior = Path(manifest['data_dir']), Path(manifest['previous_dir'])
    metadata = json.loads((data_dir / 'preprocessing_metadata.json').read_text())
    frame = runner.baseline.read_split(data_dir, 'test', metadata)
    scores = runner.score_bundle(bundle, frame)
    pred, metric, events, burden = runner.save_evaluation(frame, scores, params['threshold'], metadata['failure_windows'], output, 'test')
    old_metrics = pd.read_csv(prior / 'model_comparison_metrics.csv', float_precision='round_trip')
    old_metrics = old_metrics.loc[old_metrics.model.eq(runner.running.SELECTED) & old_metrics.split.isin(['validation', 'test'])]
    selected_metrics = pd.concat([pd.read_csv(output / 'validation_metrics.csv'), pd.DataFrame([metric])], ignore_index=True)
    selected_metrics['model'] = 'Precision experiment selected'
    runner.baseline.write_csv(pd.concat([selected_metrics, old_metrics.assign(model='Previous v4 control')], ignore_index=True),
                              output / 'model_comparison_metrics.csv')
    old_events = pd.read_csv(prior / 'failure_event_evaluation.csv', float_precision='round_trip')
    expected = old_events.loc[old_events.split.eq('test'), ['failure', 'first_alert_delay_minutes']]
    timing = events.merge(expected, on='failure', how='outer', suffixes=('', '_previous'))
    constraints = [dict(constraint='precision >= 0.90', actual=metric['precision'], required=.90, passed=metric['precision'] >= .90),
        dict(constraint='TP preserved', actual=metric['tp'], required=params['test_minimum_tp'], passed=metric['tp'] >= params['test_minimum_tp']),
        dict(constraint='F1 preserved', actual=metric['f1'], required=params['test_minimum_f1'], passed=metric['f1'] >= params['test_minimum_f1'] - 1e-12),
        dict(constraint='all events detected', actual=int(events.detected_during_window.sum()), required=len(expected),
             passed=len(events) == len(expected) and int(events.detected_during_window.sum()) == len(expected))]
    for event in timing.to_dict('records'):
        actual, required = event['first_alert_delay_minutes'], event['first_alert_delay_minutes_previous']
        constraints.append(dict(constraint=f'{event["failure"]} delay preserved', actual=actual, required=required,
                                passed=pd.notna(actual) and pd.notna(required) and actual <= required + 1e-12))
    runner.baseline.write_csv(pd.DataFrame(constraints), output / 'test_constraints.csv')
    runner.baseline.write_csv(timing, output / 'event_timing_comparison.csv')
    runner.baseline.write_csv(pd.concat([pd.read_csv(output / 'validation_failure_events.csv'), events]), output / 'failure_event_evaluation.csv')
    runner.baseline.write_csv(pd.concat([pd.read_csv(output / 'validation_alert_burden.csv'), pd.DataFrame([burden])]), output / 'alert_burden.csv')
    prefix = frame.iloc[:min(2048, len(frame))]
    reloaded = runner.score_bundle(pickle.loads((output / 'selected_bundle.pkl').read_bytes()), prefix)
    flags, reference = np.asarray(scores) > params['threshold'], frame.reported_failure_reference.to_numpy(bool)
    tp, fp, fn, tn = int((flags & reference).sum()), int((flags & ~reference).sum()), int((~flags & reference).sum()), int((~flags & ~reference).sum())
    runner.verify_frozen(manifest)
    checks = [dict(check='frozen source/input/model hashes', passed=True, detail='All joint and final hashes checked before and after evaluation'),
        dict(check='unchanged test row count', passed=len(pred) == metadata['counts']['test_rows'], detail=str(len(pred))),
        dict(check='genuine confusion counts', passed=all(metric[key] == value for key, value in dict(tp=tp, fp=fp, fn=fn, tn=tn).items()),
             detail=f'TP={tp}; FP={fp}; FN={fn}; TN={tn}'),
        dict(check='reloaded causal-prefix scores', passed=bool(np.allclose(reloaded, scores[:len(prefix)], rtol=1e-10, atol=1e-10)), detail=f'{len(prefix)} prefix records'),
        dict(check='strict threshold flags', passed=bool(np.array_equal(pred.is_anomaly, flags)), detail='score > threshold; no point adjustment')]
    runner.baseline.write_csv(pd.DataFrame(checks), output / 'verification.csv')
    result = dict(exploratory=True, all_test_constraints_met=all(row['passed'] for row in constraints),
                  all_verification_checks_passed=all(row['passed'] for row in checks), test=metric,
                  source_experiment=params['source_experiment'], config_id=params['config_id'])
    runner.write_json(output / 'evaluation_summary.json', result)
    print(json.dumps(result), flush=True)
    if not result['all_verification_checks_passed']:
        raise ValueError('Final evaluation verification failed; inspect verification.csv.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=['freeze', 'evaluate'])
    parser.add_argument('--main-dir', type=Path, default=ROOT / 'results/2026-10-26-precision')
    parser.add_argument('--ablation-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.phase == 'freeze':
        freeze(args.main_dir, args.ablation_dir, args.output_dir)
    else:
        evaluate(args.output_dir or args.main_dir / 'final')


if __name__ == '__main__':
    main()

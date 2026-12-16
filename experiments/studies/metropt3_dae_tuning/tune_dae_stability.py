"""Fixed-group DAE ensemble stability experiment, with validation-only selection."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

import dae_stability_models as members
import dae_selection as selection
import tune_dae_max as previous
from tune_dae import sha256, write_json, verify_frozen

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT/'results/2026-11-01-stability'
RECIPES = (
    'raw_mse_mean', 'normalized_mse_mean', 'normalized_mse_median',
    'normalized_mse_max', 'mean_reconstruction_mse', 'median_reconstruction_mse',
    'median_sensor_error_mse', 'median_reconstruction_group_max',
)


def calibration(residuals):
    values = np.asarray(residuals, dtype=np.float64)
    squared = values**2
    boundary = int(values.shape[1]*.85)
    member_mse = squared.mean(axis=2)
    member_scale = np.maximum(np.quantile(member_mse[:,boundary:], .95, axis=1), 1e-4)
    ensemble_error = np.median(values, axis=0)**2
    sensor_scale = np.maximum(np.quantile(ensemble_error[boundary:], .95, axis=0), 1e-4)
    return dict(member_scale=member_scale.tolist(), sensor_scale=sensor_scale.tolist())


def recipe_scores(residuals, fitted):
    values = np.asarray(residuals, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] != 3 or values.shape[2] != 7 or not np.isfinite(values).all():
        raise ValueError('Three aligned finite seven-sensor residual matrices are required.')
    squared = values**2
    member_mse = squared.mean(axis=2)
    normalized = member_mse / np.asarray(fitted['member_scale'], dtype=np.float64)[:,None]
    median_residual = np.median(values, axis=0)
    calibrated = np.log1p(median_residual**2 / np.asarray(fitted['sensor_scale'], dtype=np.float64))
    groups = np.column_stack([calibrated[:,:5].mean(axis=1), calibrated[:,5], calibrated[:,6]])
    return {
        'raw_mse_mean': member_mse.mean(axis=0),
        'normalized_mse_mean': normalized.mean(axis=0),
        'normalized_mse_median': np.median(normalized, axis=0),
        'normalized_mse_max': normalized.max(axis=0),
        'mean_reconstruction_mse': (values.mean(axis=0)**2).mean(axis=1),
        'median_reconstruction_mse': (median_residual**2).mean(axis=1),
        'median_sensor_error_mse': np.median(squared, axis=0).mean(axis=1),
        'median_reconstruction_group_max': groups.max(axis=1),
    }


def read_group(manifest, seeds):
    by_split = {'train': [], 'validation': []}
    for seed in seeds:
        member = manifest['members'][str(seed)]
        with np.load(member['residual_path']) as archive:
            for split in by_split:
                by_split[split].append(archive[split])
    return {split: np.stack(values) for split,values in by_split.items()}


def pr_area(reference, scores):
    precision, recall, _ = precision_recall_curve(reference,scores)
    return float(auc(recall,precision))


def verify_members(manifest):
    paths = dict(manifest['lineage']['source_sha256'])
    input_paths = members.legacy._input_paths()
    paths.update({str(input_paths[name].resolve()): expected
                  for name,expected in manifest['lineage']['input_sha256'].items()})
    for member in manifest['members'].values():
        paths.update({member['model_path']:member['model_sha256'],
                      member['model_manifest_path']:member['model_manifest_sha256'],
                      member['residual_path']:member['residual_sha256'],
                      member['residual_receipt_path']:member['residual_receipt_sha256']})
        model_state = json.loads(Path(member['model_manifest_path']).read_text())
        folder = Path(member['model_path']).parent
        for name in ['history.csv','config.json','scales.json']:
            paths[str(folder/name)] = model_state['artifact_sha256'][name]
    for path,expected in paths.items():
        if sha256(path)!=expected:
            raise ValueError(f'Member input or artifact changed: {path}')
    return paths


def export(frame, scores, threshold, windows, deadlines, output, split):
    output.mkdir(parents=True,exist_ok=True)
    metric = selection.threshold_metrics(frame,scores,[threshold],windows,deadlines)
    metric['pr_auc_trapezoidal'] = pr_area(frame.reported_failure_reference,scores)
    pred = frame[previous.nets.baseline.CONTEXT_COLUMNS].copy()
    pred = pred.assign(anomaly_score=scores,is_anomaly=scores>threshold,top_sensor='')
    pred, episodes = previous.nets.baseline.build_alert_episodes(pred)
    events = previous.nets.baseline.event_summary(pred,windows)
    row = metric.iloc[0]
    assert len(episodes)==row.total_episodes
    assert int(episodes.reference_observations.eq(0).sum())==row.pure_outside_episodes
    assert events.flagged_reference_observations.tolist()==[row.window_tp_0,row.window_tp_1]
    for name,table in [('metrics.csv',metric),('predictions.csv.gz',pred.drop(columns='top_sensor')),
                       ('events.csv',events),('episodes.csv',episodes.drop(columns='top_sensor_at_peak'))]:
        previous.nets.baseline.write_csv(table,output/f'{split}_{name}')
    return metric.iloc[0].to_dict()


def search(output):
    if (output/'freeze.json').exists():
        raise FileExistsError('This stability experiment is already frozen.')
    protocol = json.loads((output/'protocol.json').read_text())
    manifest = json.loads((output/'member_manifest.json').read_text())
    if protocol['groups'] != manifest['groups'] or tuple(protocol['recipes']) != RECIPES:
        raise ValueError('Prepared members and scoring definitions must match the declared protocol.')
    member_hashes = verify_members(manifest)
    frames = {split: previous.nets.read_frame(split) for split in ['train','validation']}
    windows = json.loads((previous.nets.DATA/'preprocessing_metadata.json').read_text())['failure_windows']
    floor,deadlines = previous.metric_floor('validation')
    tables = []
    group_calibrations = {}
    for group,seeds in protocol['groups'].items():
        residuals = read_group(manifest,seeds)
        fitted = calibration(residuals['train'])
        group_calibrations[group] = fitted
        scores = {split:recipe_scores(values,fitted) for split,values in residuals.items()}
        for recipe in RECIPES:
            for minutes in protocol['median_minutes']:
                smooth = {split:selection.smooth(frames[split],values[recipe],minutes) for split,values in scores.items()}
                cuts = np.quantile(smooth['train'],previous.QUANTILES)
                table = selection.threshold_metrics(frames['validation'],smooth['validation'],cuts,windows,deadlines)
                table['pr_auc_trapezoidal'] = pr_area(frames['validation'].reported_failure_reference,smooth['validation'])
                checks = previous.checks(table,floor)
                table['eligible'] = checks.all(axis=1)
                for name in checks:
                    table[f'passes_{name}'] = checks[name]
                tables.append(table.assign(group=group,recipe=recipe,minutes=minutes,quantile=previous.QUANTILES))
        print(group,'search complete',sum(int(t.eligible.sum()) for t in tables if t.group.iloc[0]==group),flush=True)
    rows = pd.concat(tables,ignore_index=True)
    summary = rows.groupby(['recipe','minutes','quantile'],sort=False).agg(
        groups=('group','nunique'), all_groups_eligible=('eligible','all'),
        worst_precision=('precision','min'), mean_f1=('f1','mean'),
        worst_outside_episodes=('pure_outside_episodes','max'), worst_recall=('recall','min')).reset_index()
    if not summary.groups.eq(3).all():
        raise ValueError('Every scoring setting requires exactly three member groups.')
    valid = summary[summary.all_groups_eligible & summary.groups.eq(3)].sort_values(
        ['worst_precision','mean_f1','worst_outside_episodes','minutes','recipe','quantile'],
        ascending=[False,False,True,True,True,False],kind='stable')
    chosen = None if valid.empty else valid.iloc[0].to_dict()
    rows.to_csv(output/'validation_search.csv.gz',index=False)
    summary.to_csv(output/'validation_consensus.csv',index=False)
    settings = {}
    if chosen:
        selected_rows = rows[
            rows.recipe.eq(chosen['recipe']) & rows.minutes.eq(chosen['minutes']) & rows['quantile'].eq(chosen['quantile'])]
        assert len(selected_rows)==3 and selected_rows.eligible.all()
        for row in selected_rows.to_dict('records'):
            group = row['group']
            residuals = read_group(manifest,protocol['groups'][group])['validation']
            raw = recipe_scores(residuals,group_calibrations[group])[chosen['recipe']]
            scores = selection.smooth(frames['validation'],raw,int(chosen['minutes']))
            setting = dict(threshold=row['threshold'],calibration=group_calibrations[group])
            settings[group] = setting
            metric = export(frames['validation'],scores,setting['threshold'],windows,deadlines,output/group,'validation')
            assert previous.checks(pd.DataFrame([metric]),floor).all(axis=None)
    result = dict(selection_split='validation',test_values_read=False,chosen=chosen,settings=settings,
                  score_profiles=len(RECIPES)*len(protocol['median_minutes']),cutoff_settings=len(summary),rows=len(rows),
                  group_eligible_counts=rows.groupby('group').eligible.sum().to_dict(),
                  robust_eligible_count=len(valid),robust_precision90_count=int((valid.worst_precision>=.90).sum()),
                  best_worst_group_f1=rows.groupby(['recipe','minutes','quantile']).f1.min().max())
    write_json(output/'selection.json',result)
    sources = [Path(__file__),Path(members.__file__),Path(selection.__file__),Path(previous.__file__),
               output/'protocol.json',output/'member_manifest.json',output/'selection.json',
               output/'validation_search.csv.gz',output/'validation_consensus.csv']
    sources += [previous.PRIOR/f'validation_{name}.csv' for name in ['metrics','failure_events']]
    frozen = dict(test_values_read=False,artifact_sha256={
        **member_hashes,**{str(path.resolve()):sha256(path) for path in sources}})
    verify_frozen(frozen)
    write_json(output/'freeze.json',frozen)
    if chosen is None:
        write_json(output/'decision.json',dict(outcome='retain previous smoothed DAE',
                   reason='No shared setting improves Precision while preserving all validation floors in all three fixed groups.',
                   test_evaluated=False))
    print(json.dumps(result),flush=True)


def evaluate(output):
    if (output/'decision.json').exists():
        raise FileExistsError('This experiment already has a stopping decision.')
    verify_frozen(json.loads((output/'freeze.json').read_text()))
    chosen = json.loads((output/'selection.json').read_text())
    manifest = json.loads((output/'member_manifest.json').read_text())
    protocol = json.loads((output/'protocol.json').read_text())
    frame = previous.nets.read_frame('test')
    windows = json.loads((previous.nets.DATA/'preprocessing_metadata.json').read_text())['failure_windows']
    floor,deadlines = previous.metric_floor('test')
    results = []
    for group,seeds in protocol['groups'].items():
        residuals = np.stack([members.predict_member(manifest['members'][str(seed)],frame) for seed in seeds])
        setting = chosen['settings'][group]
        raw = recipe_scores(residuals,setting['calibration'])[chosen['chosen']['recipe']]
        scores = selection.smooth(frame,raw,int(chosen['chosen']['minutes']))
        metric = export(frame,scores,setting['threshold'],windows,deadlines,output/group,'test')
        checks = previous.checks(pd.DataFrame([metric]),floor).iloc[0]
        results.append(dict(group=group,**metric,all_preserved=bool(checks.all()),
                            precision90=metric['precision']>=.9,failed_checks=','.join(checks.index[~checks])))
    pd.DataFrame(results).to_csv(output/'test_comparison.csv',index=False)
    write_json(output/'decision.json',dict(
        outcome='recommend DAE ensemble' if all(r['all_preserved'] for r in results) else 'retain previous smoothed DAE',
        test_evaluated=True,all_groups_preserved=all(r['all_preserved'] for r in results)))
    verify_frozen(json.loads((output/'freeze.json').read_text()))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['search','evaluate'])
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    args = parser.parse_args()
    (search if args.phase=='search' else evaluate)(args.output_dir.resolve())

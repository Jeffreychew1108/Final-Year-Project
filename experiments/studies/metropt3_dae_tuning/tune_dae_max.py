"""Standalone DAE experiment. Search and freeze on validation, then evaluate in a separate phase."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, confusion_matrix

import dae_max_models as nets
import dae_selection as quality
from tune_dae import sha256, write_json, verify_frozen

OLD = nets.OLD
PRIOR = OLD/'evaluation/refined_baseline'
KINDS = ('mse','mae','group_log_mean','group_log_second','group_log_geo','group_log_max')
QUANTILES = np.unique(np.round(np.r_[np.arange(.90,.9901,.001), np.arange(.9905,.99951,.0005),.9999],7))
ARCHIVED = [config['id'] for config in json.loads((OLD/'protocol.json').read_text())['configs']]
RANK = ['precision','f1','pure_outside_episodes','minutes','config','kind','q']
ASCENDING = [False,False,True,True,True,True,False]


def metric_floor(split):
    row = pd.read_csv(PRIOR/f'{split}_metrics.csv',float_precision='round_trip').iloc[0].to_dict()
    deadlines = pd.read_csv(PRIOR/f'{split}_failure_events.csv').first_alert_in_window.tolist()
    return row,deadlines


def calibrate(errors):
    monitor = errors[int(.85*len(errors)):]
    return np.maximum(np.quantile(monitor,.95,axis=0),1e-4)


def residual_score(errors, scales, kind):
    if errors.ndim != 2 or errors.shape[1]!=7 or not np.isfinite(errors).all() or (errors<0).any():
        raise ValueError('Expected seven finite squared reconstruction errors per row.')
    if kind=='mse':
        return errors.mean(axis=1,dtype=np.float64)
    if kind=='mae':
        return np.sqrt(errors).mean(axis=1,dtype=np.float64)
    normalized = np.log1p(errors / scales)
    groups = np.column_stack([normalized[:,:5].mean(axis=1), normalized[:,5], normalized[:,6]])
    if kind=='group_log_mean':
        return groups.mean(axis=1)
    if kind=='group_log_second':
        return np.median(groups,axis=1)
    if kind=='group_log_geo':
        return np.expm1(np.log1p(groups).mean(axis=1))
    if kind=='group_log_max':
        return groups.max(axis=1)
    raise ValueError(kind)


def pr_area(frame,scores):
    p,r,_ = precision_recall_curve(frame.reported_failure_reference,scores)
    return float(auc(r,p))


def checks(table, floor):
    ok = pd.DataFrame(index=table.index)
    ok['precision_gain'] = table.precision > floor['precision'] + 1e-12
    for name in ['tp','window_tp_0','window_tp_1','f1','accuracy','average_precision_AP','pr_auc_trapezoidal']:
        ok[name] = table[name] >= floor[name] - 1e-12
    # Specificity is nondecreasing iff FP does not increase on an unchanged split.
    ok['specificity'] = table.fp <= floor['fp']
    for name in ['total_episodes','pure_outside_episodes','any_outside_episodes']:
        ok[name] = table[name] <= floor[name]
    ok['event_0_on_time'] = table.timely_0
    ok['event_1_on_time'] = table.timely_1
    return ok


def load_errors(folder):
    with np.load(folder/'errors.npz') as cached:
        return {s:cached[s] for s in ['train','validation']}


def score_grid(config,folder,frames,protocol,windows,floor,deadlines):
    errors = load_errors(folder)
    scales = calibrate(errors['train'])
    results = []
    for kind in KINDS:
        raw = {s:residual_score(errors[s],scales,kind) for s in frames}
        for minutes in protocol['median_minutes']:
            train = quality.smooth(frames['train'],raw['train'],minutes)
            validation = quality.smooth(frames['validation'],raw['validation'],minutes)
            cuts = np.quantile(train,QUANTILES)
            table = quality.threshold_metrics(frames['validation'],validation,cuts,windows,deadlines)
            table['pr_auc_trapezoidal'] = pr_area(frames['validation'],validation)
            table['eligible'] = checks(table,floor).all(axis=1)
            table = table.assign(config=config,kind=kind,minutes=minutes,q=QUANTILES)
            results.append(table)
    return pd.concat(results,ignore_index=True)


def freeze_setting(candidate,seed,frames,out,windows,floor,deadlines):
    config = candidate['config']
    folder = nets.prepare(config,seed,frames,out)
    errors = load_errors(folder)
    scales = calibrate(errors['train'])
    minute = int(candidate['minutes'])
    scores = {s:quality.smooth(frames[s],residual_score(errors[s],scales,candidate['kind']),minute) for s in frames}
    cut = float(np.quantile(scores['train'],candidate['q']))
    validation = quality.threshold_metrics(frames['validation'],scores['validation'],[cut],windows,deadlines)
    validation['pr_auc_trapezoidal'] = pr_area(frames['validation'],scores['validation'])
    passed = checks(validation,floor).iloc[0].to_dict()
    weights = folder/('weights.pt' if config in nets.NEW_IDS else 'model.keras')
    return dict(config=config,kind=candidate['kind'],minutes=minute,q=candidate['q'],seed=seed,threshold=cut,scales=scales.tolist(),
                model_path=str(weights.resolve()),validation=validation.iloc[0].to_dict(),passes=passed,eligible=all(passed.values()))


def search(out):
    if (out/'selection.json').exists():
        raise FileExistsError('Selection already frozen. Use a new output directory for another experiment.')
    protocol = json.loads((out/'protocol.json').read_text())
    assert all((out/'models'/c/'seed_42/receipt.json').exists() for c in nets.NEW_IDS)
    verify_frozen(json.loads((OLD/'frozen_manifest.json').read_text()))
    frames = {s:nets.read_frame(s) for s in ['train','validation']}
    metadata = json.loads((nets.DATA/'preprocessing_metadata.json').read_text())
    windows = metadata['failure_windows']
    floor,deadlines = metric_floor('validation')
    inputs = [Path(__file__),Path(nets.__file__),Path(quality.__file__),nets.ROOT/'dae_model.py',nets.ROOT/'tune_dae.py',
              nets.ROOT/'source/fixed_threshold_baseline.py',out/'protocol.json',nets.DATA/'scaler_parameters.json',
              nets.DATA/'preprocessing_metadata.json',PRIOR/'validation_metrics.csv',PRIOR/'validation_failure_events.csv',
              *[nets.DATA/metadata['data_files'][s] for s in frames]]
    initial_hashes = {str(p.resolve()):sha256(p) for p in inputs}
    tables = []
    for config in [*ARCHIVED,*nets.NEW_IDS]:
        folder = nets.prepare(config,42,frames,out)
        table = score_grid(config,folder,frames,protocol,windows,floor,deadlines)
        initial_hashes[str((folder/'errors.npz').resolve())] = sha256(folder/'errors.npz')
        tables.append(table)
        qualifying = table[table.eligible]
        print(config,len(qualifying),'eligible; best qualifying precision',qualifying.precision.max(),flush=True)
    all_rows = pd.concat(tables,ignore_index=True)
    control = all_rows[(all_rows.config=='a3_n0.1_lr0.001') & (all_rows.kind=='mse') & (all_rows.minutes==30) & (all_rows.q==.99)].iloc[0]
    for name in ['threshold','precision','tp','fp','total_episodes','average_precision_AP','pr_auc_trapezoidal']:
        assert abs(control[name]-floor[name])<1e-12,name
    all_rows.to_csv(out/'validation_search.csv.gz',index=False)
    eligible = all_rows[all_rows.eligible].sort_values(RANK,ascending=ASCENDING,kind='stable')
    nominees = eligible.drop_duplicates('config').head(2)
    gates = []
    for nominee in nominees.to_dict('records'):
        triple = [freeze_setting(nominee,seed,frames,out,windows,floor,deadlines) for seed in [42,0,1]]
        assert triple[0]['eligible'] and abs(triple[0]['threshold']-nominee['threshold'])<1e-15
        gates.append(triple)
    chosen = next((g for g in gates if all(s['eligible'] for s in g)),gates[0] if gates else [])
    for group in gates:
        for row in group:
            initial_hashes[row['model_path']] = sha256(row['model_path'])
    summary = {'created_at':datetime.now(timezone.utc).isoformat(),'validation_rows':len(frames['validation']),
               'profiles':len(tables)*len(KINDS)*len(protocol['median_minutes']),'cutoffs':len(all_rows),
               'eligible':len(eligible),'eligible_90':int((eligible.precision>=.9).sum()),
               'validation_control':control.to_dict(),'best_eligible_per_network':eligible.drop_duplicates('config').to_dict('records'),
               'diagnostic_best_f1':all_rows.sort_values(['f1','precision'],ascending=False).iloc[0].to_dict(),
               'shortlisted':gates,'chosen':chosen,'selection_split':'validation','test_values_read':False}
    write_json(out/'selection.json',summary)
    for p in [out/'selection.json',out/'validation_search.csv.gz']:
        initial_hashes[str(p.resolve())] = sha256(p)
    manifest = dict(test_values_read=False,artifact_sha256=initial_hashes)
    verify_frozen(manifest)
    write_json(out/'freeze.json',manifest)
    print('FROZEN',summary['eligible'],[(s['config'],s['kind'],s['minutes'],s['q'],s['eligible']) for s in chosen],flush=True)


def evaluate(out):
    freeze = json.loads((out/'freeze.json').read_text())
    verify_frozen(freeze)
    choice = json.loads((out/'selection.json').read_text())
    if (out/'decision.json').exists():
        raise FileExistsError('Frozen evaluation is complete.')
    if not choice['chosen']:
        write_json(out/'decision.json',dict(outcome='retain incumbent',reason='No validation qualifier',test_evaluated=False))
        return
    metadata = json.loads((nets.DATA/'preprocessing_metadata.json').read_text())
    windows = metadata['failure_windows']
    validation = nets.read_frame('validation')
    # Verify the full selected model-to-flags path on validation before reading test sensor values.
    for row in choice['chosen']:
        errors = nets.infer(Path(row['model_path']).parent,row['config'],validation)
        with np.load(Path(row['model_path']).parent/'errors.npz') as cache:
            np.testing.assert_array_equal(errors,cache['validation'])
        prefix = validation.iloc[:2048]
        short = nets.infer(Path(row['model_path']).parent,row['config'],prefix)
        np.testing.assert_allclose(short,errors[:len(prefix)],rtol=0,atol=1e-6)
        raw = residual_score(errors,np.array(row['scales']),row['kind'])
        clean_scores = quality.smooth(validation,raw,row['minutes'])
        np.testing.assert_allclose(clean_scores[:len(prefix)],quality.smooth(prefix,raw[:len(prefix)],row['minutes']),rtol=0,atol=1e-14)
    write_json(out/'before_test.json',dict(freeze_sha256=sha256(out/'freeze.json'),selected_models_validation_reloaded=True))
    test = nets.read_frame('test')
    floor,deadlines = metric_floor('test')
    rows, event_tables = [],[]
    for setting in choice['chosen']:
        errors = nets.infer(Path(setting['model_path']).parent,setting['config'],test)
        raw = residual_score(errors,np.array(setting['scales']),setting['kind'])
        scores = quality.smooth(test,raw,setting['minutes'])
        flags = scores>setting['threshold']
        metric = quality.threshold_metrics(test,scores,[setting['threshold']],windows,deadlines)
        metric['pr_auc_trapezoidal'] = pr_area(test,scores)
        row = metric.iloc[0].to_dict()
        predicted = test[nets.baseline.CONTEXT_COLUMNS].assign(anomaly_score=scores,is_anomaly=flags,top_sensor='')
        predicted,episodes = nets.baseline.build_alert_episodes(predicted)
        events = nets.baseline.event_summary(predicted,windows)
        np.testing.assert_array_equal(confusion_matrix(test.reported_failure_reference,flags,labels=[False,True]),[[row['tn'],row['fp']],[row['fn'],row['tp']]])
        assert len(episodes)==row['total_episodes'] and int(episodes.reference_observations.eq(0).sum())==row['pure_outside_episodes']
        assert events.flagged_reference_observations.tolist()==[row['window_tp_0'],row['window_tp_1']]
        passed = checks(metric,floor).iloc[0]
        row.update(seed=setting['seed'],all_preserved=bool(passed.all()),precision90=row['precision']>=.90,
                   failed_checks=','.join(passed.index[~passed]),validation_passed=setting['eligible'])
        rows.append(row)
        event_tables.append(events.assign(seed=setting['seed']))
        if setting['seed']==42:
            nets.baseline.write_csv(predicted.drop(columns='top_sensor'),out/'test_predictions.csv.gz')
    pd.DataFrame(rows).to_csv(out/'test_metrics.csv',index=False)
    pd.concat(event_tables,ignore_index=True).to_csv(out/'test_events.csv',index=False)
    qualified = all(r['all_preserved'] and r['validation_passed'] for r in rows)
    decision = dict(outcome='recommend new standalone DAE' if qualified else 'retain incumbent',test_evaluated=True,
                    all_seeds_preserved=qualified,primary_passed=rows[0]['all_preserved'],primary_precision90=rows[0]['precision90'],
                    previous_test=floor,primary=rows[0],examined_test=True)
    verify_frozen(freeze)
    write_json(out/'decision.json',decision)
    print('TEST',[(r['seed'],r['precision'],r['recall'],r['f1'],r['failed_checks']) for r in rows],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['search','evaluate'])
    parser.add_argument('--out',type=Path,default=nets.DEFAULT)
    args = parser.parse_args()
    (search if args.phase=='search' else evaluate)(args.out.resolve())

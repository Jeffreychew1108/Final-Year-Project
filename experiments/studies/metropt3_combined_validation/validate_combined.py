"""Validation-selected IF+DAE fusion and frozen exploratory evaluation."""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

import combined_components as components

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
sys.path.insert(0,str(WORKSPACE/'studies/metropt3_dae_tuning'))
import dae_selection as metrics
import tune_dae_max as previous
from tune_dae import sha256, write_json, verify_frozen

OUTPUT = ROOT/'results/2026-11-01'
IF_PRIOR = WORKSPACE/'studies/metropt3_if_tuning/results/2026-10-26-precision/final'
DAE_PRIOR = WORKSPACE/'studies/metropt3_dae_tuning/results/2026-10-27/evaluation/refined_baseline'
FUSIONS = ('minimum','maximum','if_weight_0.25','if_weight_0.50','if_weight_0.75','geometric_mean','harmonic_mean')


def load_scores(manifest):
    result = {}
    for seed,member in manifest['members'].items():
        with np.load(member['score_path']) as saved:
            result[seed] = {
                split: {'IF':saved[f'if_{split}'].astype(np.float64), 'DAE':saved[f'dae_{split}'].astype(np.float64)}
                for split in ['train','validation']}
    return result


def normalize(training, values, cutoff, kind):
    train = np.asarray(training,dtype=np.float64)
    value = np.asarray(values,dtype=np.float64)
    if kind=='ratio':
        if not np.isfinite(cutoff) or cutoff<=0:
            raise ValueError('Positive component cutoff required.')
        return value/float(cutoff)
    if kind=='ecdf':
        return np.searchsorted(np.sort(train),value,side='right')/(len(train)+1)
    raise ValueError(kind)


def fuse(left, right, rule):
    if rule=='minimum': return np.minimum(left,right)
    if rule=='maximum': return np.maximum(left,right)
    if rule.startswith('if_weight_'):
        weight = float(rule.removeprefix('if_weight_'))
        return weight*left+(1-weight)*right
    if rule=='geometric_mean': return np.sqrt(left*right)
    if rule=='harmonic_mean':
        return np.divide(2*left*right,left+right,out=np.zeros_like(left),where=left+right>0)
    raise ValueError(rule)


def pair_scores(cached, manifest, left_seed, right_seed, norm, rule, split):
    left = cached[str(left_seed)]
    right = cached[str(right_seed)]
    left_cut = manifest['members'][str(left_seed)]['cutoffs']['IF']
    right_cut = manifest['members'][str(right_seed)]['cutoffs']['DAE']
    return fuse(normalize(left['train']['IF'],left[split]['IF'],left_cut,norm),
                normalize(right['train']['DAE'],right[split]['DAE'],right_cut,norm),rule)


def area(frame, scores):
    p,r,_ = precision_recall_curve(frame.reported_failure_reference,scores)
    return float(auc(r,p))


def evaluate_scores(frame, scores, cutoffs, windows, deadlines):
    table = metrics.threshold_metrics(frame,scores,np.asarray(cutoffs,dtype=np.float64),windows,deadlines)
    table['pr_auc_trapezoidal'] = area(frame,scores)
    return table


def reference(split):
    individual = {name:pd.read_csv(path/f'{split}_metrics.csv',float_precision='round_trip').iloc[0].to_dict()
                  for name,path in [('IF',IF_PRIOR),('DAE',DAE_PRIOR)]}
    event_tables = {name:pd.read_csv(path/f'{split}_failure_events.csv') for name,path in [('IF',IF_PRIOR),('DAE',DAE_PRIOR)]}
    floors = {}
    larger = ['tp','precision','f1','accuracy','average_precision_AP','pr_auc_trapezoidal','window_tp_0','window_tp_1']
    for key in larger:
        if key.startswith('window_tp_'):
            i = int(key[-1])
            floors[key] = max(t.flagged_reference_observations.iloc[i] for t in event_tables.values())
        else:
            floors[key] = max(r[key] for r in individual.values())
    for key in ['total_episodes','pure_outside_episodes','any_outside_episodes']:
        values = []
        for name,path in [('IF',IF_PRIOR),('DAE',DAE_PRIOR)]:
            if key in individual[name]:
                values.append(individual[name][key])
            else:
                e = pd.read_csv(path/f'{split}_alert_episodes.csv')
                values.append(len(e) if key=='total_episodes' else
                              int(e.reference_observations.eq(0).sum()) if key=='pure_outside_episodes' else
                              int((e.alert_observations>e.reference_observations).sum()))
        floors[key] = min(values)
    floors['fp'] = min(r['fp'] for r in individual.values())
    deadlines = [str(min(pd.to_datetime(t.first_alert_in_window.iloc[i]) for t in event_tables.values())) for i in range(2)]
    return floors,deadlines,individual,event_tables


def gates(table, floors, strict_precision=True):
    checks = pd.DataFrame(index=table.index)
    checks['precision'] = table.precision > floors['precision']+1e-12 if strict_precision else table.precision>=floors['precision']-1e-12
    for key in ['tp','window_tp_0','window_tp_1','f1','accuracy','average_precision_AP','pr_auc_trapezoidal']:
        checks[key] = table[key]>=floors[key]-1e-12
    checks['specificity'] = table.fp<=floors['fp']
    for key in ['total_episodes','pure_outside_episodes','any_outside_episodes']:
        checks[key] = table[key]<=floors[key]
    checks['timely_0'] = table.timely_0
    checks['timely_1'] = table.timely_1
    return checks


def export(frame, scores, cutoff, windows, deadlines, output, name, split):
    output.mkdir(parents=True,exist_ok=True)
    metric = evaluate_scores(frame,scores,[cutoff],windows,deadlines).iloc[0].to_dict()
    pred = frame[previous.nets.baseline.CONTEXT_COLUMNS].copy()
    pred = pred.assign(anomaly_score=scores,is_anomaly=scores>cutoff,top_sensor='')
    pred,episodes = previous.nets.baseline.build_alert_episodes(pred)
    events = previous.nets.baseline.event_summary(pred,windows)
    assert len(episodes)==metric['total_episodes']
    assert int(episodes.reference_observations.eq(0).sum())==metric['pure_outside_episodes']
    assert events.flagged_reference_observations.tolist()==[metric['window_tp_0'],metric['window_tp_1']]
    for suffix,table in [('metrics.csv',pd.DataFrame([metric])),('predictions.csv.gz',pred.drop(columns='top_sensor')),
                         ('events.csv',events),('episodes.csv',episodes.drop(columns='top_sensor_at_peak'))]:
        previous.nets.baseline.write_csv(table,output/f'{name}_{split}_{suffix}')
    return metric,events


def pair_metric(cached,manifest,pair,candidate,frames,windows,floors,deadlines):
    left,right = pair
    train = pair_scores(cached,manifest,left,right,candidate['normalization'],candidate['fusion'],'train')
    cut = float(np.quantile(train,candidate['quantile']))
    score = pair_scores(cached,manifest,left,right,candidate['normalization'],candidate['fusion'],'validation')
    table = evaluate_scores(frames['validation'],score,[cut],windows,deadlines)
    checks = gates(table,floors).iloc[0]
    row = dict(if_seed=left,dae_seed=right,threshold=cut,**table.iloc[0].drop('threshold').to_dict(),
               passed=bool(checks.all()),failed=','.join(checks.index[~checks]))
    return row


def search(output):
    if (output/'freeze.json').exists(): raise FileExistsError('Combined selection is frozen.')
    protocol = json.loads((output/'protocol.json').read_text())
    manifest = json.loads((output/'component_manifest.json').read_text())
    components.verify_manifest(manifest)
    frames = components.load_frames(['train','validation'])
    windows = json.loads((previous.nets.DATA/'preprocessing_metadata.json').read_text())['failure_windows']
    floors,deadlines,_,_ = reference('validation')
    cached = load_scores(manifest)
    rows = []
    for norm in protocol['normalizations']:
        for rule in FUSIONS:
            train = pair_scores(cached,manifest,42,42,norm,rule,'train')
            validation = pair_scores(cached,manifest,42,42,norm,rule,'validation')
            cuts = np.quantile(train,previous.QUANTILES)
            table = evaluate_scores(frames['validation'],validation,cuts,windows,deadlines)
            table = table.assign(normalization=norm,fusion=rule,quantile=previous.QUANTILES)
            table['eligible'] = gates(table,floors).all(axis=1)
            rows.append(table)
    grid = pd.concat(rows,ignore_index=True)
    grid.to_csv(output/'validation_search.csv',index=False)
    eligible = grid[grid.eligible].sort_values(
        ['precision','f1','pure_outside_episodes','normalization','fusion','quantile'],
        ascending=[False,False,True,True,True,False],kind='stable')
    nominees = eligible.drop_duplicates('normalization').head(2)
    pairlist = list(itertools.product(protocol['seeds'],repeat=2))
    candidates = []
    for nominee in nominees.to_dict('records'):
        repeats = [pair_metric(cached,manifest,pair,nominee,frames,windows,floors,deadlines) for pair in pairlist]
        assert abs(repeats[0]['threshold']-nominee['threshold'])<1e-14
        candidates.append(dict(primary=nominee,repeats=repeats,stable=all(r['passed'] for r in repeats)))
    selected = next((c for c in candidates if c['stable']),candidates[0] if candidates else None)
    controls = []
    for left,right in pairlist:
        for name,rule in [('AND','minimum'),('OR','maximum')]:
            score = pair_scores(cached,manifest,left,right,'ratio',rule,'validation')
            boolean = ((cached[str(left)]['validation']['IF']>manifest['members'][str(left)]['cutoffs']['IF']) &
                       (cached[str(right)]['validation']['DAE']>manifest['members'][str(right)]['cutoffs']['DAE'])) if name=='AND' else (
                      (cached[str(left)]['validation']['IF']>manifest['members'][str(left)]['cutoffs']['IF']) |
                      (cached[str(right)]['validation']['DAE']>manifest['members'][str(right)]['cutoffs']['DAE']))
            assert np.array_equal(score>1,boolean)
            table = evaluate_scores(frames['validation'],score,[1.],windows,deadlines)
            checks = gates(table,floors).iloc[0]
            row = dict(if_seed=left,dae_seed=right,rule=name,**table.iloc[0].to_dict(),
                       composite_passed=bool(checks.all()),failed=','.join(checks.index[~checks]))
            controls.append(row)
            if left==right==42:
                export(frames['validation'],score,1.,windows,deadlines,output,name,'validation')
    pd.DataFrame(controls).to_csv(output/'validation_controls.csv',index=False)
    result = dict(selection_split='validation',test_values_read=False,selected=selected,candidates=candidates,
                  continuous_profiles=len(rows),threshold_rows=len(grid),eligible_rows=len(eligible),
                  composite_validation_floors=floors,validation_deadlines=deadlines,pairs=pairlist,
                  controls=['AND','OR'],primary=[42,42],test_status='Previously examined, exploratory')
    write_json(output/'selection.json',result)
    own = [output/name for name in ['protocol.json','component_manifest.json','selection.json','validation_search.csv','validation_controls.csv']]
    code = [Path(__file__),Path(components.__file__),Path(metrics.__file__),Path(previous.__file__)]
    references = [path/f'validation_{name}.csv' for path in [IF_PRIOR,DAE_PRIOR] for name in ['metrics','failure_events']]
    frozen = dict(test_values_read=False,artifact_sha256={**manifest['artifact_sha256'],
        **{str(p.resolve()):sha256(p) for p in [*own,*code,*references]}})
    verify_frozen(frozen)
    write_json(output/'freeze.json',frozen)
    print('FROZEN',len(grid),'cuts;',len(eligible),'eligible; selected',None if selected is None else selected['primary'],flush=True)


def individual_checks(frame,scores,threshold,row,split,benchmark):
    path = IF_PRIOR if benchmark=='IF' else DAE_PRIOR
    old = pd.read_csv(path/f'{split}_metrics.csv',float_precision='round_trip').iloc[0].to_dict()
    events = pd.read_csv(path/f'{split}_failure_events.csv')
    own_deadlines = events.first_alert_in_window.tolist()
    windows = json.loads((previous.nets.DATA/'preprocessing_metadata.json').read_text())['failure_windows']
    own_table = pd.DataFrame([row])
    times = pd.DatetimeIndex(frame.timestamp)
    active = np.asarray(scores)>threshold
    observed = [w for w in windows if ((times>=pd.Timestamp(w['Start'])) & (times<=pd.Timestamp(w['End']))).any()]
    for i,(window,deadline) in enumerate(zip(observed,own_deadlines)):
        early = (times>=pd.Timestamp(window['Start'])) & (times<=pd.Timestamp(window['End'])) & (times<=pd.Timestamp(deadline))
        own_table[f'timely_{i}'] = bool(active[early].any())
    for i in range(2): old[f'window_tp_{i}']=events.flagged_reference_observations.iloc[i]
    for key in ['total_episodes','pure_outside_episodes','any_outside_episodes']:
        if key not in old:
            e = pd.read_csv(path/f'{split}_alert_episodes.csv')
            old[key] = len(e) if key=='total_episodes' else int(e.reference_observations.eq(0).sum()) if key=='pure_outside_episodes' else int((e.alert_observations>e.reference_observations).sum())
    checks = gates(own_table,old,strict_precision=False).iloc[0]
    return dict(all_preserved=bool(checks.all()),failed=','.join(checks.index[~checks]))


def evaluate(output):
    if (output/'decision.json').exists(): raise FileExistsError('Combined evaluation is complete.')
    freeze = json.loads((output/'freeze.json').read_text())
    verify_frozen(freeze)
    selected = json.loads((output/'selection.json').read_text())
    manifest = json.loads((output/'component_manifest.json').read_text())
    cached = load_scores(manifest)
    frame = components.load_frames(['test'])['test']
    windows = json.loads((previous.nets.DATA/'preprocessing_metadata.json').read_text())['failure_windows']
    floors,deadlines,_,_ = reference('test')
    for seed,member in manifest['members'].items():
        cached[seed]['test'] = components.predict_pair(member,frame)
    for name,path in [('IF',IF_PRIOR),('DAE',DAE_PRIOR)]:
        source = pd.read_csv(path/'test_predictions.csv.gz',float_precision='round_trip',parse_dates=['timestamp'])
        assert np.array_equal(source.timestamp,frame.timestamp)
        np.testing.assert_allclose(cached['42']['test'][name],source.anomaly_score,rtol=0,atol=1e-14)
    all_rows = []
    event_tables = []
    recipes = [('AND','ratio','minimum',None),('OR','ratio','maximum',None)]
    if selected['selected']:
        c = selected['selected']['primary']
        recipes.append(('selected',c['normalization'],c['fusion'],c['quantile']))
    for left,right in selected['pairs']:
        for name,norm,rule,q in recipes:
            cut = 1. if q is None else float(np.quantile(pair_scores(cached,manifest,left,right,norm,rule,'train'),q))
            score = pair_scores(cached,manifest,left,right,norm,rule,'test')
            boolean = (cached[str(left)]['test']['IF']>manifest['members'][str(left)]['cutoffs']['IF'])
            second = (cached[str(right)]['test']['DAE']>manifest['members'][str(right)]['cutoffs']['DAE'])
            if name in ['AND','OR']: assert np.array_equal(score>cut,boolean&second if name=='AND' else boolean|second)
            if left==right==42:
                row,events = export(frame,score,cut,windows,deadlines,output,name,'test')
            else:
                row = evaluate_scores(frame,score,[cut],windows,deadlines).iloc[0].to_dict()
                pred = frame[previous.nets.baseline.CONTEXT_COLUMNS].assign(anomaly_score=score,is_anomaly=score>cut,top_sensor='')
                pred,_ = previous.nets.baseline.build_alert_episodes(pred)
                events = previous.nets.baseline.event_summary(pred,windows)
            composite = gates(pd.DataFrame([row]),floors).iloc[0]
            result = dict(if_seed=left,dae_seed=right,rule=name,**row,precision90=row['precision']>=.9,
                          composite_passed=bool(composite.all()),composite_failed=','.join(composite.index[~composite]))
            for benchmark in ['IF','DAE']:
                comparison = individual_checks(frame,score,cut,row,'test',benchmark)
                result[f'{benchmark}_preserved']=comparison['all_preserved']
                result[f'{benchmark}_failed']=comparison['failed']
            all_rows.append(result)
            event_tables.append(events.assign(if_seed=left,dae_seed=right,rule=name))
        print('pair',left,right,'evaluated',flush=True)
    table = pd.DataFrame(all_rows)
    table.to_csv(output/'test_comparison.csv',index=False)
    pd.concat(event_tables,ignore_index=True).to_csv(output/'test_events.csv',index=False)
    replacement = False
    if selected['selected']:
        challenger = table[table.rule.eq('selected')]
        replacement = selected['selected']['stable'] and bool(challenger.composite_passed.all())
    write_json(output/'decision.json',dict(recommend_combined_replacement=replacement,
        primary_validation_candidate_exists=selected['selected'] is not None,
        primary_validation_candidate_robust=False if not selected['selected'] else selected['selected']['stable'],
        target_precision=.9,test_status='Exploratory, previously examined',
        primary_test=table[(table.if_seed==42)&(table.dae_seed==42)].to_dict('records'),
        pair_ranges=table.groupby('rule')[['precision','recall','f1','total_episodes','pure_outside_episodes']].agg(['min','max']).to_json(),
        interpretation='Assess strict composite dominance and each individual benchmark separately.'))
    verify_frozen(freeze)
    write_json(output/'evaluation_manifest.json',dict(artifact_sha256={
        str(p.resolve()):sha256(p) for p in output.iterdir() if p.is_file() and p.name not in ['progress.json','evaluation_manifest.json']}))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['search','evaluate'])
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    args = parser.parse_args()
    (search if args.phase=='search' else evaluate)(args.output_dir.resolve())

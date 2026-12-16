"""Validation-only selection and frozen exploratory test of temporal IF+DAE alarms.

Run search before evaluate. No model fitting, future backfill or label inputs to
the policy. Decision metrics and the unchanged supporting score AP are separate.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
WORKSPACE=ROOT.parents[1]
PRIOR=ROOT/'results/2026-11-01'
OUTPUT=ROOT/'results/2026-11-04-temporal'
DATA=ROOT.parents[2]/'outputs/metropt3_preprocessing'
SEEDS=[42,0,1]
PAIRS=list(itertools.product(SEEDS,repeat=2))
CONTEXT=['timestamp','split','segment_id','operating_cycle_id','COMP','reported_failure_reference']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda:source.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def write_json(path,value):
    def clean(x):
        if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)): return [clean(v) for v in x]
        if isinstance(x,np.generic): return clean(x.item())
        if isinstance(x,float) and not np.isfinite(x): return None
        return x
    Path(path).write_text(json.dumps(clean(value),indent=2,allow_nan=False)+'\n')


def verify(hashes):
    for path,expected in hashes.items():
        if sha(path)!=expected: raise ValueError(f'Frozen artifact changed: {path}')


def read_frame(split):
    frame=pd.read_csv(DATA/f'metropt3_{split}.csv.gz',usecols=CONTEXT,parse_dates=['timestamp'])
    assert frame.split.eq(split).all()
    return frame


def metric_context(frame,windows):
    times=pd.DatetimeIndex(frame.timestamp).as_unit('ns')
    if times.isna().any() or not times.is_monotonic_increasing: raise ValueError('Invalid chronology')
    segment=frame.segment_id.to_numpy()
    reset=np.r_[True,(segment[1:]!=segment[:-1])|(np.diff(times.asi8)>20_000_000_000)]
    y=frame.reported_failure_reference.to_numpy()
    if not np.isin(y,[0,1]).all(): raise ValueError('Invalid reference labels')
    observed=[]
    for window in windows:
        mask=np.asarray((times>=pd.Timestamp(window['Start']))&(times<=pd.Timestamp(window['End'])))
        if mask.any(): observed.append((window,mask))
    return dict(times=times,seconds=(times.asi8-times.asi8[0])/1e9,segments=segment,
                reset=reset,y=y.astype(bool),windows=observed)


def decision_metrics(context,flags):
    flags=np.asarray(flags)
    if flags.dtype!=bool or flags.shape!=context['y'].shape: raise ValueError('Boolean aligned flags required')
    y=context['y']
    tp=int(np.count_nonzero(flags&y)); fp=int(np.count_nonzero(flags&~y))
    fn=int(y.sum())-tp; tn=len(y)-int(y.sum())-fp
    start=flags&(context['reset']|~np.r_[False,flags[:-1]])
    ids=np.cumsum(start)
    total=int(start.sum())
    touching=len(np.unique(ids[flags&y]))
    any_outside=len(np.unique(ids[flags&~y]))
    row=dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else 0.,
             recall=tp/(tp+fn) if tp+fn else 0.,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
             accuracy=(tp+tn)/len(y),specificity=tn/(tn+fp) if tn+fp else 0.,
             observations=len(y),reference_positive_rows=int(y.sum()),alert_rows=tp+fp,
             total_episodes=total,pure_outside_episodes=total-touching,any_outside_episodes=any_outside)
    detected=0
    for i,(window,mask) in enumerate(context['windows']):
        active=np.flatnonzero(flags&mask)
        row[f'window_tp_{i}']=int(len(active))
        row[f'first_alert_{i}']=str(context['times'][active[0]]) if len(active) else None
        row[f'delay_minutes_{i}']=(context['times'][active[0]]-pd.Timestamp(window['Start'])).total_seconds()/60 if len(active) else None
        detected+=bool(len(active))
    row['events_detected']=detected
    return row


def preserves(row,benchmark):
    failed=[]
    for key in ['precision','f1','tp','accuracy']:
        if row[key]<benchmark[key]-1e-12: failed.append(key)
    if row['fp']>benchmark['fp']: failed.append('fp')
    for key in ['total_episodes','pure_outside_episodes','any_outside_episodes']:
        if row[key]>benchmark[key]: failed.append(key)
    for i in range(2):
        if row[f'window_tp_{i}']<benchmark[f'window_tp_{i}']: failed.append(f'window_tp_{i}')
        deadline=benchmark[f'first_alert_{i}']
        first=row[f'first_alert_{i}']
        if deadline is not None and (first is None or pd.Timestamp(first)>pd.Timestamp(deadline)):
            failed.append(f'timely_{i}')
    return failed


def grid():
    result=[]
    for ie,de,opening,grace in itertools.product([.98,.99,1.,1.01],[.98,1.,1.02],[0,30,60],[0,30,60,120,180,300]):
        for support in (['unconditional'] if grace==0 else ['unconditional','either']):
            result.append(dict(policy_id=f'p{len(result):03}',if_entry=ie,dae_entry=de,
                               opening_seconds=opening,grace_seconds=grace,support=support))
    assert len(result)==396
    return result


def apply(context,left,right,policy):
    from temporal_policy import temporal_alerts
    params={k:v for k,v in policy.items() if k!='policy_id'}
    return temporal_alerts(context['seconds'],context['segments'],left,right,**params)


def benchmark_rows(context,left,right):
    return {name:decision_metrics(context,flags) for name,flags in
            [('IF',left>1),('DAE',right>1),('AND',(left>1)&(right>1))]}


def assess(row,bench):
    failures={name:preserves(row,b) for name,b in bench.items()}
    earlier=any(row[f'first_alert_{i}'] is not None and
                (bench['AND'][f'first_alert_{i}'] is None or
                 pd.Timestamp(row[f'first_alert_{i}'])<pd.Timestamp(bench['AND'][f'first_alert_{i}'])) for i in range(2))
    return dict(and_passed=not failures['AND'],composite_passed=not failures['IF'] and not failures['DAE'],
                AND_failed=','.join(failures['AND']),IF_failed=','.join(failures['IF']),DAE_failed=','.join(failures['DAE']),
                precision_gain=row['precision']-bench['AND']['precision'],
                improved=earlier or any(row[k]>bench['AND'][k]+1e-12 for k in ['precision','recall','f1']) or
                         any(row[k]<bench['AND'][k] for k in ['total_episodes','pure_outside_episodes','any_outside_episodes']))


def ratios(cached,manifest,pair,split):
    a,b=map(str,pair)
    return (cached[a][f'if_{split}']/manifest['members'][a]['cutoffs']['IF'],
            cached[b][f'dae_{split}']/manifest['members'][b]['cutoffs']['DAE'])


def select(table):
    stats=table.groupby('policy_id',sort=False).agg(all_pair_AND=('and_passed','all'),
           all_pair_composite=('composite_passed','all'),min_precision_gain=('precision_gain','min'))
    primary=table[(table.if_seed==42)&(table.dae_seed==42)].set_index('policy_id')
    stats=stats.join(primary[['and_passed','improved','precision','f1','total_episodes','pure_outside_episodes']])
    rank=['all_pair_composite','min_precision_gain','f1','pure_outside_episodes','total_episodes','policy_id']
    ascending=[False,False,False,True,True,True]
    def best(mask):
        eligible=stats[mask].reset_index().sort_values(rank,ascending=ascending,kind='stable')
        return None if eligible.empty else eligible.iloc[0].to_dict()
    chosen=best(stats.all_pair_AND&stats.improved)
    diagnostic=best(stats.and_passed&stats.improved) if chosen is None else None
    return chosen,diagnostic,stats.reset_index()


def search(output):
    if (output/'protocol.json').exists(): raise FileExistsError('Use a new output directory; protocol already declared')
    output.mkdir(parents=True)
    policies=grid()
    protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(),selection_split='validation',
        test_values_read=False,policies=policies,pairs=PAIRS,primary=[42,42],
        decision_gate='Noninferior to pair-specific AND on P,F1,TP,FP,accuracy,event coverage/first alert and all three episode counts; primary improves',
        ranking='All-pair IF+DAE decision preservation, worst-pair Precision gain, primary F1, lower outside/total episodes, ID',
        fallback='If no robust setting: retain AND; freeze at most one primary-eligible diagnostic, no promotion',
        ap='Unchanged min(IF ratio,DAE ratio) supporting-score AP; never AP from Boolean policy',
        test_status='Previously examined period; exploratory; 90% target reported after freezing, never used for selection',
        reference_labels='Reported failure windows are incomplete reference labels',
        reset='Original segment change or timestamp gap >20 seconds; no backfill')
    write_json(output/'protocol.json',protocol)
    start_paths=[Path(__file__),ROOT/'temporal_policy.py',WORKSPACE/'diagnostics/2026-11-04-temporal-combined-plan.md',
                 output/'protocol.json',PRIOR/'component_manifest.json',PRIOR/'primary_comparison.csv',DATA/'metropt3_test.csv.gz']
    started_hashes={str(p.resolve()):sha(p) for p in start_paths}
    write_json(output/'search_started.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
               test_values_read=False,test_file_hashed_only=True,artifact_sha256=started_hashes))
    manifest=json.loads((PRIOR/'component_manifest.json').read_text())
    verify(manifest['artifact_sha256'])
    cached={}
    for seed,member in manifest['members'].items():
        with np.load(member['score_path']) as saved:
            cached[seed]={key:saved[key].astype(np.float64) for key in ['if_validation','dae_validation']}
    windows=json.loads((DATA/'preprocessing_metadata.json').read_text())['failure_windows']
    frame=read_frame('validation'); context=metric_context(frame,windows)
    rows=[];controls=[]
    for pair in PAIRS:
        left,right=ratios(cached,manifest,pair,'validation')
        bench=benchmark_rows(context,left,right)
        if pair==(42,42):
            saved=pd.read_csv(PRIOR/'primary_comparison.csv',float_precision='round_trip')
            for name,row in bench.items():
                label='Smoothed DAE' if name=='DAE' else 'Combined AND' if name=='AND' else 'IF'
                # The saved report uses short model names; counts are authoritative.
                old=saved[(saved['split']=='validation')&saved['model'].isin([name,label])]
                if len(old)!=1: raise ValueError(f'Missing primary reference {name}')
                for key in ['tp','fp','fn','tn','total_episodes','pure_outside_episodes']:
                    assert row[key]==old.iloc[0][key],(name,key,row[key],old.iloc[0][key])
        for name,row in bench.items(): controls.append(dict(if_seed=pair[0],dae_seed=pair[1],rule=name,**row))
        for policy in policies:
            row=decision_metrics(context,apply(context,left,right,policy))
            rows.append(dict(if_seed=pair[0],dae_seed=pair[1],**policy,**row,**assess(row,bench)))
        print('validation pair',pair,'complete',flush=True)
    table=pd.DataFrame(rows)
    table.to_csv(output/'validation_search.csv',index=False)
    pd.DataFrame(controls).to_csv(output/'validation_controls.csv',index=False)
    chosen,diagnostic,stats=select(table)
    stats.to_csv(output/'validation_stability.csv',index=False)
    policy_by_id={p['policy_id']:p for p in policies}
    nominees=[]
    if chosen: nominees.append(dict(role='selected',policy=policy_by_id[chosen['policy_id']],summary=chosen))
    if diagnostic: nominees.append(dict(role='diagnostic',policy=policy_by_id[diagnostic['policy_id']],summary=diagnostic))
    selection=dict(selection_split='validation',test_values_read=False,selected=chosen,diagnostic=diagnostic,
                   nominees=nominees,settings=len(policies),pair_comparisons=len(table),
                   primary_AND_preserving=int(stats.and_passed.sum()),all_pair_AND_preserving=int(stats.all_pair_AND.sum()),
                   all_pair_composite=int(stats.all_pair_composite.sum()),precision90_validation=int(table.precision.ge(.9).sum()))
    write_json(output/'selection.json',selection)
    own=[Path(__file__),ROOT/'temporal_policy.py',WORKSPACE/'diagnostics/2026-11-04-temporal-combined-plan.md',
         output/'protocol.json',output/'selection.json',output/'validation_search.csv',output/'validation_controls.csv',output/'validation_stability.csv',PRIOR/'component_manifest.json']
    verify(started_hashes)
    hashes={**manifest['artifact_sha256'],**started_hashes,**{str(p.resolve()):sha(p) for p in own},
            str((output/'search_started.json').resolve()):sha(output/'search_started.json')}
    verify(hashes)
    write_json(output/'freeze.json',dict(test_values_read=False,created_utc=datetime.now(timezone.utc).isoformat(),artifact_sha256=hashes))
    print('FROZEN',json.dumps(selection),flush=True)


def export(frame,context,left,right,flags,output,name,split,windows):
    # Use the existing episode/event exporter after the choice is frozen.
    import combined_components as components
    score=np.minimum(left,right)
    pred=frame.assign(anomaly_score=score,is_anomaly=flags,top_sensor='')
    pred,episodes=components.baseline.build_alert_episodes(pred)
    events=components.baseline.event_summary(pred,windows)
    metric=decision_metrics(context,flags)
    assert len(episodes)==metric['total_episodes']
    assert int(episodes.reference_observations.eq(0).sum())==metric['pure_outside_episodes']
    assert events.flagged_reference_observations.tolist()==[metric[f'window_tp_{i}'] for i in range(2)]
    pred.drop(columns='top_sensor').to_csv(output/f'{name}_{split}_predictions.csv.gz',index=False)
    episodes.drop(columns='top_sensor_at_peak').to_csv(output/f'{name}_{split}_episodes.csv',index=False)
    events.to_csv(output/f'{name}_{split}_events.csv',index=False)


def evaluate(output):
    if (output/'decision.json').exists(): raise FileExistsError('Evaluation already completed')
    freeze=json.loads((output/'freeze.json').read_text()); verify(freeze['artifact_sha256'])
    selection=json.loads((output/'selection.json').read_text())
    manifest=json.loads((PRIOR/'component_manifest.json').read_text())
    windows=json.loads((DATA/'preprocessing_metadata.json').read_text())['failure_windows']
    import combined_components as components
    cached={}
    frame=components.load_frames(['test'])['test']
    for seed,member in manifest['members'].items():
        values=components.predict_pair(member,frame)
        path=output/f'test_component_seed_{seed}.npz'
        np.savez_compressed(path,IF=values['IF'],DAE=values['DAE'])
        with np.load(member['score_path']) as source:
            cached[seed]={f'{name}_{split}':source[f'{name}_{split}'].astype(np.float64)
                          for name in ['if','dae'] for split in ['validation']}
        cached[seed].update(if_test=values['IF'],dae_test=values['DAE'])
    from sklearn.metrics import average_precision_score,precision_recall_curve,auc
    rows=[]
    for split in ['validation','test']:
        f=read_frame(split); context=metric_context(f,windows)
        if split=='test':
            pd.testing.assert_frame_equal(f[CONTEXT],frame[CONTEXT],check_dtype=False)
        for pair in PAIRS:
            left,right=ratios(cached,manifest,pair,split); bench=benchmark_rows(context,left,right)
            supporting=np.minimum(left,right)
            ap=float(average_precision_score(context['y'],supporting))
            p,r,_=precision_recall_curve(context['y'],supporting)
            area=float(auc(r,p))
            recipes=[('AND',None)]+[(n['role'],n['policy']) for n in selection['nominees']]
            for name,policy in recipes:
                flags=(left>1)&(right>1) if policy is None else apply(context,left,right,policy)
                metric=decision_metrics(context,flags)
                row=dict(split=split,if_seed=pair[0],dae_seed=pair[1],rule=name,**metric,**assess(metric,bench),
                         precision90=metric['precision']>=.9,supporting_min_ratio_AP=ap,supporting_min_ratio_PR_AUC=area)
                rows.append(row)
                if pair==(42,42): export(f,context,left,right,flags,output,name,split,windows)
            print('evaluation',split,pair,flush=True)
    table=pd.DataFrame(rows); table.to_csv(output/'evaluation.csv',index=False)
    selected=table[(table.rule=='selected')&(table.split=='test')]
    write_json(output/'decision.json',dict(robust_validation_nominee=selection['selected'] is not None,
        alert_policy_AND_replacement=not selected.empty and bool(selected.and_passed.all()),
        full_individual_model_replacement=False,
        reason='Policy-only experiment; unchanged supporting score AP; incomplete labels and previously examined test. Inspect all metrics, not only Precision.',
        selected_test_all_precision90=False if selected.empty else bool(selected.precision90.all()),
        primary_test=table[(table.split=='test')&(table.if_seed==42)&(table.dae_seed==42)].to_dict('records')))
    verify(freeze['artifact_sha256'])
    write_json(output/'evaluation_manifest.json',dict(artifact_sha256={str(p.resolve()):sha(p) for p in output.iterdir()
               if p.is_file() and p.name not in ['evaluation_manifest.json','progress.log']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['search','evaluate'])
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    args=parser.parse_args()
    (search if args.phase=='search' else evaluate)(args.output_dir.resolve())

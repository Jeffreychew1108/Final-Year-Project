"""Gated supplementary seeds for the frozen sub_D continuation detector.

This never selects a seed or edits the primary experiment. Actual dataset parsing
is gated on completed primary evaluation with every verification check passing.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

WORK=Path(__file__).resolve().parent
ROOT=WORK.parent
SOURCE=ROOT/'studies/metropt3_if_tuning'
sys.path.insert(0,str(WORK)); sys.path.insert(0,str(SOURCE))
import tune_if_precision as runner
import isolation_forest_running as running
import if_subspace_scores as subspace
import continue_if_precision as continuation
from if_alert_policy import causal_alerts

OUTPUT=SOURCE/'results/2026-10-27-precision-stability'
SEEDS=(0,1,2)
FEATURES=['DV_pressure_mean','DV_pressure_std','DV_pressure_min','DV_pressure_max']
QUANTILE=.989
PRIMARY_CUT=.98654521166443


def assert_primary(params:dict)->None:
    required=dict(score_id='sub_D',source_family='subspace',seed=42,
                  entry_quantile=QUANTILE,exit_quantile=QUANTILE,
                  opening_seconds=0,closing_seconds=0,policy_kind='direct')
    if any(params.get(key)!=value for key,value in required.items()):
        raise ValueError('This audit supports only the frozen seed42 sub_D direct q=.989 detector.')
    if any(not np.isclose(params.get(key,np.nan),PRIMARY_CUT,rtol=0,atol=1e-14)
           for key in ('entry_threshold','exit_threshold')):
        raise ValueError('Primary sub_D threshold differs from the frozen detector.')


def gate(output:Path)->dict:
    """The verification boolean is checked before any real split parser can run."""
    summary=Path(output)/'evaluation_summary.json'
    if not summary.is_file():
        raise ValueError('Primary evaluation_summary.json is required before supplementary seed auditing.')
    evaluation=json.loads(summary.read_text())
    if evaluation.get('all_verification_checks_passed') is not True:
        raise ValueError('Every primary evaluation verification check must pass before seed auditing.')
    manifest=json.loads((Path(output)/'search_manifest.json').read_text())
    runner.verify_frozen(manifest)
    return manifest


def calibrated_scores(frame:pd.DataFrame,raw,training_raw_sorted)->np.ndarray:
    return running.smooth(frame,subspace.ecdf(training_raw_sorted,np.asarray(raw,float)),2)


def score_bundle(bundle:dict,frame:pd.DataFrame)->np.ndarray:
    features,rows,_=running.running_features(frame,120)
    raw=running.record_scores(bundle['model'],features,FEATURES)
    return calibrated_scores(rows,raw,bundle['training_raw_sorted'])


def fit_component(train:pd.DataFrame,seed:int,n_estimators:int=500)->tuple[dict,np.ndarray]:
    """Fit/calibrate only training rows; smaller tree count is for synthetic tests."""
    if seed not in SEEDS:
        raise ValueError('Supplementary seed must be one of 0, 1, 2; primary42 is never refitted.')
    features,rows,_=running.running_features(train,120)
    model=IsolationForest(n_estimators=n_estimators,max_samples=min(256,len(train)),
        max_features=1.,bootstrap=False,random_state=seed,n_jobs=-1).fit(features[FEATURES].to_numpy(float))
    raw=running.record_scores(model,features,FEATURES)
    calibration=np.sort(raw)
    scores=calibrated_scores(rows,raw,calibration)
    threshold=float(np.quantile(scores,QUANTILE))
    bundle=dict(kind='fixed_sub_D_seed',score_id='sub_D',seed=seed,model=model,
        feature_names=FEATURES,gap_seconds=120,smoothing_minutes=2,
        training_raw_sorted=calibration,training_rows=len(train),
        entry_quantile=QUANTILE,exit_quantile=QUANTILE,
        entry_threshold=threshold,exit_threshold=threshold,
        opening_seconds=0,closing_seconds=0,primary_seed=42,used_for_selection=False)
    return bundle,scores


def constraint_checks(metric:dict,floors:dict,target_precision:float=.9)->list[dict]:
    checks=[dict(constraint='Precision >=90%',actual=float(metric['precision']),
                 required=target_precision,passed=bool(metric['precision']>=target_precision))]
    for key,floor_key,minimum in [('tp','minimum_tp',True),('precision','minimum_precision',True),
        ('f1','minimum_f1',True),('average_precision_AP','minimum_ap',True),
        ('total_episodes','max_total_episodes',False),('pure_outside_episodes','max_pure_outside_episodes',False),
        ('any_outside_episodes','max_any_outside_episodes',False)]:
        if floor_key not in floors:
            continue
        actual,required=metric[key],floors[floor_key]
        passed=bool(actual>=required-1e-12 if minimum else actual<=required)
        checks.append(dict(constraint=key,actual=actual,required=required,passed=passed))
    for i,minimum in enumerate(floors['minimum_window_tp']):
        checks.extend([dict(constraint=f'window_{i}_tp',actual=metric[f'window_tp_{i}'],
            required=minimum,passed=bool(metric[f'window_tp_{i}']>=minimum)),
            dict(constraint=f'window_{i}_deadline',actual=bool(metric[f'timely_{i}']),
                 required=True,passed=bool(metric[f'timely_{i}']))])
    return checks


def _flags(frame,scores,bundle):
    return causal_alerts(frame.timestamp,frame.segment_id,scores,
        bundle['entry_threshold'],bundle['exit_threshold'],
        bundle['opening_seconds'],bundle['closing_seconds'])


def _context(frame,metadata,protocol,split):
    if split=='validation':
        deadlines=protocol['validation']['deadlines']
    else:
        times=pd.DatetimeIndex(frame.timestamp)
        observed=[w for w in metadata['failure_windows'] if
            ((times>=pd.Timestamp(w['Start']))&(times<=pd.Timestamp(w['End']))).any()]
        delays=protocol['test_audit_only']['deadlines_delay_minutes']
        if len(observed)!=len(delays):
            raise ValueError('Test event count differs from the frozen audit-only deadlines.')
        deadlines=[pd.Timestamp(w['Start'])+pd.Timedelta(minutes=delay) for w,delay in zip(observed,delays)]
    return continuation.make_context(frame,metadata['failure_windows'],deadlines)


def _measure(frame,scores,bundle,metadata,protocol,split):
    flags=_flags(frame,scores,bundle)
    ctx=_context(frame,metadata,protocol,split)
    metric=continuation.measure(ctx,flags,average_precision_score(ctx['y'],scores))
    metric.update(split=split,seed=bundle['seed'],primary=False,score_id='sub_D',
        entry_quantile=QUANTILE,exit_quantile=QUANTILE,
        entry_threshold=bundle['entry_threshold'],exit_threshold=bundle['exit_threshold'],
        opening_seconds=0,closing_seconds=0,used_for_selection=False)
    pred=frame[runner.baseline.CONTEXT_COLUMNS].copy().assign(
        anomaly_score=scores,is_anomaly=flags,top_sensor='')
    pred,episodes=runner.baseline.build_alert_episodes(pred)
    if len(episodes)!=metric['total_episodes'] or int(episodes.reference_observations.eq(0).sum())!=metric['pure_outside_episodes']:
        raise ValueError('Independent per-seed episode counts disagree with exported episodes.')
    events=runner.baseline.event_summary(pred,metadata['failure_windows'])
    events=events.assign(seed=bundle['seed'],primary=False)
    checks=constraint_checks(metric,protocol['validation' if split=='validation' else 'test_audit_only'])
    metric['all_targets_met']=all(row['passed'] for row in checks)
    metric['all_preservation_constraints_met']=all(row['passed'] for row in checks if row['constraint']!='Precision >=90%')
    return metric,events,episodes,checks,flags


def _state(output,manifest,params,protocol):
    data=Path(manifest['data_dir'])
    metadata=json.loads((data/'preprocessing_metadata.json').read_text())
    paths=[output/name for name in ['search_manifest.json','parameters.json','protocol.json',
           'evaluation_summary.json','verification.csv','selected_bundle.pkl']]
    paths += [output/f'{split}_{suffix}.csv' for split in ['validation','test']
              for suffix in ['metrics','failure_events']]
    paths += [data/'preprocessing_metadata.json']
    paths += [data/metadata['data_files'][split] for split in ['train','validation','test']]
    sources={**manifest['source_hashes'],str(Path(__file__).resolve()):subspace.sha256(Path(__file__))}
    state=dict(primary_manifest_hash=subspace.sha256(output/'search_manifest.json'),
        protocol_hash=subspace.sha256(output/'protocol.json'),source_hashes=sources,
        input_hashes={str(path):subspace.sha256(path) for path in paths},seeds=list(SEEDS),
        primary_seed=42,used_for_selection=False,n_estimators=500,max_samples=256,
        max_features=1.,bootstrap=False,feature_names=FEATURES,
        entry_quantile=QUANTILE,exit_quantile=QUANTILE,opening_seconds=0,closing_seconds=0,
        calibration='raw train ECDF, transform each split, then one median2; cutoff from smoothed train at fixed q',
        test_status='Exploratory supplementary audit after verified primary evaluation')
    return state,metadata


def run(output:Path=OUTPUT)->dict:
    output=Path(output).resolve()
    manifest=gate(output)  # Mandatory before metadata/split parsing or fitting.
    params=json.loads((output/'parameters.json').read_text())
    assert_primary(params)
    protocol=json.loads((output/'protocol.json').read_text())
    state,metadata=_state(output,manifest,params,protocol)
    destination=output/'supplementary_seeds'
    destination.mkdir(exist_ok=True)
    state_path=destination/'state.json'
    if state_path.exists():
        if json.loads(state_path.read_text())!=state:
            raise ValueError('Supplementary seed source/input/protocol/primary hashes changed; no reuse or refit.')
    elif any(destination.iterdir()):
        raise ValueError('Supplementary output is nonempty without a frozen state.')
    else:
        subspace._json(state_path,state)
    summary_path=destination/'summary.json'
    receipt_path=destination/'manifest.json'
    if receipt_path.exists():
        receipt=json.loads(receipt_path.read_text())
        if receipt['state']!=state or receipt['status']!='READY':
            raise ValueError('Supplementary manifest state/status mismatch.')
        subspace.verify_artifacts(destination,receipt['artifact_hashes'])
        return json.loads(summary_path.read_text())

    # Primary verification and every immutable source/artifact hash passed above.
    frames={split:runner.baseline.read_split(Path(manifest['data_dir']),split,metadata)
            for split in ['train','validation','test']}
    if len(frames['train'])<256:
        raise ValueError('Production supplementary audit requires at least 256 training rows.')
    metrics=[];all_events=[];all_checks=[];prefix_results=[]
    for split in ['validation','test']:
        metric=pd.read_csv(output/f'{split}_metrics.csv').iloc[0].to_dict()
        metric.update(seed=42,primary=True,used_for_selection=False,
            entry_quantile=QUANTILE,exit_quantile=QUANTILE)
        checks=constraint_checks(metric,protocol['validation' if split=='validation' else 'test_audit_only'])
        metric['all_targets_met']=all(row['passed'] for row in checks)
        metric['all_preservation_constraints_met']=all(row['passed'] for row in checks if row['constraint']!='Precision >=90%')
        metrics.append(metric)
        all_events.append(pd.read_csv(output/f'{split}_failure_events.csv').assign(seed=42,primary=True))
        all_checks.extend(dict(seed=42,split=split,primary=True,**row) for row in checks)

    for seed in SEEDS:
        checkpoint=destination/f'seed_{seed}'
        checkpoint.mkdir(exist_ok=True)
        checkpoint_manifest=checkpoint/'checkpoint.json'
        if checkpoint_manifest.exists():
            receipt=json.loads(checkpoint_manifest.read_text())
            if receipt['state']!=state or receipt['seed']!=seed:
                raise ValueError(f'Seed {seed} checkpoint mismatch.')
            subspace.verify_artifacts(checkpoint,receipt['artifact_hashes'])
            bundle=pickle.loads((checkpoint/'bundle.pkl').read_bytes())
            with np.load(checkpoint/'scores.npz') as saved:
                scores={split:np.array(saved[split]) for split in ['train','validation','test']}
        else:
            bundle,train_scores=fit_component(frames['train'],seed)
            scores={'train':train_scores,**{split:score_bundle(bundle,frames[split]) for split in ['validation','test']}}
            subspace._write_pickle(checkpoint/'bundle.pkl',bundle)
            subspace._write_npz(checkpoint/'scores.npz',scores)
        restored=pickle.loads((checkpoint/'bundle.pkl').read_bytes())
        for split in frames:
            if scores[split].shape!=(len(frames[split]),) or not np.isfinite(scores[split]).all():
                raise ValueError(f'Seed {seed}/{split} invalid score shape/values.')
            whole_flags=_flags(frames[split],scores[split],restored)
            for stop in [1,37,min(2048,len(frames[split]))]:
                frame_prefix=frames[split].iloc[:stop].copy()
                prefix_scores=score_bundle(restored,frame_prefix)
                np.testing.assert_allclose(prefix_scores,scores[split][:stop],rtol=1e-12,atol=1e-12)
                np.testing.assert_array_equal(_flags(frame_prefix,prefix_scores,restored),whole_flags[:stop])
                prefix_results.append(dict(seed=seed,split=split,rows=stop,score_reload=True,policy_reload=True))
        for split in ['validation','test']:
            metric,events,episodes,checks,flags=_measure(frames[split],scores[split],bundle,metadata,protocol,split)
            metrics.append(metric);all_events.append(events)
            runner.baseline.write_csv(pd.DataFrame([metric]),checkpoint/f'{split}_metrics.csv')
            runner.baseline.write_csv(events,checkpoint/f'{split}_failure_events.csv')
            runner.baseline.write_csv(episodes,checkpoint/f'{split}_alert_episodes.csv')
            runner.baseline.write_csv(pd.DataFrame(checks),checkpoint/f'{split}_constraints.csv')
            all_checks.extend(dict(seed=seed,split=split,primary=False,**row) for row in checks)
        subspace._json(checkpoint/'prefix_reload_verification.json',dict(
            checks=[row for row in prefix_results if row['seed']==seed],comparisons=9,all_passed=True))
        artifacts={str(path.relative_to(checkpoint)):subspace.sha256(path) for path in checkpoint.iterdir()
                   if path.is_file() and path.name!='checkpoint.json'}
        subspace._json(checkpoint_manifest,dict(state=state,seed=seed,production_fits=1,
            artifact_hashes=artifacts,status='READY'))
        print(f'Supplementary seed {seed}: fixed q=.989, completed; no selection',flush=True)

    table=pd.DataFrame(metrics)
    runner.baseline.write_csv(table,destination/'metrics.csv')
    runner.baseline.write_csv(pd.concat(all_events,ignore_index=True),destination/'failure_events.csv')
    runner.baseline.write_csv(pd.DataFrame(all_checks),destination/'constraints.csv')
    runner.baseline.write_csv(pd.DataFrame(prefix_results),destination/'prefix_reload_verification.csv')
    supplementary=table[~table.primary.astype(bool)]
    stability={}
    for split,values in supplementary.groupby('split'):
        stability[split]={key:{'min':float(values[key].min()),'max':float(values[key].max()),
                              'mean':float(values[key].mean()),'std_population':float(values[key].std(ddof=0))}
            for key in ['precision','recall','f1','average_precision_AP','total_episodes','pure_outside_episodes']}
    summary=dict(status='READY',primary_seed=42,supplementary_seeds=list(SEEDS),used_for_selection=False,
        fixed_entry_quantile=QUANTILE,fixed_exit_quantile=QUANTILE,
        production_fits=3,prefix_reload_comparisons=len(prefix_results),
        all_prefix_reload_passed=True,all_supplementary_targets_met=bool(supplementary.all_targets_met.all()),
        all_supplementary_preservation_constraints_met=bool(supplementary.all_preservation_constraints_met.all()),
        primary_parameters_unchanged=subspace.sha256(output/'parameters.json')==state['input_hashes'][str(output/'parameters.json')],
        stability=stability,exploratory=True)
    subspace._json(summary_path,summary)
    gate(output)
    current,_=_state(output,manifest,params,protocol)
    if current!=state or not summary['primary_parameters_unchanged']:
        raise ValueError('Primary/source/input/protocol changed during supplementary audit.')
    artifacts={str(path.relative_to(destination)):subspace.sha256(path) for path in destination.rglob('*')
               if path.is_file() and path.name!='manifest.json'}
    subspace._json(receipt_path,dict(status='READY',state=state,artifact_hashes=artifacts,
        completed_fits=3,created_at=datetime.now().astimezone().isoformat()))
    subspace.verify_artifacts(destination,artifacts)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    arguments=parser.parse_args()
    print(json.dumps(run(arguments.output_dir),indent=2))

"""Bounded IF precision study. Train-only fits, validation selection, frozen evaluation.

Run prepare, search, then evaluate. Existing experiments are never overwritten.
The previously inspected test period provides exploratory evidence only.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import QuantileTransformer

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent.parent
sys.path.insert(0, str(BASE / 'diagnostics'))
import tune_if_precision as runner
import continue_if_precision as previous

DATA = BASE.parent / 'outputs/metropt3_preprocessing'
PRIOR = ROOT / 'results/2026-10-26-precision/final'
OUT = ROOT / 'results/2026-10-30-precision-study'
CONFIGS = [dict(id=f'{kind}_s{samples}_f{fraction}', representation=kind,
                max_samples=samples, max_features=fraction)
           for kind,samples,fraction in [
               ('raw',64,1.),('raw',128,1.),('raw',512,.5),('raw',2048,.5),
               ('quantile',256,1.),('quantile',1024,.5),
               ('cycle_balanced',256,1.),('cycle_balanced',1024,.5)]]
FILTERS = [(0,.5),(2,.5),(5,.5),(10,.5),(30,.5),
           (10,.25),(30,.25),(60,.25),(10,.75),(30,.75),(60,.75)]


def stamp(): return datetime.now().astimezone().isoformat()
def write(path, value): runner.write_json(path,value)
def hashes(paths): return {str(Path(p).resolve()):runner.baseline.sha256_file(Path(p)) for p in paths}


def temporal_quantile(frame, values, minutes, q):
    """Trailing observation quantile; never backfills or crosses a missing interval."""
    values=np.asarray(values,float)
    times=pd.DatetimeIndex(frame.timestamp)
    if (len(times)!=len(values) or not len(values) or not np.isfinite(values).all()
        or times.hasnans or not times.is_monotonic_increasing
        or frame.segment_id.isna().any() or minutes<0 or not 0<=q<=1):
        raise ValueError('Finite aligned chronological scores and valid filter settings required.')
    if minutes==0: return values.copy()
    reset=frame.segment_id.ne(frame.segment_id.shift()).to_numpy() | np.r_[True,np.diff(times.as_unit('ns').asi8)>20_000_000_000]
    table=pd.DataFrame({'timestamp':times,'value':values,'block':reset.cumsum()})
    rolled=table.groupby('block',sort=False).rolling(pd.Timedelta(minutes=minutes),on='timestamp',closed='right',min_periods=1)['value'].quantile(q)
    return rolled.reset_index(level=0,drop=True).to_numpy()


def balanced_positions(cycle_ids, cap=16):
    """Training-only reweighting by an explicit deterministic prefix subsample."""
    ids=np.asarray(cycle_ids)
    if ids.ndim!=1 or not len(ids) or cap<1: raise ValueError('Nonempty cycles and positive cap required.')
    start=np.flatnonzero(np.r_[True,ids[1:]!=ids[:-1]])
    end=np.r_[start[1:],len(ids)]
    return np.concatenate([a+np.linspace(0,b-a-1,min(cap,b-a)).astype(int) for a,b in zip(start,end)])


def preservation_cutoff(scores, ctx, floors):
    """Largest representable strict cutoff retaining TP counts and early detections.

    Explicitly validation-tuned. It is a critical boundary, not a test-derived cut.
    """
    scores=np.asarray(scores,float)
    limits=[]
    for mask,k in [(ctx['y'],floors['minimum_tp']),*zip(ctx['masks'],floors['minimum_window_tp'])]:
        values=scores[mask]
        if k<=0 or k>len(values): raise ValueError('Positive TP floor must fit its reference group.')
        limits.append(np.partition(values,len(values)-k)[len(values)-k])
    for early in ctx['early']:
        if not np.any(early): raise ValueError('An event deadline has no observed rows.')
        limits.append(scores[early].max())
    return float(np.nextafter(min(limits),-np.inf))


def eligible(row,floors): return previous.is_eligible(row,floors)


def build_protocol():
    old=json.loads((ROOT/'results/2026-10-27-precision-stability/protocol.json').read_text())
    val={**old['validation'],'max_total_episodes':121,'max_pure_outside_episodes':119,'max_any_outside_episodes':120}
    episodes=pd.read_csv(PRIOR/'test_alert_episodes.csv')
    test={**old['test_audit_only'],'max_total_episodes':453,'max_pure_outside_episodes':448,
          'max_any_outside_episodes':int((episodes.alert_observations>episodes.reference_observations).sum())}
    return dict(created_at=stamp(),client_experiment_date='2026-10-30',configs=CONFIGS,
        temporal_filters=FILTERS,trees=500,seed=42,cycle_gap_seconds=120,pool_cap=16,
        quantile_transform=dict(n_quantiles=1000,output_distribution='uniform',subsample=None),
        threshold_grid=runner.QUANTILES.tolist(),extra_threshold='exact validation preservation boundary; strict >',
        selection='all validation floors; then highest Precision, F1, fewer outside episodes, simpler representation/window',
        validation=val,test_audit_only=test,precision_goal=.90,
        stop='8 new forest configurations, 99 score variants; no second test candidate',
        robustness='selected fixed configuration seeds 0/1, fixed equivalent training quantile; diagnostic, no seed selection',
        test_status='Previously examined test; exploratory. No new test parsing before freeze.',
        immutable_originals=True,point_adjustment=False)


def load_frames(splits):
    metadata=json.loads((DATA/'preprocessing_metadata.json').read_text())
    return {s:runner.baseline.read_split(DATA,s,metadata) for s in splits},metadata


def fit_config(config, values, cycle_ids, seed=42):
    transform=None
    pool=np.arange(len(values))
    if config['representation']=='quantile':
        transform=QuantileTransformer(n_quantiles=1000,output_distribution='uniform',subsample=None,random_state=42).fit(values)
        fit_values=transform.transform(values)
    else: fit_values=values
    if config['representation']=='cycle_balanced': pool=balanced_positions(cycle_ids,16)
    model=IsolationForest(n_estimators=500,max_samples=config['max_samples'],max_features=config['max_features'],
                          bootstrap=False,random_state=seed,n_jobs=-1).fit(fit_values[pool])
    return dict(model=model,transform=transform,config=config,seed=seed,fit_rows=len(pool))


def raw_score(bundle,values):
    if bundle['transform'] is not None: values=bundle['transform'].transform(values)
    return -bundle['model'].score_samples(values)


def score(bundle,frame):
    features=runner.running.running_features(frame,120)[0]
    raw=raw_score(bundle,features[bundle['features']].to_numpy(float))
    return temporal_quantile(frame,raw,bundle['minutes'],bundle['temporal_q'])


def diagnose(frames,features,cycles,raw,output):
    saved=pd.read_csv(PRIOR/'validation_predictions.csv.gz',float_precision='round_trip')
    scores=saved.anomaly_score.to_numpy(); y=saved.reported_failure_reference.to_numpy(bool)
    flags=saved.is_anomaly.to_numpy(bool)
    p,r,t=precision_recall_curve(y,scores)
    best=int(np.argmax(p[:-1])); preserve=np.flatnonzero(r[:-1]>=10900/y.sum())
    j=int(preserve[np.argmax(p[:-1][preserve])])
    table=pd.DataFrame({'threshold_ge':t,'strict_equivalent':np.nextafter(t,-np.inf),
                        'precision':p[:-1],'recall':r[:-1]})
    table.to_csv(output/'diagnosis_threshold_frontier.csv.gz',index=False)
    episodes=pd.read_csv(PRIOR/'validation_alert_episodes.csv')
    episodes['proxy_fp']=episodes.alert_observations-episodes.reference_observations
    episodes=episodes.sort_values('proxy_fp',ascending=False)
    episodes.to_csv(output/'diagnosis_episodes.csv',index=False)
    groups={'all_TP':y&flags,'all_FP':~y&flags}
    for i,(start,end) in enumerate([('2020-04-18','2020-04-19'),('2020-05-29','2020-06-01')]):
        groups[f'reference_{i}']=y & frames['validation'].timestamp.between(start,end).to_numpy()
    for i,row in enumerate(episodes.head(2).itertuples()):
        groups[f'largest_outside_episode_{i}']=frames['validation'].timestamp.between(row.start,row.end).to_numpy() & ~y & flags
    rows=[]
    for name,mask in groups.items():
        for feature in ['anomaly_score',*features['validation'].columns]:
            val=scores if feature=='anomaly_score' else features['validation'][feature].to_numpy()
            train=np.asarray(raw['train']) if feature=='anomaly_score' else features['train'][feature].to_numpy()
            qs=np.quantile(val[mask],[0,.1,.5,.9,1])
            rows.append(dict(group=name,feature=feature,n=int(mask.sum()),minimum=qs[0],q10=qs[1],median=qs[2],q90=qs[3],maximum=qs[4],
                             outside_train_range_fraction=float(((val[mask]<train.min())|(val[mask]>train.max())).mean()) if feature!='anomaly_score' else None))
    pd.DataFrame(rows).to_csv(output/'diagnosis_feature_groups.csv',index=False)
    counts=pd.Series(cycles['train']).value_counts()
    n_top=max(1,int(np.ceil(len(counts)*.01)))
    result=dict(validation_max_precision=float(p[best]),recall_at_max_precision=float(r[best]),
        validation_max_precision_preserving_recall=float(p[j]),recall_floor=10900/int(y.sum()),
        validation_fp=int((~y&flags).sum()),top_two_fp=int(episodes.proxy_fp.head(2).sum()),
        top_two_fp_fraction=float(episodes.proxy_fp.head(2).sum()/(~y&flags).sum()),
        training_cycles=len(counts),training_rows=len(frames['train']),
        longest_training_cycle_rows=int(counts.max()),top_one_percent_cycles_row_fraction=float(counts.head(n_top).sum()/counts.sum()),
        cycle_balanced_pool_rows=len(balanced_positions(cycles['train'])),
        current_test_proxy_fp=8811,max_test_fp_at_current_tp_for_precision90=18865//9,
        test90_required_fp_reduction=8811-18865//9,
        important_limit='Outside-reference alerts are proxy FP, not verified healthy readings. Diagnosis does not prove mechanical causes.')
    write(output/'diagnosis.json',result)
    print('DIAGNOSIS '+json.dumps(result),flush=True)


def prepare(output):
    output=Path(output)
    if (output/'prepared.json').exists(): raise FileExistsError('Prepared experiment already exists.')
    output.mkdir(parents=True,exist_ok=True)
    runner.verify_frozen(json.loads((PRIOR/'search_manifest.json').read_text()))
    protocol=build_protocol()
    if (output/'protocol.json').exists():
        protocol=json.loads((output/'protocol.json').read_text())
    else: write(output/'protocol.json',protocol)
    sources=[Path(__file__),ROOT/'tune_if_precision.py',ROOT/'fixed_threshold_baseline.py',
             ROOT/'isolation_forest_running.py',ROOT/'isolation_forest_refined.py',ROOT/'isolation_forest_cycles.py',
             BASE/'diagnostics/continue_if_precision.py',BASE/'diagnostics/if_alert_policy.py']
    receipt=dict(source_hashes=hashes(sources),input_hashes=hashes([output/'protocol.json',PRIOR/'selected_bundle.pkl',
        PRIOR/'selected_development_scores.npz',PRIOR/'parameters.json',DATA/'preprocessing_metadata.json',
        *[DATA/f'metropt3_{s}.csv.gz' for s in ('train','validation','test')]]),artifact_hashes={})
    write(output/'started.json',receipt)
    frames,metadata=load_frames(['train','validation'])
    prior=pickle.loads((PRIOR/'selected_bundle.pkl').read_bytes())
    names=prior['features'];features={};cycles={}
    for s,f in frames.items():
        table,_,cy=runner.running.running_features(f,120)
        features[s]=table[names];cycles[s]=cy.operating_cycle_id.to_numpy()
    values={s:f.to_numpy(float) for s,f in features.items()}
    bundles_dir=output/'models';bundles_dir.mkdir(exist_ok=True)
    control=dict(model=prior['models']['all'],transform=None,features=names,seed=42,fit_rows=len(values['train']),
                 config=dict(id='control',representation='raw',max_samples=256,max_features=1.))
    bundles=[control]
    raw={s:raw_score(control,x) for s,x in values.items()}
    with np.load(PRIOR/'selected_development_scores.npz') as old:
        for s in frames: np.testing.assert_allclose(temporal_quantile(frames[s],raw[s],2,.5),old[s],rtol=0,atol=1e-15)
    diagnose(frames,features,cycles,raw,output)
    (bundles_dir/'control.pkl').write_bytes(pickle.dumps(control))
    np.savez_compressed(bundles_dir/'control.npz',**raw)
    for config in protocol['configs']:
        started=time.monotonic()
        print('FIT '+config['id'],flush=True)
        bundle=fit_config(config,values['train'],cycles['train']);bundle['features']=names
        scores={s:raw_score(bundle,x) for s,x in values.items()}
        (bundles_dir/f"{config['id']}.pkl").write_bytes(pickle.dumps(bundle))
        np.savez_compressed(bundles_dir/f"{config['id']}.npz",**scores)
        print(json.dumps(dict(fitted=config['id'],fit_rows=bundle['fit_rows'],seconds=time.monotonic()-started)),flush=True)
    runner.verify_frozen(receipt)
    receipt['artifact_hashes']=hashes(sorted(bundles_dir.iterdir()))
    receipt.update(completed_at=stamp(),new_fits=8,test_values_read=False)
    write(output/'prepared.json',receipt)


def search(output):
    output=Path(output)
    if (output/'search_manifest.json').exists(): raise FileExistsError('Selection already frozen.')
    prepared=json.loads((output/'prepared.json').read_text());runner.verify_frozen(prepared)
    protocol=json.loads((output/'protocol.json').read_text())
    frames,metadata=load_frames(['train','validation'])
    floors=protocol['validation'];ctx=previous.make_context(frames['validation'],metadata['failure_windows'],floors['deadlines'])
    old_params=json.loads((PRIOR/'parameters.json').read_text())
    deadlines=[]
    for mask,deadline in zip(ctx['masks'],floors['deadlines']):
        times=ctx['times'][mask]
        deadlines.append(dict(start=times.min(),end=times.max(),first_alert_in_window=deadline))
    rows=[];selected=None;selected_scores=None;fallback=None;variant_rows=[]
    for model_id in ['control',*[c['id'] for c in protocol['configs']]]:
        bundle=pickle.loads((output/'models'/f'{model_id}.pkl').read_bytes())
        with np.load(output/'models'/f'{model_id}.npz') as z: raw={s:z[s] for s in frames}
        for minutes,q in protocol['temporal_filters']:
            scores={s:temporal_quantile(frames[s],raw[s],minutes,q) for s in frames}
            ap=float(average_precision_score(ctx['y'],scores['validation']))
            pairs=[(float(c),'training_quantile',float(k)) for k,c in zip(protocol['threshold_grid'],np.quantile(scores['train'],protocol['threshold_grid']))]
            boundary=preservation_cutoff(scores['validation'],ctx,floors)
            pairs.append((boundary,'validation_preservation_boundary',float((scores['train']<=boundary).mean())))
            if model_id=='control' and minutes==2 and q==.5:
                pairs.append((old_params['threshold'],'unchanged_control',old_params['training_quantile']))
            cuts=[x[0] for x in pairs]
            table=runner.threshold_table(scores['validation'],ctx['y'],cuts,frames['validation'].timestamp,deadlines,floors['minimum_tp'],floors['minimum_f1'])
            for i,(mask,early) in enumerate(zip(ctx['masks'],ctx['early'])):
                sorted_scores=np.sort(scores['validation'][mask])
                table[f'window_tp_{i}']=len(sorted_scores)-np.searchsorted(sorted_scores,cuts,side='right')
                table[f'timely_{i}']=scores['validation'][early].max()>cuts
            table['average_precision_AP']=ap
            table['model_id']=model_id;table['minutes']=minutes;table['temporal_q']=q
            table['threshold_source']=[x[1] for x in pairs];table['training_quantile']=[x[2] for x in pairs]
            for row in table.to_dict('records'):
                basic=previous.basic_preserved(row,floors) and row['f1']>=floors['minimum_f1']-1e-12 and row['precision']>=floors['minimum_precision']-1e-12 and ap>=floors['minimum_ap']-1e-12
                is_control=row['threshold_source']=='unchanged_control'
                row['eligible']=False
                if basic or is_control:
                    measured=previous.measure(ctx,scores['validation']>row['threshold'],ap)
                    for key in ('tp','fp','fn','tn','window_tp_0','window_tp_1'):
                        if measured[key]!=row[key]: raise ValueError(f'Independent count mismatch {key}')
                    row.update(measured)
                    row['eligible']=eligible(row,floors) and row['precision']>floors['minimum_precision']+1e-12
                if is_control: fallback=dict(row)
                if row['eligible']:
                    rank=lambda r:(r['precision'],r['f1'],-r['pure_outside_episodes'],-r['minutes'],r['model_id']=='control')
                    if selected is None or rank(row)>rank(selected):
                        selected=dict(row);selected_scores={s:v.copy() for s,v in scores.items()}
                rows.append(row)
            best=table.sort_values(['f1','precision'],ascending=False).iloc[0].to_dict()
            variant_rows.append(best)
        pd.DataFrame(rows).to_csv(output/'validation_search.csv',index=False)
        print(json.dumps(dict(searched=model_id,comparisons=len(rows),eligible=sum(r['eligible'] for r in rows),best_precision=None if selected is None else selected['precision'])),flush=True)
    improved=selected is not None
    if selected is None:
        selected=fallback
        with np.load(PRIOR/'selected_development_scores.npz') as z: selected_scores={s:z[s] for s in frames}
    selected.update(replacement_found=improved,selection_split='validation',test_values_read=False,frozen_at=stamp())
    bundle=pickle.loads((output/'models'/f"{selected['model_id']}.pkl").read_bytes())
    bundle.update(minutes=int(selected['minutes']),temporal_q=selected['temporal_q'],threshold=selected['threshold'])
    (output/'selected_bundle.pkl').write_bytes(pickle.dumps(bundle))
    np.savez_compressed(output/'selected_development_scores.npz',**selected_scores)
    write(output/'parameters.json',selected)
    pd.DataFrame(variant_rows).to_csv(output/'validation_variants.csv',index=False)
    runner.save_evaluation(frames['validation'],selected_scores['validation'],selected['threshold'],metadata['failure_windows'],output,'validation')
    summary=dict(score_variants=len(variant_rows),comparisons=len(rows),eligible=sum(r['eligible'] for r in rows),
                 validation90=sum(r['eligible'] and r['precision']>=.9 for r in rows),selected=selected)
    write(output/'search_summary.json',summary)
    frozen=[p for p in output.iterdir() if p.is_file()]
    manifest={**prepared,'artifact_hashes':{**prepared['artifact_hashes'],**hashes(frozen)},'selection_split':'validation','test_values_read':False}
    runner.verify_frozen(manifest);write(output/'search_manifest.json',manifest)
    print('FROZEN '+json.dumps(summary),flush=True)


def audit_split(frame,scores,cut,metadata,split,protocol,output):
    pred,metric,events,burden=runner.save_evaluation(frame,scores,cut,metadata['failure_windows'],output,split)
    floor=protocol['validation' if split=='validation' else 'test_audit_only']
    if split=='test':
        deadlines=[str(pd.Timestamp(row.start)+pd.Timedelta(minutes=d)) for row,d in zip(events.itertuples(),floor['deadlines_delay_minutes'])]
    else: deadlines=floor['deadlines']
    ctx=previous.make_context(frame,metadata['failure_windows'],deadlines)
    measured=previous.measure(ctx,scores>cut,average_precision_score(ctx['y'],scores))
    for k in ['tp','fp','fn','tn','precision','recall','f1','accuracy','average_precision_AP']:
        if abs(measured[k]-metric[k])>1e-12: raise ValueError(f'Metric mismatch {k}')
    eligible_result=eligible(measured,floor)
    checks=[]
    for key,value in [('tp',floor['minimum_tp']),('precision',floor['minimum_precision']),('f1',floor['minimum_f1']),('average_precision_AP',floor['minimum_ap'])]:
        checks.append(dict(check=key,actual=measured[key],required=value,passed=measured[key]>=value-1e-12))
    for i,minimum in enumerate(floor['minimum_window_tp']):
        checks.extend([dict(check=f'window_tp_{i}',actual=measured[f'window_tp_{i}'],required=minimum,passed=measured[f'window_tp_{i}']>=minimum),
                       dict(check=f'timely_{i}',actual=measured[f'timely_{i}'],required=True,passed=measured[f'timely_{i}'])])
    for key in ['total_episodes','pure_outside_episodes','any_outside_episodes']:
        checks.append(dict(check=key,actual=measured[key],required=floor['max_'+key],passed=measured[key]<=floor['max_'+key]))
    old_metric=pd.read_csv(PRIOR/f'{split}_metrics.csv').iloc[0]
    for key,actual,required in [('accuracy',measured['accuracy'],old_metric['accuracy']),
                              ('specificity',measured['tn']/(measured['tn']+measured['fp']),old_metric['tn']/(old_metric['tn']+old_metric['fp']))]:
        checks.append(dict(check=key,actual=actual,required=required,passed=actual>=required-1e-12))
    pd.DataFrame(checks).to_csv(output/f'{split}_constraints.csv',index=False)
    return dict(metric=measured,all_preserved=all(x['passed'] for x in checks),precision90=measured['precision']>=.9)


def evaluate(output):
    output=Path(output)
    if (output/'decision.json').exists(): raise FileExistsError('Evaluation already completed.')
    manifest=json.loads((output/'search_manifest.json').read_text());runner.verify_frozen(manifest)
    selected=json.loads((output/'parameters.json').read_text());protocol=json.loads((output/'protocol.json').read_text())
    if not selected['replacement_found']:
        decision=dict(replace_previous=False,reason='No validation candidate preserved all requirements while improving Precision.',new_test_scoring=False)
        write(output/'decision.json',decision);print(json.dumps(decision),flush=True);return
    bundle=pickle.loads((output/'selected_bundle.pkl').read_bytes())
    frames,metadata=load_frames(['train','validation'])
    # Full validation reload and prefix checks precede new test parsing.
    reloaded=score(bundle,frames['validation'])
    with np.load(output/'selected_development_scores.npz') as z:
        np.testing.assert_allclose(reloaded,z['validation'],rtol=0,atol=1e-15)
    for n in [1,123,2048,17001]: np.testing.assert_allclose(score(bundle,frames['validation'].iloc[:n]),reloaded[:n],rtol=0,atol=1e-14)
    features=runner.running.running_features(frames['train'],120)
    values=features[0][bundle['features']].to_numpy(float);cycle_ids=features[2].operating_cycle_id.to_numpy()
    repeats=[]
    for seed in [0,1]:
        print(f'REPEAT pre-test seed {seed}',flush=True)
        repeat=fit_config(bundle['config'],values,cycle_ids,seed);repeat.update(features=bundle['features'],minutes=bundle['minutes'],temporal_q=bundle['temporal_q'])
        train_scores=temporal_quantile(frames['train'],raw_score(repeat,values),repeat['minutes'],repeat['temporal_q'])
        repeat['threshold']=float(np.quantile(train_scores,selected['training_quantile']))
        folder=output/'robustness'/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
        (folder/'model.pkl').write_bytes(pickle.dumps(repeat))
        summary=audit_split(frames['validation'],score(repeat,frames['validation']),repeat['threshold'],metadata,'validation',protocol,folder)
        repeats.append(dict(seed=seed,validation=summary))
    write(output/'pretest_robustness.json',repeats)
    gate_paths=[output/'pretest_robustness.json',*[p for p in (output/'robustness').rglob('*') if p.is_file()]]
    write(output/'test_gate.json',dict(primary_manifest_sha256=runner.baseline.sha256_file(output/'search_manifest.json'),artifact_hashes=hashes(gate_paths),
          created_at=stamp(),primary_settings_unchanged=True,test_values_read=False))
    runner.verify_frozen(manifest)
    test=runner.baseline.read_split(DATA,'test',metadata)
    test_scores=score(bundle,test)
    primary=audit_split(test,test_scores,selected['threshold'],metadata,'test',protocol,output)
    for repeat_summary in repeats:
        folder=output/'robustness'/f"seed_{repeat_summary['seed']}"
        repeat=pickle.loads((folder/'model.pkl').read_bytes())
        repeat_summary['test']=audit_split(test,score(repeat,test),repeat['threshold'],metadata,'test',protocol,folder)
    write(output/'robustness_summary.json',repeats)
    runner.verify_frozen(manifest)
    stable=all(r['validation']['all_preserved'] and r['test']['all_preserved'] for r in repeats)
    decision=dict(replace_previous=primary['all_preserved'] and stable,
        primary_all_preserved=primary['all_preserved'],repeat_all_preserved=stable,
        precision90=primary['precision90'],primary=primary,
        reason='Recommend only if primary and both repeat seeds preserve every requirement; no best seed selection.',exploratory=True)
    write(output/'decision.json',decision)
    print('DECISION '+json.dumps(decision),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['prepare','search','evaluate'],required=True)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    args=parser.parse_args();globals()[args.phase](args.output_dir)


if __name__=='__main__': main()

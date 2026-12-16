"""Eight predeclared train/validation-only running-cycle feature ablations.

Never invokes the test parser or runner.evaluate. Every candidate uses the old
running_features(gap=120) and old trailing 2-minute median, including at reload.
"""
from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

BASE = Path(__file__).resolve().parents[2] / "experimental_pipeline"
SOURCE = BASE / 'studies/metropt3_if_tuning'
sys.path.insert(0, str(SOURCE))
import fixed_threshold_baseline as baseline
import isolation_forest_running as running
import isolation_forest_refined as refined
import tune_if_precision as runner

PARENT = SOURCE / 'results/2026-10-26-precision'
OUTPUT = PARENT / 'ablation'
PROTOCOL = PARENT / 'ablation_protocol.json'
PRIOR = SOURCE / 'results/2026-10-26/isolation_forest_running_v4'
DATA = BASE.parent / 'outputs/metropt3_preprocessing'
SUBSETS = {
    'no_duration23': [f for f in refined.NON_REDUNDANT if f != 'duration_seconds'],
    'sensor_statistics20': [f'{s}_{stat}' for s in ['TP2','TP3','DV_pressure','Oil_temperature','Motor_current'] for stat in ['mean','std','min','max']],
    'pressure_current17': [f'{s}_{stat}' for s in ['TP2','TP3','DV_pressure','Motor_current'] for stat in ['mean','std','min','max']] + ['TP3_change'],
    'pressure_current_levels12': [f'{s}_{stat}' for s in ['TP2','TP3','DV_pressure','Motor_current'] for stat in ['mean','min','max']],
}


def hashes(paths):
    return {str(Path(path).resolve()): baseline.sha256_file(Path(path)) for path in paths}


def write_json(path, value):
    runner.write_json(path, value)


def make_bundle(model, features, params, family, max_samples, selected=None):
    old = {**params, 'features': list(features), 'max_bridged_gap_seconds':120,
           'window_minutes':2, 'feature_set':family, 'n_estimators':500,
           'max_samples':max_samples, 'max_features':1., 'bootstrap':False, 'random_state':42}
    bundle = dict(kind='control', family=family, preset=f'global{max_samples}',
                  window_minutes=0, smoothing_minutes=2, seed=42,
                  features=list(features), prior_params=old,
                  models={'all':model}, normalisation={})
    if selected is not None:
        bundle.update(threshold=float(selected['threshold']), training_quantile=float(selected['training_quantile']))
        bundle['prior_params'].update(threshold=bundle['threshold'], threshold_training_quantile=bundle['training_quantile'])
    return bundle


def preflight():
    times = pd.date_range('2000-01-01', periods=8, freq='10s')
    scores = np.array([.1,.2,.2,.3,.4,.4,.7,.8]); y=np.array([0,1,0,1,0,1,1,0], bool)
    deadlines=pd.DataFrame([dict(start=times[1],end=times[3],first_alert_in_window=times[2]),
                            dict(start=times[5],end=times[6],first_alert_in_window=times[5])])
    cuts=np.array([.1,.2,.3,.4,.5,.8])
    table=runner.threshold_table(scores,y,cuts,times,deadlines,2,.3)
    for i, cut in enumerate(cuts):
        alert=scores>cut
        expected=[int((alert&y).sum()),int((alert&~y).sum()),int((~alert&y).sum()),int((~alert&~y).sum())]
        assert list(table.loc[i,['tp','fp','fn','tn']])==expected
        timely=sum(bool(alert[(times>=e.start)&(times<=e.first_alert_in_window)].any()) for e in deadlines.itertuples())
        assert table.loc[i,'events_timely']==timely
        assert bool(table.loc[i,'maintenance_ok'])==bool(expected[0]>=2 and table.loc[i,'f1']>=.3-1e-12 and timely==2)
    rng=np.random.default_rng(42)
    seconds=np.cumsum(np.array([0,10,10,130,10,10,10,10]*8))
    synthetic=pd.DataFrame({'timestamp':pd.Timestamp('2000-01-01')+pd.to_timedelta(seconds,unit='s'),
                            'COMP':np.resize([1,1,0,0,0,1,0,0],64)})
    synthetic['segment_id']=(synthetic.timestamp.diff().dt.total_seconds().gt(20)|synthetic.index.to_series().eq(0)).cumsum()
    for sensor in baseline.FEATURES: synthetic[sensor]=rng.normal(size=len(synthetic))
    whole, rows, _=running.running_features(synthetic,120)
    for n in [1,3,7,23,48]:
        prefix=running.running_features(synthetic.iloc[:n].copy(),120)[0]
        np.testing.assert_allclose(whole.iloc[:n],prefix,rtol=1e-10,atol=1e-10)
    model=IsolationForest(n_estimators=8,max_samples=8,max_features=1.,bootstrap=False,random_state=42,n_jobs=1).fit(whole[refined.NON_REDUNDANT].to_numpy(float))
    params={'features':refined.NON_REDUNDANT,'max_bridged_gap_seconds':120,'window_minutes':2}
    bundle=make_bundle(model,refined.NON_REDUNDANT,params,'synthetic',8)
    expected=running.smooth(rows,running.record_scores(model,whole,refined.NON_REDUNDANT),2)
    restored=pickle.loads(pickle.dumps(bundle,protocol=pickle.HIGHEST_PROTOCOL))
    np.testing.assert_allclose(runner.score_bundle(restored,synthetic),expected,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(runner.score_bundle(restored,synthetic.iloc[:23]),expected[:23],rtol=1e-10,atol=1e-10)
    return dict(strict_threshold_count_checks=True,causal_running_prefix_checks=True,
                synthetic_pickle_reload_and_score_checks=True,synthetic_fit_trees=8,production_fits=0)


def main():
    if (OUTPUT/'search_manifest.json').exists():
        raise FileExistsError('Ablation already frozen; no additional fits permitted.')
    protocol=json.loads(PROTOCOL.read_text())
    assert protocol['fits']==8 and protocol['max_samples']==[256,1024]
    assert protocol['n_estimators']==500 and protocol['max_features']==1. and protocol['seed']==42
    assert protocol['max_bridged_gap_seconds']==120 and protocol['trailing_median_minutes']==2
    assert set(protocol['subsets'])==set(SUBSETS)
    assert [len(v) for v in SUBSETS.values()]==[23,20,17,12]
    assert all(set(v)<=set(refined.NON_REDUNDANT) for v in SUBSETS.values())
    OUTPUT.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((DATA/'preprocessing_metadata.json').read_text())
    input_paths=[PROTOCOL,DATA/'preprocessing_metadata.json',
                 *(DATA/metadata['data_files'][s] for s in ['train','validation']),
                 PRIOR/'isolation_forest_running_model.json',PRIOR/'isolation_forest_running_model.pkl',
                 *(PRIOR/f'isolation_forest_running_{s}_predictions.csv.gz' for s in ['train','validation'])]
    state=dict(protocol_hash=baseline.sha256_file(PROTOCOL),
               source_hashes=hashes([Path(__file__),*sorted(SOURCE.glob('*.py'))]),
               input_hashes=hashes(input_paths),subsets=SUBSETS,max_samples=[256,1024],
               n_estimators=500,max_features=1.,bootstrap=False,seed=42,gap_seconds=120,
               smoothing_minutes=2,quantiles=runner.QUANTILES.tolist(),test_values_read=False)
    state_path=OUTPUT/'search_state.json'
    if state_path.exists() and json.loads(state_path.read_text())!=state:
        raise ValueError('Frozen source/input/protocol mismatch on resume.')
    write_json(state_path,state)
    write_json(OUTPUT/'preflight_verification.json',preflight())
    print('Preflight PASS; starting bounded eight-fit extension.',flush=True)
    frames=runner.load_development(DATA,metadata)
    prior_params=json.loads((PRIOR/'isolation_forest_running_model.json').read_text())
    control_scores={s:runner.previous_scores(PRIOR,s,frames[s]) for s in frames}
    control_pred=frames['validation'].assign(anomaly_score=control_scores['validation'],
        is_anomaly=control_scores['validation']>prior_params['threshold'])
    control_metric=baseline.point_metrics(control_pred.reported_failure_reference,control_scores['validation'],prior_params['threshold'])
    assert control_metric['tp']==10814
    deadlines=baseline.event_summary(control_pred.assign(alert_episode_id=0),metadata['failure_windows'])
    assert deadlines.detected_during_window.all()
    baseline.write_csv(deadlines,OUTPUT/'validation_control_deadlines.csv')
    minimum_tp,minimum_f1=int(control_metric['tp']),float(control_metric['f1'])
    limits=dict(minimum_tp=minimum_tp,minimum_f1=minimum_f1,deadlines=deadlines[['start','end','first_alert_in_window']].to_dict('records'),target_precision=.9,
                source='Recomputed exactly from unchanged old-v4 validation predictions and threshold',test_values_read=False)
    write_json(OUTPUT/'validation_maintenance_constraints.json',limits)
    features={}; row_frames={}
    for s,frame in frames.items():
        features[s],row_frames[s],_=running.running_features(frame,120)
    tables=[];config_rows=[];best=None

    def register(config_id,bundle,values,raw=None):
        nonlocal best
        cuts=np.quantile(values['train'],runner.QUANTILES)
        quantiles=runner.QUANTILES.copy()
        if config_id=='CONTROL':
            cuts=np.append(cuts,prior_params['threshold']);quantiles=np.append(quantiles,prior_params['threshold_training_quantile'])
        table=runner.threshold_table(values['validation'],frames['validation'].reported_failure_reference,cuts,
              frames['validation'].timestamp,deadlines,minimum_tp,minimum_f1)
        table['training_quantile']=quantiles
        for key,val in dict(config_id=config_id,family=bundle['family'],preset=bundle['preset'],features=len(bundle['features']),
                            window_minutes=0,smoothing_minutes=2,max_samples=bundle['prior_params']['max_samples']).items():
            table[key]=val
        chosen=runner.select_candidate(table) if table.maintenance_ok.any() else table.sort_values(['f1','precision'],ascending=False).iloc[0]
        tables.append(table);config_rows.append(chosen.to_dict())
        checkpoint=OUTPUT/'checkpoints'/config_id
        checkpoint.mkdir(parents=True,exist_ok=True)
        bundle={**bundle,'threshold':float(chosen.threshold),'training_quantile':float(chosen.training_quantile),
                'calibration':dict(quantiles=quantiles.tolist(),thresholds=cuts.tolist())}
        bundle['prior_params']={**bundle['prior_params'],'threshold':float(chosen.threshold),
                               'threshold_training_quantile':float(chosen.training_quantile)}
        runner.save_bundle(checkpoint/'bundle.pkl',bundle)
        np.savez_compressed(checkpoint/'development_scores.npz',**values)
        if raw is not None:np.savez_compressed(checkpoint/'raw_scores.npz',**raw)
        valid=row_frames['validation'][baseline.CONTEXT_COLUMNS].copy()
        valid['anomaly_score']=values['validation'];valid['is_anomaly']=values['validation']>float(chosen.threshold)
        if raw is not None:valid['raw_anomaly_score']=raw['validation']
        baseline.write_csv(valid,checkpoint/'validation_scores.csv.gz')
        baseline.write_csv(table,checkpoint/'threshold_search.csv')
        write_json(checkpoint/'candidate.json',chosen.to_dict())
        receipt=hashes(p for p in checkpoint.iterdir() if p.is_file() and p.name!='checkpoint.json')
        write_json(checkpoint/'checkpoint.json',dict(config_id=config_id,files=receipt,protocol_hash=state['protocol_hash'],
                   source_hashes=state['source_hashes'],input_hashes=state['input_hashes']))
        current=runner.select_candidate(pd.concat(tables,ignore_index=True)).to_dict()
        if best is None or (current['config_id'],current['threshold'])!=(best['config_id'],best['threshold']):
            best=current
            selected=OUTPUT/'checkpoints'/best['config_id']
            (OUTPUT/'selected_bundle.pkl').write_bytes((selected/'bundle.pkl').read_bytes())
            (OUTPUT/'selected_development_scores.npz').write_bytes((selected/'development_scores.npz').read_bytes())
        all_tables=pd.concat(tables,ignore_index=True)
        baseline.write_csv(all_tables,OUTPUT/'validation_threshold_search.csv')
        baseline.write_csv(pd.DataFrame(config_rows),OUTPUT/'validation_configuration_search.csv')
        return chosen.to_dict()

    old_model=pickle.loads((PRIOR/'isolation_forest_running_model.pkl').read_bytes())
    control=make_bundle(old_model,prior_params['features'],prior_params,'previous_v4',prior_params['max_samples'])
    register('CONTROL',control,control_scores)
    completed=0
    for family,names in SUBSETS.items():
        for max_samples in [256,1024]:
            config_id=f'{family}_samples{max_samples}'
            checkpoint=OUTPUT/'checkpoints'/config_id
            if (checkpoint/'checkpoint.json').exists():
                receipt=json.loads((checkpoint/'checkpoint.json').read_text())
                assert receipt['protocol_hash']==state['protocol_hash'] and receipt['source_hashes']==state['source_hashes'] and receipt['input_hashes']==state['input_hashes']
                for filename,expected in receipt['files'].items():assert baseline.sha256_file(Path(filename))==expected
                bundle=pickle.loads((checkpoint/'bundle.pkl').read_bytes())
                with np.load(checkpoint/'development_scores.npz') as saved:values={s:saved[s] for s in frames}
                with np.load(checkpoint/'raw_scores.npz') as saved:raw={s:saved[s] for s in frames}
            else:
                model=IsolationForest(n_estimators=500,max_samples=max_samples,max_features=1.,bootstrap=False,random_state=42,n_jobs=-1)
                model.fit(features['train'][names].to_numpy(float))
                raw={s:running.record_scores(model,features[s],names) for s in frames}
                values={s:running.smooth(row_frames[s],raw[s],2) for s in frames}
                bundle=make_bundle(model,names,prior_params,family,max_samples)
            chosen=register(config_id,bundle,values,raw)
            # A real validation-prefix reload check for every candidate.
            restored=pickle.loads((checkpoint/'bundle.pkl').read_bytes())
            prefix=frames['validation'].iloc[:2048]
            np.testing.assert_allclose(runner.score_bundle(restored,prefix),values['validation'][:len(prefix)],rtol=1e-10,atol=1e-10)
            completed+=1
            write_json(OUTPUT/'progress.json',dict(completed_fits=completed,planned_fits=8,last_config=config_id,
                candidate_validation=chosen,best_validation=best,test_values_read=False))
            print(f'[{completed}/8] {config_id}; candidate P={chosen["precision"]:.6f} R={chosen["recall"]:.6f} F1={chosen["f1"]:.6f} eligible={chosen["maintenance_ok"]}; best P={best["precision"]:.6f}',flush=True)
    assert completed==8
    table=pd.concat(tables,ignore_index=True)
    table['selected']=(table.config_id.eq(best['config_id'])&table.smoothing_minutes.eq(best['smoothing_minutes'])&table.threshold.eq(best['threshold']))
    baseline.write_csv(table,OUTPUT/'validation_threshold_search.csv')
    configs=pd.DataFrame(config_rows);configs['selected']=configs.config_id.eq(best['config_id'])
    baseline.write_csv(configs,OUTPUT/'validation_configuration_search.csv')
    selected_bundle=pickle.loads((OUTPUT/'selected_bundle.pkl').read_bytes())
    with np.load(OUTPUT/'selected_development_scores.npz') as saved: selected_scores={s:saved[s] for s in frames}
    pred,metric,events,burden=runner.save_evaluation(row_frames['validation'],selected_scores['validation'],best['threshold'],metadata['failure_windows'],OUTPUT,'validation')
    assert metric['tp']==best['tp'] and metric['fp']==best['fp'] and abs(metric['f1']-best['f1'])<1e-12
    np.testing.assert_allclose(runner.score_bundle(selected_bundle,frames['validation'].iloc[:2048]),selected_scores['validation'][:2048],rtol=1e-10,atol=1e-10)
    params=dict(**best,feature_names=selected_bundle['features'],selection_split='validation',kind='control',
        score_contract='Use runner.score_bundle on frozen selected bundle; never cached old test predictions',
        minimum_validation_tp=minimum_tp,minimum_validation_f1=minimum_f1,target_precision=.9,
        fits_completed=8,test_values_read=False,frozen_before_test_load=True,
        test_evaluation='Exploratory; test data was observed in earlier experiments',
        frozen_at=datetime.now().astimezone().isoformat())
    write_json(OUTPUT/'parameters.json',params)
    checks=dict(preflight_passed=True,production_fits_completed=8,every_candidate_reload_prefix_passed=True,
        selected_validation_count_consistency=True,strict_threshold_counts=True,test_values_read=False)
    write_json(OUTPUT/'verification.json',checks)
    for filename,expected in {**state['source_hashes'],**state['input_hashes']}.items():
        assert baseline.sha256_file(Path(filename))==expected,filename
    frozen=[p for p in OUTPUT.rglob('*') if p.is_file() and p.name not in ['progress.json','search_manifest.json']]
    manifest=dict(**state,selection_split='validation',frozen_at=params['frozen_at'],completed_fits=8,
                  selected=best,artifact_hashes=hashes(frozen),status='READY',evaluation_performed=False)
    write_json(OUTPUT/'search_manifest.json',manifest)
    runner.verify_frozen(manifest)
    print(json.dumps(dict(status='READY',selected=best,manifest=str(OUTPUT/'search_manifest.json'),test_values_read=False)),flush=True)

if __name__=='__main__':main()

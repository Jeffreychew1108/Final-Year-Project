"""Validate a pressure-focused calibration, select one joint DAE, then evaluate it."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import tune_dae_max as run


def scores(errors, scales, kind, minutes, frames):
    return {s:run.quality.smooth(frames[s],run.residual_score(v,scales,kind),minutes) for s,v in errors.items()}


def adjusted_scales(train_errors, oil, current):
    scales=run.calibrate(train_errors)
    scales[5:] *= [oil,current]
    return scales


def pressure_search(out):
    final=out/'final'
    protocol=json.loads((final/'extension_protocol.json').read_text())
    if (final/'pressure_grid.csv.gz').exists():
        raise FileExistsError('Pressure calibration results already exist.')
    frames={s:run.nets.read_frame(s) for s in ['train','validation']}
    windows=json.loads((run.nets.DATA/'preprocessing_metadata.json').read_text())['failure_windows']
    floor,deadlines=run.metric_floor('validation')
    sources=[Path(__file__),Path(run.__file__),Path(run.nets.__file__),Path(run.quality.__file__),out/'protocol.json',
             final/'extension_protocol.json',run.PRIOR/'validation_metrics.csv',run.PRIOR/'validation_failure_events.csv',
             run.nets.DATA/'scaler_parameters.json',run.nets.DATA/'preprocessing_metadata.json',
             *[run.nets.DATA/f'metropt3_{s}.csv.gz' for s in frames]]
    tables=[]
    for config in protocol['models']:
        folder=run.nets.prepare(config,42,frames,out)
        sources.append(folder/'errors.npz')
        errors=run.load_errors(folder)
        for oil,current in protocol['scales']:
            scales=adjusted_scales(errors['train'],oil,current)
            raw={s:run.residual_score(v,scales,'group_log_mean') for s,v in errors.items()}
            for minutes in protocol['windows']:
                arrays={s:run.quality.smooth(frames[s],v,minutes) for s,v in raw.items()}
                cuts=np.quantile(arrays['train'],run.QUANTILES)
                table=run.quality.threshold_metrics(frames['validation'],arrays['validation'],cuts,windows,deadlines)
                table['pr_auc_trapezoidal']=run.pr_area(frames['validation'],arrays['validation'])
                table['eligible']=run.checks(table,floor).all(axis=1)
                tables.append(table.assign(config=config,kind='group_log_mean',minutes=minutes,q=run.QUANTILES,oil=oil,current=current))
        print('calibration complete',config,flush=True)
    grid=pd.concat(tables,ignore_index=True)
    grid.to_csv(final/'pressure_grid.csv.gz',index=False)
    sources.append(final/'pressure_grid.csv.gz')
    run.write_json(final/'pressure_receipt.json',dict(test_values_read=False,artifact_sha256={str(p.resolve()):run.sha256(p) for p in sources}))


def select(out):
    final=out/'final'
    if (final/'freeze.json').exists():
        raise FileExistsError('Joint selection is frozen.')
    base_freeze=json.loads((out/'freeze.json').read_text())
    extension=json.loads((final/'pressure_receipt.json').read_text())
    for manifest in [base_freeze,extension]:
        run.verify_frozen(manifest)
    base=pd.read_csv(out/'validation_search.csv.gz',float_precision='round_trip').assign(oil=1,current=1)
    extra=pd.read_csv(final/'pressure_grid.csv.gz',float_precision='round_trip')
    grid=pd.concat([base,extra],ignore_index=True)
    grid.to_csv(final/'validation_search.csv.gz',index=False)
    eligible=grid[grid.eligible].sort_values(run.RANK+['oil','current'],ascending=run.ASCENDING+[True,True],kind='stable')
    frames={s:run.nets.read_frame(s) for s in ['train','validation']}
    windows=json.loads((run.nets.DATA/'preprocessing_metadata.json').read_text())['failure_windows']
    floor,deadlines=run.metric_floor('validation')
    gates=[]
    artifacts={**base_freeze['artifact_sha256'],**extension['artifact_sha256']}
    for candidate in eligible.drop_duplicates('config').head(2).to_dict('records'):
        repeats=[]
        for seed in [42,0,1]:
            folder=run.nets.prepare(candidate['config'],seed,frames,out)
            errors=run.load_errors(folder)
            scales=adjusted_scales(errors['train'],candidate['oil'],candidate['current'])
            values=scores(errors,scales,candidate['kind'],int(candidate['minutes']),frames)
            cut=float(np.quantile(values['train'],candidate['q']))
            metric=run.quality.threshold_metrics(frames['validation'],values['validation'],[cut],windows,deadlines)
            metric['pr_auc_trapezoidal']=run.pr_area(frames['validation'],values['validation'])
            checks=run.checks(metric,floor).iloc[0].to_dict()
            if seed==42:
                assert abs(cut-candidate['threshold'])<1e-14 and all(checks.values())
            path=folder/('weights.pt' if candidate['config'] in run.nets.NEW_IDS else 'model.keras')
            for source in [path,folder/'errors.npz']:
                artifacts[str(source.resolve())]=run.sha256(source)
            row={k:candidate[k] for k in ['config','minutes','kind','q','oil','current']}
            repeats.append(dict(**row,seed=seed,threshold=cut,scales=scales.tolist(),model_path=str(path.resolve()),
                                validation=metric.iloc[0].to_dict(),passes=checks,eligible=all(checks.values())))
        gates.append(repeats)
    chosen=next((g for g in gates if all(r['eligible'] for r in g)),gates[0] if gates else [])
    selected=dict(profiles=444,cutoffs=len(grid),eligible=len(eligible),eligible_90=int((eligible.precision>=.90).sum()),
                  test_values_read=False,selection_split='validation',shortlisted=gates,chosen=chosen,
                  diagnostic_best_f1=grid.sort_values(['f1','precision'],ascending=False).iloc[0].to_dict(),
                  best_eligible_per_network=eligible.drop_duplicates('config').to_dict('records'))
    run.write_json(final/'selection.json',selected)
    for path in [out/'freeze.json',final/'selection.json',final/'validation_search.csv.gz',final/'pressure_receipt.json']:
        artifacts[str(path.resolve())]=run.sha256(path)
    freeze=dict(test_values_read=False,artifact_sha256=artifacts)
    run.verify_frozen(freeze)
    run.write_json(final/'freeze.json',freeze)
    print('FROZEN',len(eligible),'eligible.',[(r['config'],r['kind'],r['oil'],r['current'],r['q'],r['eligible']) for r in chosen],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['pressure','select','evaluate'])
    parser.add_argument('--out',type=Path,default=run.nets.DEFAULT)
    args=parser.parse_args()
    if args.phase=='evaluate':
        run.evaluate(args.out.resolve()/'final')
    else:
        (pressure_search if args.phase=='pressure' else select)(args.out.resolve())

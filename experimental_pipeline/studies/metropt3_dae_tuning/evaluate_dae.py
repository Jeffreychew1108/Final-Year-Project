"""Audited export-only adapter for the already-frozen DAE evaluation.

The original runner remains byte-unchanged for its frozen manifest. Its exporter
passes overlapping dictionaries as separate keyword expansions, which Python
rejects. This adapter verifies shared metrics agree, then merges them literally.
Networks, reconstruction scores, calibration, thresholds and flags are unchanged.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import tune_dae as original


def save_evaluation(frame, scores, errors, row, output, split, windows, baseline, selection, deadlines):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    pred=frame[baseline.CONTEXT_COLUMNS].copy().reset_index(drop=True)
    contribution=errors if row['kind']=='mse' else errors/np.asarray(row['scales'])
    contribution=selection.smooth(frame,contribution,int(row['window_minutes']))
    pred['anomaly_score']=scores
    pred['is_anomaly']=scores>row['threshold']
    pred['top_sensor']=np.asarray(baseline.FEATURES)[contribution.argmax(axis=1)]
    pred,episodes=baseline.build_alert_episodes(pred)
    point=baseline.point_metrics(pred.reported_failure_reference,scores,row['threshold'])
    exact=selection.threshold_metrics(frame,scores,[row['threshold']],windows,deadlines).iloc[0].to_dict()
    for key in point.keys() & exact.keys():
        if not np.isclose(point[key],exact[key],rtol=1e-12,atol=1e-12,equal_nan=True):
            raise ValueError(f'Independent metric calculations disagree: {key}')
    if len(episodes)!=exact['total_episodes'] or int(episodes.reference_observations.eq(0).sum())!=exact['pure_outside_episodes']:
        raise ValueError('Export and exact episode counts disagree.')
    metric={'track':row['track'],'split':split,**point,**exact}
    events=baseline.event_summary(pred,windows)
    burden=dict(track=row['track'],split=split,alert_rows=exact['alert_rows'],
        alert_episodes=exact['total_episodes'],outside_reference_alert_rows=exact['fp'],
        outside_reference_alert_episodes=exact['pure_outside_episodes'],
        any_outside_reference_alert_episodes=exact['any_outside_episodes'],
        sustained_60_second_episodes=int(episodes.span_seconds.ge(60).sum()))
    for suffix,table in [('predictions.csv.gz',pred),('metrics.csv',pd.DataFrame([metric])),
        ('failure_events.csv',events),('alert_episodes.csv',episodes),('alert_burden.csv',pd.DataFrame([burden]))]:
        baseline.write_csv(table,output/f'{split}_{suffix}')
    return metric,events,burden


def run(args):
    output=Path(args.output_dir).resolve()
    manifest=__import__('json').loads((output/'frozen_manifest.json').read_text())
    original.verify_frozen(manifest)
    failed_start=output/'evaluation_attempt1_started.json'
    original.write_json(output/'evaluation_code_repair.json',{
        'purpose':'Export-only correction of duplicate metric keyword expansion',
        'original_frozen_manifest_sha256':original.sha256(output/'frozen_manifest.json'),
        'original_runner_sha256':original.sha256(Path(original.__file__)),
        'repair_source_sha256':original.sha256(Path(__file__)),
        'first_attempt':('Parsed test and calculated first baseline scores; failed before exporting any track metrics'
            if failed_start.exists() else 'Export adapter applied before first evaluation'),
        'failed_attempt_start_sha256':original.sha256(failed_start) if failed_start.exists() else None,
        'selection_models_calibration_thresholds_scores_flags_changed':False,
        'shared_metric_agreement_asserted':True})
    exporter=original.save_evaluation
    original.save_evaluation=save_evaluation
    try:
        result=original.evaluate(args)
    finally:
        original.save_evaluation=exporter
    original.write_json(output/'evaluation_repair_receipt.json',{
        'evaluation_summary_sha256':original.sha256(output/'evaluation_summary.json'),
        'evaluation_manifest_sha256':original.sha256(output/'evaluation_manifest.json'),
        'repair_source_sha256':original.sha256(Path(__file__)),
        'repair_metadata_sha256':original.sha256(output/'evaluation_code_repair.json'),
        'frozen_models_and_settings_verified_after_evaluation':True})
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=original.DEFAULT_OUTPUT)
    protocol=__import__('json').loads(original.PROTOCOL_PATH.read_text())
    parser.add_argument('--data-dir',type=Path,default=Path(protocol['data_dir']))
    run(parser.parse_args())

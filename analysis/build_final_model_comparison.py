"""Recalculate model metrics and event timing from the local replay database."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'dashboard'))
import dashboard_data as data
from prepare_dashboard import average_precision

NAMES = {'fixed': 'Fixed Threshold (k=5.25)', 'if': 'Isolation Forest',
         'dae': 'Smoothed DAE', 'combined': 'Combined IF + DAE (p264)', 'combined_v2': 'Combined IF + DAE (v2)',
         'combined_v3': 'Combined IF + DAE (v3)'}


def compute(frame,score,flags,windows):
    y=frame.reported_failure_reference.to_numpy(dtype=bool)
    times=pd.DatetimeIndex(frame.timestamp).as_unit('ns')
    segment=frame.segment_id.to_numpy()
    reset=np.r_[True,(segment[1:]!=segment[:-1])|(np.diff(times.asi8)>20_000_000_000)]
    starts=flags&(reset|~np.r_[False,flags[:-1]])
    ids=np.cumsum(starts)
    total=int(starts.sum())
    tp=int((y&flags).sum());fp=int((~y&flags).sum())
    fn=int(y.sum())-tp;tn=int((~y).sum())-fp
    row=dict(observations=len(frame),reference_positive_rows=int(y.sum()),tp=tp,fp=fp,fn=fn,tn=tn,
        precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),
        average_precision_AP=float(average_precision(y,score)),total_alert_episodes=total,
        false_alert_episodes=total-len(np.unique(ids[flags&y])),
        any_outside_episodes=len(np.unique(ids[flags&~y])))
    events=[]
    for w in windows:
        mask=np.asarray((times>=pd.Timestamp(w['Start']))&(times<=pd.Timestamp(w['End'])))
        if not mask.any(): continue
        active=np.flatnonzero(flags&mask)
        first=None if not len(active) else times[active[0]]
        events.append(dict(failure=w['Failure'],start=w['Start'],end=w['End'],reference_rows=int(mask.sum()),
             flagged_rows=len(active),event_recall=len(active)/mask.sum(),detected=bool(len(active)),
             first_alert_in_window=None if first is None else str(first),
             delay_seconds=None if first is None else (first-pd.Timestamp(w['Start'])).total_seconds()))
    row['events_detected']=sum(e['detected'] for e in events)
    return row,events


def main():
    windows = data.load_manifest()['failure_windows']
    rows, events = [], []
    columns = ['timestamp_ns', 'segment_id', 'reported_failure_reference']
    for model in NAMES:
        columns.extend([model + '_score', model + '_alert'])
    with data._connection() as db:
        for split in ('validation', 'test'):
            query = 'SELECT ' + ', '.join(columns) + ' FROM records WHERE split=? ORDER BY timestamp_ns'
            frame = pd.read_sql_query(query, db, params=(split,))
            frame['timestamp'] = pd.to_datetime(frame.timestamp_ns, unit='ns')
            for model, name in NAMES.items():
                scores = frame[model + '_score'].to_numpy()
                flags = frame[model + '_alert'].to_numpy(dtype=bool)
                metrics, timing = compute(frame, scores, flags, windows)
                if model == 'combined':
                    previous_ratio = np.minimum(frame.if_score, frame.dae_score)
                    metrics['previous_supporting_min_ratio_AP'] = average_precision(
                        frame.reported_failure_reference, previous_ratio)
                rows.append(dict(model=name, split=split, **metrics))
                events.extend(dict(model=name, split=split, **event) for event in timing)
    out = ROOT / 'results/latest/final_comparison'
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / 'model_comparison.csv', index=False)
    pd.DataFrame(events).to_csv(out / 'detection_timing.csv', index=False)
    print(f'Wrote comparison and timing tables to {out}')


if __name__ == '__main__':
    main()

"""Train/validation-only score/policy selection; separately frozen test evaluation.

The previous experiment is immutable. Higher continuous scores mean unusual
operation; policy flags use causal hysteresis and never backfill past readings.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

WORK = Path(__file__).resolve().parent
BASE = WORK.parent
SOURCE = BASE / 'studies/metropt3_if_tuning'
sys.path.insert(0, str(SOURCE))
import tune_if_precision as runner
from if_alert_policy import causal_alerts

OUTPUT = SOURCE / 'results/2026-10-27-precision-stability'
PREVIOUS = SOURCE / 'results/2026-10-26-precision/final'
DATA = BASE.parent / 'outputs/metropt3_preprocessing'


def load_development(data_dir, metadata):
    return {split: runner.baseline.read_split(data_dir, split, metadata)
            for split in ['train', 'validation']}


def make_context(frame, windows, deadlines):
    times = pd.DatetimeIndex(frame.timestamp)
    masks, early, names = [], [], []
    for window in windows:
        mask = (times >= pd.Timestamp(window['Start'])) & (times <= pd.Timestamp(window['End']))
        if mask.any():
            names.append(window['Failure'])
            masks.append(mask)
    if len(masks) != len(deadlines):
        raise ValueError('Every observed event requires a predeclared first-alert deadline.')
    for mask, deadline in zip(masks, deadlines):
        early.append(mask & (times <= pd.Timestamp(deadline)))
    reset = frame.segment_id.ne(frame.segment_id.shift()).to_numpy() | np.r_[True, np.diff(times.as_unit('ns').asi8) > 20_000_000_000]
    return dict(y=frame.reported_failure_reference.to_numpy(bool), times=times,
                masks=masks, early=early, names=names, reset=reset)


def measure(ctx, flags, score_ap):
    flags = np.asarray(flags, bool)
    y = ctx['y']
    if flags.shape != y.shape:
        raise ValueError('Policy flags must preserve every input row.')
    tp, fp = int((flags & y).sum()), int((flags & ~y).sum())
    fn, tn = int((~flags & y).sum()), int((~flags & ~y).sum())
    starts = flags & (~np.r_[False, flags[:-1]] | ctx['reset'])
    episode = starts.cumsum()
    total = int(starts.sum())
    touching = len(np.unique(episode[flags & y]))
    any_outside = len(np.unique(episode[flags & ~y]))
    row = dict(tp=tp, fp=fp, fn=fn, tn=tn, observations=len(y),
        reference_positive_rows=int(y.sum()), alert_rows=tp+fp,
        precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn) if tp+fn else 0.,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0., accuracy=(tp+tn)/len(y),
        average_precision_AP=float(score_ap), total_episodes=total,
        pure_outside_episodes=total-touching, any_outside_episodes=any_outside)
    for i, (mask, early) in enumerate(zip(ctx['masks'], ctx['early'])):
        row[f'window_tp_{i}'] = int(flags[mask].sum())
        row[f'timely_{i}'] = bool(flags[early].any())
    return row


def basic_preserved(row, floors):
    return bool(row['tp'] >= floors['minimum_tp'] and
        all(row[f'window_tp_{i}'] >= minimum and row[f'timely_{i}']
            for i, minimum in enumerate(floors['minimum_window_tp'])))


def is_eligible(row, floors):
    return bool(basic_preserved(row, floors)
        and row['precision'] >= floors['minimum_precision']-1e-12
        and row['f1'] >= floors['minimum_f1']-1e-12
        and row['average_precision_AP'] >= floors['minimum_ap']-1e-12
        and row['total_episodes'] <= floors['max_total_episodes']
        and row['pure_outside_episodes'] <= floors['max_pure_outside_episodes']
        and row['any_outside_episodes'] <= floors['max_any_outside_episodes'])


def choose(table, fallback):
    eligible = table.loc[table.replacement_eligible.astype(bool)]
    if eligible.empty:
        return dict(fallback), False
    order = ['precision', 'f1', 'pure_outside_episodes', 'total_episodes', 'opening_seconds', 'closing_seconds', 'score_id']
    selected = eligible.sort_values(order, ascending=[False, False, True, True, True, True, True], kind='stable').iloc[0]
    return selected.to_dict(), True


def apply_policy(frame, scores, params):
    return causal_alerts(frame.timestamp, frame.segment_id, scores,
        float(params['entry_threshold']), float(params['exit_threshold']),
        float(params['opening_seconds']), float(params['closing_seconds']))


def model_scores(bundle, frame):
    family = bundle['source_family']
    if family == 'current':
        return runner.score_bundle(bundle['component_bundle'], frame)
    if family == 'seed':
        import if_seed_scores
        return if_seed_scores.predict(bundle['component_bundle'], frame, bundle['score_id'])
    import if_subspace_scores
    return if_subspace_scores.predict(bundle['component_bundle'], frame, bundle['score_id'])


def export(frame, scores, flags, params, windows, output, split, context):
    pred = frame[runner.baseline.CONTEXT_COLUMNS].copy().assign(
        anomaly_score=scores, is_anomaly=flags, top_sensor='')
    pred, episodes = runner.baseline.build_alert_episodes(pred)
    pred = pred.drop(columns='top_sensor')
    episodes = episodes.drop(columns='top_sensor_at_peak')
    metric = dict(split=split, **measure(context, flags,
        average_precision_score(context['y'], scores)))
    for key in ['entry_threshold', 'exit_threshold', 'opening_seconds', 'closing_seconds', 'score_id']:
        metric[key] = params[key]
    events = runner.baseline.event_summary(pred, windows)
    # Independently maintained episode definitions must match the shared exporter.
    if len(episodes) != metric['total_episodes'] or int(episodes.reference_observations.eq(0).sum()) != metric['pure_outside_episodes']:
        raise ValueError('Policy metric and exported alert-episode counts disagree.')
    for suffix, table in [('predictions.csv.gz', pred), ('metrics.csv', pd.DataFrame([metric])),
        ('failure_events.csv', events), ('alert_episodes.csv', episodes)]:
        runner.baseline.write_csv(table, output / f'{split}_{suffix}')
    return metric, events


def search(output=OUTPUT):
    import if_seed_scores
    import if_subspace_scores
    output = Path(output).resolve()
    if (output/'search_manifest.json').exists():
        raise FileExistsError('This continuation is frozen; use a separate experiment for new choices.')
    protocol = json.loads((output/'protocol.json').read_text())
    previous = Path(protocol['previous_dir'])
    prior_manifest = json.loads((previous/'search_manifest.json').read_text())
    runner.verify_frozen(prior_manifest)
    previous_params = json.loads((previous/'parameters.json').read_text())
    metadata = json.loads((DATA/'preprocessing_metadata.json').read_text())
    frames = load_development(DATA, metadata)
    ctx = make_context(frames['validation'], metadata['failure_windows'], protocol['validation']['deadlines'])
    seed_bundle, seed_scores = if_seed_scores.prepare(output/'seed_components')
    sub_bundle, sub_scores = if_subspace_scores.prepare(output/'subspace_components')
    current_bundle = pickle.loads((previous/'selected_bundle.pkl').read_bytes())
    with np.load(previous/'selected_development_scores.npz') as saved:
        current = {split: saved[split] for split in ['train', 'validation']}
    all_scores = dict(current_control=current, **seed_scores, **sub_scores)
    if len(all_scores) != 24:
        raise ValueError(f'Expected24 predeclared scores, got{len(all_scores)}.')
    families = {key: ('current' if key == 'current_control' else 'seed' if key.startswith('seed_')
                     else 'fusion' if key.startswith('fusion_') else 'individual') for key in all_scores}
    source_families = {key: ('current' if families[key] == 'current' else 'seed' if families[key] == 'seed' else 'subspace') for key in all_scores}
    ap = {key: float(average_precision_score(ctx['y'], scores['validation'])) for key, scores in all_scores.items()}
    rows, fallback = [], None
    quantiles = np.asarray(protocol['threshold_quantiles'])
    for score_id, scores in all_scores.items():
        cuts = np.quantile(scores['train'], quantiles)
        pairs = list(zip(quantiles, cuts))
        if score_id == 'current_control':
            pairs.append((previous_params['training_quantile'], previous_params['threshold']))
        for q, cut in pairs:
            flags = scores['validation'] > cut
            row = dict(score_id=score_id, score_family=families[score_id], policy_kind='direct',
                entry_quantile=float(q), exit_quantile=float(q), entry_threshold=float(cut), exit_threshold=float(cut),
                opening_seconds=0, closing_seconds=0, **measure(ctx, flags, ap[score_id]))
            row['basic_preserved'] = basic_preserved(row, protocol['validation'])
            row['replacement_eligible'] = is_eligible(row, protocol['validation'])
            row['target_met'] = row['replacement_eligible'] and row['precision'] >= protocol['goal_precision']
            rows.append(row)
            if score_id == 'current_control' and float(cut) == previous_params['threshold']:
                fallback = dict(row)
        print(f'Score{score_id}: AP={ap[score_id]:.6f}; direct cutoffs complete.', flush=True)
    direct = pd.DataFrame(rows)
    runner.baseline.write_csv(direct, output/'validation_direct_search.csv')
    shortlist = [dict(fallback)]
    for family in ['seed', 'individual', 'fusion']:
        table = direct.loc[direct.score_family.eq(family)]
        basic = table.loc[table.basic_preserved]
        chosen = (basic.sort_values(['precision', 'f1'], ascending=False) if not basic.empty
                  else table.sort_values(['f1', 'precision'], ascending=False)).iloc[0].to_dict()
        shortlist.append(chosen)
    runner.baseline.write_csv(pd.DataFrame(shortlist), output/'policy_score_shortlist.csv')
    for parent in shortlist:
        score_id, qstar = parent['score_id'], parent['entry_quantile']
        scores = all_scores[score_id]
        entry_qs = np.unique(np.clip(qstar+np.asarray(protocol['entry_offsets']), *protocol['quantile_clip']))
        settings = set()
        for eq in entry_qs:
            for delta, opening, closing in itertools.product(protocol['exit_deltas'], protocol['opening_seconds'], protocol['closing_seconds']):
                xq = max(protocol['quantile_clip'][0], float(eq-delta))
                settings.add((float(eq), xq, opening, closing))
        for eq, xq, opening, closing in sorted(settings):
            entry, exit_ = np.quantile(scores['train'], [eq, xq])
            rule = dict(entry_threshold=float(entry), exit_threshold=float(exit_), opening_seconds=opening, closing_seconds=closing)
            flags = apply_policy(frames['validation'], scores['validation'], rule)
            row = dict(score_id=score_id, score_family=families[score_id], policy_kind='hysteresis',
                entry_quantile=eq, exit_quantile=xq, **rule, **measure(ctx, flags, ap[score_id]))
            row['basic_preserved'] = basic_preserved(row, protocol['validation'])
            row['replacement_eligible'] = is_eligible(row, protocol['validation'])
            row['target_met'] = row['replacement_eligible'] and row['precision'] >= protocol['goal_precision']
            rows.append(row)
        runner.baseline.write_csv(pd.DataFrame(rows[len(direct):]), output/'validation_policy_search.csv')
        runner.write_json(output/'progress.json', dict(last_policy_score=score_id, comparisons=len(rows), test_values_read=False))
        print(f'Policy{score_id}: {len(settings)} settings complete.', flush=True)
    table = pd.DataFrame(rows)
    selected, improved = choose(table, fallback)
    score_id = selected['score_id']
    selected.update(replacement_found=improved, source_family=source_families[score_id],
        selection_split='validation', test_status='Previously examined; exploratory; no new test selection',
        test_values_read=False, seed=42, source_score_family=families[score_id])
    component_bundle = {'current': current_bundle, 'seed': seed_bundle, 'subspace': sub_bundle}[selected['source_family']]
    frozen_bundle = dict(source_family=selected['source_family'], score_id=score_id, component_bundle=component_bundle)
    runner.save_bundle(output/'selected_bundle.pkl', frozen_bundle)
    runner.write_json(output/'parameters.json', selected)
    table['selected'] = (table.score_id.eq(score_id) & table.policy_kind.eq(selected['policy_kind'])
        & table.entry_threshold.eq(selected['entry_threshold']) & table.exit_threshold.eq(selected['exit_threshold'])
        & table.opening_seconds.eq(selected['opening_seconds']) & table.closing_seconds.eq(selected['closing_seconds']))
    runner.baseline.write_csv(table, output/'validation_search.csv')
    runner.write_json(output/'search_summary.json', dict(new_forest_configurations=8, continuous_scores=len(all_scores),
        direct_comparisons=len(direct), policy_comparisons=len(table)-len(direct), eligible_comparisons=int(table.replacement_eligible.sum()),
        target_passing_comparisons=int(table.target_met.sum()), replacement_found=improved, selected=selected))
    val_scores = all_scores[score_id]['validation']
    val_flags = apply_policy(frames['validation'], val_scores, selected)
    export(frames['validation'], val_scores, val_flags, selected, metadata['failure_windows'], output, 'validation', ctx)
    helper_paths = [Path(__file__), WORK/'if_seed_scores.py', WORK/'if_subspace_scores.py', WORK/'if_alert_policy.py']
    sources = {**prior_manifest['source_hashes'], **{str(p.resolve()): runner.baseline.sha256_file(p) for p in helper_paths}}
    inputs = {**prior_manifest['input_hashes'], str(previous/'search_manifest.json'): runner.baseline.sha256_file(previous/'search_manifest.json')}
    for folder in ['seed_components', 'subspace_components']:
        for name in ['manifest.json', 'bundle.pkl', 'scores.npz']:
            path = output/folder/name
            inputs[str(path)] = runner.baseline.sha256_file(path)
    artifacts = {**prior_manifest['artifact_hashes'], **{str(path): runner.baseline.sha256_file(path)
        for path in output.iterdir() if path.is_file() and path.name != 'progress.json'}}
    manifest = dict(source_hashes=sources, input_hashes=inputs, artifact_hashes=artifacts,
        data_dir=str(DATA), previous_dir=str(previous), selection_split='validation', test_values_read=False,
        selected_score_id=score_id, replacement_found=improved)
    runner.verify_frozen(manifest)
    runner.write_json(output/'search_manifest.json', manifest)
    print(json.dumps(dict(frozen=True, replacement_found=improved, selected=selected)), flush=True)
    return selected


def evaluate(output=OUTPUT):
    output = Path(output).resolve()
    manifest = json.loads((output/'search_manifest.json').read_text())
    runner.verify_frozen(manifest)  # Mandatory before the test parser.
    params = json.loads((output/'parameters.json').read_text())
    protocol = json.loads((output/'protocol.json').read_text())
    bundle = pickle.loads((output/'selected_bundle.pkl').read_bytes())
    metadata = json.loads((Path(manifest['data_dir'])/'preprocessing_metadata.json').read_text())
    frame = runner.baseline.read_split(Path(manifest['data_dir']), 'test', metadata)
    previous = Path(manifest['previous_dir'])
    old_events = pd.read_csv(previous/'test_failure_events.csv', parse_dates=['first_alert_in_window'])
    ctx = make_context(frame, metadata['failure_windows'], old_events.first_alert_in_window.tolist())
    scores = model_scores(bundle, frame)
    flags = apply_policy(frame, scores, params)
    metric, events = export(frame, scores, flags, params, metadata['failure_windows'], output, 'test', ctx)
    floor = protocol['test_audit_only']
    tests = [dict(constraint='Precision >=90%', actual=metric['precision'], required=.9, passed=metric['precision']>=.9)]
    for label, key, bound, minimum in [('Recall/TP preserved', 'tp', floor['minimum_tp'], True),
        ('Precision preserved','precision',floor['minimum_precision'],True), ('F1 preserved','f1',floor['minimum_f1'],True),
        ('AP preserved','average_precision_AP',floor['minimum_ap'],True),
        ('Total episodes reduced','total_episodes',floor['max_total_episodes'],False),
        ('Pure outside episodes reduced','pure_outside_episodes',floor['max_pure_outside_episodes'],False)]:
        value = metric[key]
        tests.append(dict(constraint=label, actual=value, required=bound,
            passed=bool(value>=bound-1e-12 if minimum else value<=bound)))
    for i, minimum in enumerate(floor['minimum_window_tp']):
        tests.append(dict(constraint=f'{ctx["names"][i]} TP preserved', actual=metric[f'window_tp_{i}'], required=minimum,
            passed=metric[f'window_tp_{i}']>=minimum))
        tests.append(dict(constraint=f'{ctx["names"][i]} deadline preserved', actual=bool(metric[f'timely_{i}']), required=True,
            passed=bool(metric[f'timely_{i}'])))
    runner.baseline.write_csv(pd.DataFrame(tests), output/'test_constraints.csv')
    old_metrics = pd.concat([pd.read_csv(previous/f'{split}_metrics.csv') for split in ['validation','test']])
    old_metrics['model'] = 'Previous20-feature seed42'
    new_metrics = pd.concat([pd.read_csv(output/'validation_metrics.csv'), pd.DataFrame([metric])])
    new_metrics['model'] = 'Continuation validation-selected'
    runner.baseline.write_csv(pd.concat([old_metrics,new_metrics],ignore_index=True), output/'model_comparison_metrics.csv')
    prefix = frame.iloc[:min(2048,len(frame))].copy()
    prefix_scores = model_scores(bundle,prefix)
    prefix_flags = apply_policy(prefix,prefix_scores,params)
    checks = [dict(check='score prefix reload',passed=bool(np.allclose(prefix_scores,scores[:len(prefix)],rtol=1e-10,atol=1e-10))),
        dict(check='policy prefix reload',passed=bool(np.array_equal(prefix_flags,flags[:len(prefix)]))),
        dict(check='unchanged row count',passed=len(frame)==metadata['counts']['test_rows'])]
    runner.verify_frozen(manifest)
    checks.append(dict(check='frozen input/source/artifact hashes',passed=True))
    runner.baseline.write_csv(pd.DataFrame(checks),output/'verification.csv')
    result = dict(exploratory=True, all_verification_checks_passed=all(x['passed'] for x in checks),
        all_test_targets_met=all(x['passed'] for x in tests), replacement_found=params['replacement_found'], test=metric)
    runner.write_json(output/'evaluation_summary.json',result)
    print(json.dumps(result),flush=True)
    if not result['all_verification_checks_passed']:
        raise ValueError('Frozen model/policy evaluation verification failed.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['search','evaluate'],required=True)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    args = parser.parse_args()
    (search if args.phase=='search' else evaluate)(args.output_dir)


if __name__=='__main__':
    main()

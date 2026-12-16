"""Fixed all-11 seed ensembles calibrated on training scores only.

No fit or test parser is called here. Existing two-minute causal medians are
calibrated separately per forest, then aggregated without further smoothing.
"""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import pickle
import platform
import sys
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / 'studies/metropt3_if_tuning'
sys.path.insert(0, str(CODE))
import isolation_forest_running as running
import fixed_threshold_baseline as baseline

PRIOR = CODE / 'results/2026-10-26-precision/final'
DATA = ROOT.parent / 'outputs/metropt3_preprocessing'
DEFAULT_OUTPUT = CODE / 'results/2026-10-27-precision-stability/seed_components'
PROTOCOL = DEFAULT_OUTPUT.parent / 'protocol.json'
SEEDS = tuple(range(10)) + (42,)
FEATURES = [f'{sensor}_{stat}' for sensor in ['TP2', 'TP3', 'DV_pressure', 'Oil_temperature', 'Motor_current']
            for stat in ['mean', 'std', 'min', 'max']]
SCORE_IDS = ('seed_raw_mean', 'seed_raw_median', 'seed_ecdf_mean', 'seed_ecdf_median')


def fit_ecdf(training_scores):
    values = np.asarray(training_scores, float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('ECDF training scores must be finite, one-dimensional and nonempty.')
    return np.sort(values)


def ecdf(sorted_training_scores, scores):
    reference, values = np.asarray(sorted_training_scores, float), np.asarray(scores, float)
    if (reference.ndim != 1 or not len(reference) or not np.isfinite(reference).all()
            or np.any(reference[1:] < reference[:-1]) or not np.isfinite(values).all()):
        raise ValueError('ECDF requires sorted finite training scores and finite queries.')
    return np.searchsorted(reference, values, side='right') / (len(reference) + 1.)


def seed_aggregate(raw_scores, sorted_training_scores):
    matrix = np.asarray(raw_scores, float)
    if (matrix.ndim != 2 or matrix.shape[0] != len(SEEDS)
            or len(sorted_training_scores) != len(SEEDS) or not np.isfinite(matrix).all()):
        raise ValueError('Exactly eleven finite seed score vectors are required.')
    calibrated = np.stack([ecdf(reference, row) for reference, row in zip(sorted_training_scores, matrix)])
    return dict(seed_raw_mean=matrix.mean(axis=0), seed_raw_median=np.median(matrix, axis=0),
                seed_ecdf_mean=calibrated.mean(axis=0), seed_ecdf_median=np.median(calibrated, axis=0))


def predict(bundle, frame, score_id):
    """Score a complete history/prefix causally; do not score isolated tail chunks."""
    if score_id not in SCORE_IDS:
        raise ValueError(f'Unknown score id: {score_id}')
    if tuple(bundle['seeds']) != SEEDS or bundle['features'] != FEATURES:
        raise ValueError('The fixed all-11 seed/feature specification has changed.')
    if not len(frame):
        return np.empty(0, float)
    features, rows, _ = running.running_features(frame, bundle['max_bridged_gap_seconds'])
    raw = np.stack([running.smooth(rows, running.record_scores(bundle['models'][seed], features,
                 bundle['features']), bundle['smoothing_minutes']) for seed in SEEDS])
    return seed_aggregate(raw, [bundle['sorted_training_scores'][seed] for seed in SEEDS])[score_id]


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _array_hash(values):
    values = np.ascontiguousarray(values, dtype=np.float64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def _json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def _npz(path, **arrays):
    temporary = path.with_name(path.stem + '.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def verify_manifest(output_dir, state):
    output_dir = Path(output_dir)
    manifest = json.loads((output_dir / 'manifest.json').read_text())
    if manifest['state'] != state:
        raise ValueError('Seed preparation source/input/protocol/settings mismatch; refuse cache reuse.')
    for name, expected in manifest['artifact_hashes'].items():
        if not (output_dir/name).exists() or _hash(output_dir/name) != expected:
            raise ValueError(f'Seed preparation artifact hash mismatch: {name}')
    return manifest


def _model_path(seed):
    return PRIOR / ('selected_bundle.pkl' if seed == 42 else f'seed_stability/seed_{seed}_bundle.pkl')


def _validation_cache(metadata):
    primary = pd.read_csv(PRIOR/'validation_predictions.csv.gz', usecols=['timestamp', 'split', 'anomaly_score'],
                          parse_dates=['timestamp'], float_precision='round_trip')
    expected = metadata['counts']['validation_rows']
    if len(primary) != expected or not primary['split'].eq('validation').all():
        raise ValueError('Primary validation cache row count/split mismatch.')
    scores = {42: primary.anomaly_score.to_numpy(float)}
    for seed in range(10):
        with np.load(PRIOR/f'seed_stability/seed_{seed}_scores.npz', allow_pickle=False) as saved:
            # The archive also has a held-out member; never load it here.
            scores[seed] = np.asarray(saved['validation'], float).copy()
    if any(v.shape != (expected,) or not np.isfinite(v).all() for v in scores.values()):
        raise ValueError('Invalid validation seed score cache.')
    return primary.timestamp, scores


def _state(metadata, validation):
    sources = [Path(__file__).resolve(), *[CODE/name for name in [
        'isolation_forest_running.py', 'isolation_forest_refined.py',
        'isolation_forest_cycles.py', 'fixed_threshold_baseline.py']]]
    inputs = [PROTOCOL, DATA/'preprocessing_metadata.json',
              *(DATA/metadata['data_files'][split] for split in ('train', 'validation')),
              *(_model_path(seed) for seed in SEEDS), PRIOR/'validation_predictions.csv.gz']
    hashes = {str(path): _hash(path) for path in inputs}
    # Hash only the allowed loaded member, not bytes from the mixed-member archive.
    hashes.update({str(PRIOR/f'seed_stability/seed_{seed}_scores.npz')+'#validation':
                   _array_hash(validation[seed]) for seed in range(10)})
    return dict(schema='fixed_seed_ecdf_v1', seeds=list(SEEDS), features=FEATURES,
                max_bridged_gap_seconds=120, smoothing_minutes=2, extra_smoothing=False,
                ecdf='count(training_smoothed_raw<=x)/(n_train+1)', score_ids=list(SCORE_IDS),
                source_hashes={str(path): _hash(path) for path in sources}, input_hashes=hashes,
                runtime=dict(python=platform.python_version(), numpy=np.__version__,
                             pandas=pd.__version__, sklearn=sklearn.__version__))


def _load_models():
    models = {}
    for seed in SEEDS:
        saved = pickle.loads(_model_path(seed).read_bytes())
        model = saved['models']['all']
        required = dict(n_estimators=500, max_samples=256, max_features=1., bootstrap=False, random_state=seed)
        if (saved['kind'] != 'control' or saved['features'] != FEATURES
                or saved['prior_params']['max_bridged_gap_seconds'] != 120
                or saved['prior_params']['window_minutes'] != 2
                or any(model.get_params()[key] != value for key, value in required.items())):
            raise ValueError(f'Existing seed {seed} model does not match the frozen specification.')
        models[seed] = model
    return models


def _load_result(output_dir, state):
    verify_manifest(output_dir, state)
    bundle = pickle.loads((output_dir/'bundle.pkl').read_bytes())
    with np.load(output_dir/'scores.npz', allow_pickle=False) as saved:
        scores = {score_id: {split: saved[f'{score_id}__{split}'].copy() for split in ('train','validation')}
                  for score_id in SCORE_IDS}
    return bundle, scores


def prepare(output_dir: Path = DEFAULT_OUTPUT):
    """Prepare train/validation arrays or reuse a fully hash-verified checkpoint."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((DATA/'preprocessing_metadata.json').read_text())
    cached_timestamps, validation = _validation_cache(metadata)
    state = _state(metadata, validation)
    if (output_dir/'manifest.json').exists():
        return _load_result(output_dir, state)
    state_path = output_dir/'state.json'
    if state_path.exists() and json.loads(state_path.read_text()) != state:
        raise ValueError('Incomplete seed preparation source/input/settings mismatch; refuse resume.')
    _json(state_path, state)
    frames = {split: baseline.read_split(DATA, split, metadata) for split in ('train', 'validation')}
    if not frames['validation'].timestamp.equals(cached_timestamps):
        raise ValueError('Validation seed-cache timestamps differ from unchanged validation readings.')
    models = _load_models()
    features, rows, _ = running.running_features(frames['train'], 120)
    training = {}
    calibration = {}
    checks = []
    fingerprint = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
    for seed in SEEDS:
        path = output_dir/f'seed_{seed}_train.npz'
        receipt_path = output_dir/f'seed_{seed}_checkpoint.json'
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt['state_sha256'] != fingerprint or not path.exists() or receipt['sha256'] != _hash(path):
                raise ValueError(f'Seed {seed} component checkpoint mismatch; refuse resume.')
            with np.load(path, allow_pickle=False) as saved:
                values = saved['train'].copy()
        else:
            print(f'Seed ensemble: scoring training seed {seed} ({len(frames["train"]):,} rows).', flush=True)
            values = running.smooth(rows, running.record_scores(models[seed], features, FEATURES), 2)
            _npz(path, train=values)
            _json(receipt_path, dict(state_sha256=fingerprint, sha256=_hash(path)))
        if values.shape != (len(frames['train']),) or not np.isfinite(values).all():
            raise ValueError(f'Invalid training score checkpoint for seed {seed}.')
        training[seed] = values
        calibration[seed] = fit_ecdf(values)
    bundle = dict(kind='fixed_seed_ensemble', seeds=list(SEEDS), features=FEATURES.copy(),
                  max_bridged_gap_seconds=120, smoothing_minutes=2, extra_smoothing=False,
                  models=models, sorted_training_scores=calibration, score_ids=list(SCORE_IDS),
                  ecdf=state['ecdf'], state_sha256=fingerprint)
    scores = {score_id: {} for score_id in SCORE_IDS}
    for split, raw in [('train', training), ('validation', validation)]:
        combined = seed_aggregate(np.stack([raw[seed] for seed in SEEDS]), [calibration[seed] for seed in SEEDS])
        for score_id, values in combined.items():
            scores[score_id][split] = values
    # Real saved-model prefix audits use validation only, never a held-out parser.
    prefix = frames['validation'].iloc[:512]
    prefix_features, prefix_rows, _ = running.running_features(prefix, 120)
    for seed in SEEDS:
        actual = running.smooth(prefix_rows, running.record_scores(models[seed], prefix_features, FEATURES), 2)
        ok = bool(np.allclose(actual, validation[seed][:len(prefix)], rtol=1e-12, atol=1e-12))
        checks.append(dict(check='cached_validation_prefix', seed=seed, passed=ok,
                           max_abs_error=float(np.max(np.abs(actual-validation[seed][:len(prefix)])))))
        if not ok:
            raise ValueError(f'Seed {seed} validation score cache fails real-model prefix audit.')
    serialized = pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL)
    loaded = pickle.loads(serialized)
    for score_id in SCORE_IDS:
        actual = predict(loaded, prefix, score_id)
        expected = scores[score_id]['validation'][:len(prefix)]
        ok = bool(np.allclose(actual, expected, rtol=1e-12, atol=1e-12))
        checks.append(dict(check='ensemble_reload_prefix', score_id=score_id, passed=ok,
                           max_abs_error=float(np.max(np.abs(actual-expected)))))
        if not ok:
            raise ValueError(f'{score_id} saved ensemble does not reproduce cached validation prefixes.')
    # Re-hash source and allowed inputs before publishing the final receipt.
    _, latest_validation = _validation_cache(metadata)
    if _state(metadata, latest_validation) != state:
        raise ValueError('Source/input changed during seed preparation; refuse final freeze.')
    temporary = output_dir/'bundle.tmp'
    temporary.write_bytes(serialized)
    temporary.replace(output_dir/'bundle.pkl')
    _npz(output_dir/'scores.npz', **{f'{score_id}__{split}': array for score_id, groups in scores.items()
                                  for split, array in groups.items()})
    catalog = []
    for score_id, groups in scores.items():
        for split, values in groups.items():
            catalog.append(dict(score_id=score_id, split=split, rows=len(values), min=float(values.min()),
                                max=float(values.max()), distinct_scores=len(np.unique(values)),
                                array_sha256=_array_hash(values)))
    saturation = []
    for seed in SEEDS:
        unique, counts = np.unique(calibration[seed], return_counts=True)
        saturation.append(dict(seed=seed, training_rows=len(calibration[seed]), training_distinct=len(unique),
            training_duplicate_rows=int(len(calibration[seed])-len(unique)), largest_training_tie=int(counts.max()),
            validation_rows_at_or_above_training_max=int((validation[seed] >= calibration[seed][-1]).sum()),
            validation_rows_below_training_min=int((validation[seed] < calibration[seed][0]).sum()),
            ecdf_upper_bound=len(calibration[seed])/(len(calibration[seed])+1)))
    _json(output_dir/'score_catalog.json', catalog)
    _json(output_dir/'calibration_diagnostics.json', saturation)
    _json(output_dir/'verification.json', checks)
    artifacts = ['bundle.pkl', 'scores.npz', 'score_catalog.json', 'calibration_diagnostics.json', 'verification.json',
                 'state.json', *[f'seed_{seed}_{suffix}' for seed in SEEDS for suffix in ['train.npz','checkpoint.json']]]
    _json(output_dir/'manifest.json', dict(state=state, artifact_hashes={name:_hash(output_dir/name) for name in artifacts},
        fitted_models=0, calibration_split='train', score_calibration_order='smooth each seed, ECDF each seed, aggregate once',
        rows={split:len(frame) for split, frame in frames.items()}, all_checks_passed=all(row['passed'] for row in checks)))
    return _load_result(output_dir, state)


if __name__ == '__main__':
    prepare()

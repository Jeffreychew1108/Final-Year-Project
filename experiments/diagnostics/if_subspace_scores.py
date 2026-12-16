"""Eight fixed train-only IF subspaces and ten causal, train-ECDF fusions.

Only the explicit train/validation input paths below are used by prepare().
Prediction accepts the caller's frame and never reads another split.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import pickle
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'studies/metropt3_if_tuning'
sys.path.insert(0, str(SOURCE))
import isolation_forest_running as running

RESULT = SOURCE / 'results/2026-10-27-precision-stability'
DEFAULT_OUTPUT = RESULT / 'subspace_components'
PROTOCOL_PATH = RESULT / 'protocol.json'
DATA = ROOT.parent / 'outputs/metropt3_preprocessing'
OLD = SOURCE / 'results/2026-10-26-precision/ablation/checkpoints'
STATISTICS = ['mean', 'std', 'min', 'max']
SENSORS = {'P2': ['TP2'], 'P3': ['TP3'], 'D': ['DV_pressure'],
           'T': ['Oil_temperature'], 'C': ['Motor_current'],
           'PP': ['TP2', 'TP3'], 'DC': ['DV_pressure', 'Motor_current'],
           'TC': ['Oil_temperature', 'Motor_current']}
GROUPS = {name: [f'{sensor}_{stat}' for sensor in sensors for stat in STATISTICS]
          for name, sensors in SENSORS.items()}
OLD_IDS = {'E': 'sensor_statistics20_samples256',
           'L': 'pressure_current_levels12_samples256'}
FUSIONS = ['mean(S)', 'median(S)', 'second_largest(S)',
           'median(E,L,mean(S))', 'max(L,min(T,C))', 'max(L,min(T,DC))',
           'max(L,min(TC,PP))', 'max(min(P,C),min(T,C))',
           'max(min(PP,DC),min(T,TC))', 'max(min(E,P),min(TC,C))']
SCORE_IDS = [f'sub_{key}' for key in GROUPS] + ['L_control'] + [f'fusion_{i:02d}' for i in range(1, 11)]
FIT_SETTINGS = dict(n_estimators=500, max_samples=256, max_features=1.,
                    bootstrap=False, random_state=42, n_jobs=-1)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, value: dict) -> None:
    _atomic(path, lambda stream: stream.write((json.dumps(value, indent=2, sort_keys=True) + '\n').encode()))


def _atomic(path: Path, writer) -> None:
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def verify_artifacts(root: Path, expected: dict) -> None:
    for name, digest in expected.items():
        path = Path(root) / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'Subspace artifact hash mismatch: {path}')


def ecdf(training_sorted, values) -> np.ndarray:
    """Frozen train ECDF with right-inclusive ties and finite-sample denominator."""
    train = np.asarray(training_sorted, dtype=float)
    values = np.asarray(values, dtype=float)
    if train.ndim != 1 or not train.size or values.ndim != 1:
        raise ValueError('ECDF requires nonempty 1D training scores and 1D scoring values.')
    if not np.isfinite(train).all() or not np.isfinite(values).all() or np.any(train[1:] < train[:-1]):
        raise ValueError('ECDF requires finite values and sorted finite training scores.')
    return np.searchsorted(train, values, side='right') / (len(train) + 1)


def fuse(q: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The ten predeclared rules, on component ECDF scores before any smoothing."""
    s = np.stack([q[k] for k in ['P2', 'P3', 'D', 'T', 'C']])
    p = np.median(np.stack([q[k] for k in ['P2', 'P3', 'D']]), axis=0)
    mean = s.mean(axis=0)
    result = [mean, np.median(s, axis=0), np.sort(s, axis=0)[-2],
              np.median(np.stack([q['E'], q['L'], mean]), axis=0),
              np.maximum(q['L'], np.minimum(q['T'], q['C'])),
              np.maximum(q['L'], np.minimum(q['T'], q['DC'])),
              np.maximum(q['L'], np.minimum(q['TC'], q['PP'])),
              np.maximum(np.minimum(p, q['C']), np.minimum(q['T'], q['C'])),
              np.maximum(np.minimum(q['PP'], q['DC']), np.minimum(q['T'], q['TC'])),
              np.maximum(np.minimum(q['E'], p), np.minimum(q['TC'], q['C']))]
    return {f'fusion_{i:02d}': values for i, values in enumerate(result, 1)}


def scores_from_raw(bundle: dict, frame: pd.DataFrame, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Calibrate, fuse, then smooth each resulting score exactly once."""
    q = {key: ecdf(bundle['training_raw_sorted'][key], values) for key, values in raw.items()}
    unsmoothed = {f'sub_{key}': q[key] for key in GROUPS}
    unsmoothed.update(L_control=np.asarray(raw['L'], dtype=float))
    unsmoothed.update(fuse(q))
    return {key: running.smooth(frame, values, bundle['smoothing_minutes'])
            for key, values in unsmoothed.items()}


def predict_all(bundle: dict, frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Score all 19 variants from causal prefixes on the provided frame."""
    features, rows, _ = running.running_features(frame, bundle['gap_seconds'])
    raw = {key: running.record_scores(bundle['models'][key], features, names)
           for key, names in bundle['feature_groups'].items()}
    return scores_from_raw(bundle, rows, raw)


def predict(bundle: dict, frame: pd.DataFrame, score_id: str) -> np.ndarray:
    if score_id not in SCORE_IDS:
        raise ValueError(f'Unknown subspace score: {score_id}')
    return predict_all(bundle, frame)[score_id]


def _state() -> dict:
    protocol = json.loads(PROTOCOL_PATH.read_text())
    checks = {'new_fits': 8, 'trees': 500, 'max_samples': 256, 'max_features': 1.,
              'bootstrap': False, 'seed': 42, 'cycle_gap_seconds': 120,
              'smoothing_minutes': 2, 'groups': SENSORS,
              'statistics': STATISTICS, 'fusion_rules': FUSIONS}
    if any(protocol.get(key) != value for key, value in checks.items()):
        raise ValueError('Immutable protocol differs from the implemented subspace experiment.')
    inputs = [DATA / f'metropt3_{split}.csv.gz' for split in ('train', 'validation')]
    inputs += [OLD / key / name for key in OLD_IDS.values() for name in ('bundle.pkl', 'raw_scores.npz')]
    sources = [Path(__file__).resolve(), *sorted(SOURCE.glob('*.py'))]
    return dict(protocol_hash=sha256(PROTOCOL_PATH), protocol_path=str(PROTOCOL_PATH),
                source_hashes={str(path): sha256(path) for path in sources},
                input_hashes={str(path): sha256(path) for path in inputs},
                component_protocol=checks, score_ids=SCORE_IDS,
                calibration='count(training_raw<=raw)/(n_training+1), right ties',
                smoothing='raw component ECDF -> fusion -> one original-segment trailing 2-minute median',
                test_values_read=False)


def _load_nested(path: Path, row_counts: dict) -> dict:
    with np.load(path) as archive:
        result = {score_id: {split: np.array(archive[f'{score_id}__{split}'])
                             for split in ('train', 'validation')} for score_id in SCORE_IDS}
    for score_id, splits in result.items():
        for split, values in splits.items():
            if values.ndim != 1 or len(values) != row_counts[split] or not np.isfinite(values).all():
                raise ValueError(f'Invalid saved subspace score shape or value: {score_id}/{split}')
    return result


def _write_pickle(path: Path, value) -> None:
    _atomic(path, lambda stream: pickle.dump(value, stream, pickle.HIGHEST_PROTOCOL))


def _write_npz(path: Path, values: dict) -> None:
    _atomic(path, lambda stream: np.savez_compressed(stream, **values))


def prepare(output_dir: Path = DEFAULT_OUTPUT) -> tuple[dict, dict]:
    """Fit the fixed eight models on train only, or verify and reuse exact artifacts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    state = _state()
    state_path = output_dir / 'state.json'
    if state_path.exists():
        if json.loads(state_path.read_text()) != state:
            raise ValueError('Subspace source/input/protocol mismatch; refusing reuse or additional fits.')
    else:
        if any(output_dir.iterdir()):
            raise ValueError('Nonempty subspace output has no frozen state; refusing overwrite.')
        _json(state_path, state)
    manifest_path = output_dir / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('state') != state or manifest.get('status') != 'READY':
            raise ValueError('Subspace manifest state/status mismatch.')
        verify_artifacts(output_dir, manifest['artifact_hashes'])
        with (output_dir / 'bundle.pkl').open('rb') as stream:
            bundle = pickle.load(stream)
        return bundle, _load_nested(output_dir / 'scores.npz', manifest['row_counts'])

    frames = {split: pd.read_csv(DATA / f'metropt3_{split}.csv.gz', parse_dates=['timestamp'])
              for split in ('train', 'validation')}
    row_counts = {split: len(frame) for split, frame in frames.items()}
    prepared = {split: running.running_features(frame, 120) for split, frame in frames.items()}
    groups = {key: list(value) for key, value in GROUPS.items()}
    models = {}; raw = {}; saved_training = {}
    for key, old_id in OLD_IDS.items():
        checkpoint = OLD / old_id
        with (checkpoint / 'bundle.pkl').open('rb') as stream:
            old_bundle = pickle.load(stream)
        groups[key] = list(old_bundle['features'])
        models[key] = old_bundle['models']['all']
        with np.load(checkpoint / 'raw_scores.npz') as archive:
            # Deliberately name both permitted members; never enumerate keys.
            raw[key] = {'train': np.array(archive['train']),
                        'validation': np.array(archive['validation'])}
        for split in frames:
            if raw[key][split].shape != (row_counts[split],) or not np.isfinite(raw[key][split]).all():
                raise ValueError(f'Invalid cached raw scores: {key}/{split}')
            prefix = running.running_features(frames[split].iloc[:512].copy(), 120)[0]
            actual = running.record_scores(models[key], prefix, groups[key])
            np.testing.assert_allclose(actual, raw[key][split][:512], rtol=1e-12, atol=1e-12)
        saved_training[key] = np.sort(raw[key]['train'])

    completed = []
    for key, names in GROUPS.items():
        checkpoint = output_dir / 'checkpoints' / key
        checkpoint.mkdir(parents=True, exist_ok=True)
        receipt_path = checkpoint / 'checkpoint.json'
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt['state'] != state or receipt['component'] != key:
                raise ValueError(f'Checkpoint state mismatch: {key}')
            verify_artifacts(checkpoint, receipt['artifact_hashes'])
            with (checkpoint / 'model.pkl').open('rb') as stream:
                models[key] = pickle.load(stream)
            with np.load(checkpoint / 'raw_scores.npz') as archive:
                raw[key] = {'train': np.array(archive['train']),
                            'validation': np.array(archive['validation'])}
        else:
            # Only this line performs production fitting; only train features enter it.
            model = IsolationForest(**FIT_SETTINGS).fit(prepared['train'][0][names].to_numpy(float))
            models[key] = model
            raw[key] = {split: running.record_scores(model, prepared[split][0], names) for split in frames}
            _write_pickle(checkpoint / 'model.pkl', model)
            _write_npz(checkpoint / 'raw_scores.npz', raw[key])
            _json(receipt_path, dict(state=state, component=key, training_rows=row_counts['train'],
                  production_fits=1, artifact_hashes={name: sha256(checkpoint / name)
                  for name in ('model.pkl', 'raw_scores.npz')}))
        for split in frames:
            if raw[key][split].shape != (row_counts[split],) or not np.isfinite(raw[key][split]).all():
                raise ValueError(f'Invalid component raw scores: {key}/{split}')
        saved_training[key] = np.sort(raw[key]['train'])
        completed.append(key)
        _json(output_dir / 'progress.json', dict(completed_fits=len(completed), planned_fits=8,
              components=completed, test_values_read=False))
        print(f'[{len(completed)}/8] {key}: train-only 500-tree component ready', flush=True)

    bundle = dict(kind='sensor_subspace_fusion', models=models, feature_groups=groups,
                  training_raw_sorted=saved_training, fusion_definitions=FUSIONS,
                  aliases={'S': ['P2','P3','D','T','C'], 'P': 'median(P2,P3,D)'},
                  gap_seconds=120, smoothing_minutes=2, forest_settings=FIT_SETTINGS,
                  score_ids=SCORE_IDS, protocol_hash=state['protocol_hash'], state=state,
                  training_rows=row_counts['train'], test_values_read=False)
    scores = {score_id: {} for score_id in SCORE_IDS}
    for split in frames:
        one = scores_from_raw(bundle, prepared[split][1], {key: value[split] for key, value in raw.items()})
        for score_id, values in one.items():
            scores[score_id][split] = values
    _write_pickle(output_dir / 'bundle.pkl', bundle)
    _write_npz(output_dir / 'scores.npz', {f'{key}__{split}': values
               for key, splits in scores.items() for split, values in splits.items()})

    with (output_dir / 'bundle.pkl').open('rb') as stream:
        reloaded = pickle.load(stream)
    verification = {'components': len(completed), 'production_fits': 8,
                    'synthetic_tests_command': 'python3 -m unittest discover -s work -p test_if_subspace_scores.py -v',
                    'real_prefix_sizes': [1, 37, 512], 'prefix_checks': 0,
                    'saved_model_reload': True, 'test_values_read': False}
    for split in frames:
        for stop in verification['real_prefix_sizes']:
            restored = predict_all(reloaded, frames[split].iloc[:stop].copy())
            for score_id in SCORE_IDS:
                np.testing.assert_allclose(restored[score_id], scores[score_id][split][:stop], rtol=1e-12, atol=1e-12)
                verification['prefix_checks'] += 1
    _load_nested(output_dir / 'scores.npz', row_counts)
    _json(output_dir / 'verification.json', verification)
    diagnostics = {}
    for key, splits in raw.items():
        train = saved_training[key]
        diagnostics[key] = {split: dict(unique_raw=int(np.unique(values).size),
            unique_ecdf=int(np.unique(ecdf(train, values)).size),
            above_training_max_fraction=float(np.mean(values > train[-1])),
            below_training_min_fraction=float(np.mean(values < train[0])))
            for split, values in splits.items()}
    _json(output_dir / 'calibration_diagnostics.json', diagnostics)
    if _state() != state:
        raise ValueError('Subspace source/input/protocol changed during preparation; refusing READY.')
    artifact_paths = [path for path in output_dir.rglob('*') if path.is_file() and
                      path.name not in ('manifest.json', 'progress.json') and not path.name.endswith('.tmp')]
    artifacts = {str(path.relative_to(output_dir)): sha256(path) for path in sorted(artifact_paths)}
    manifest = dict(status='READY', state=state, source_hashes=state['source_hashes'],
                    input_hashes=state['input_hashes'], protocol_hash=state['protocol_hash'],
                    row_counts=row_counts, artifact_hashes=artifacts,
                    completed_fits=8, score_ids=SCORE_IDS,
                    created_at=datetime.now().astimezone().isoformat(), test_values_read=False)
    _json(manifest_path, manifest)
    verify_artifacts(output_dir, artifacts)
    print(f'READY: 8/8 fixed train-only forests, 19 score variants; {manifest_path}', flush=True)
    return bundle, scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    prepare(arguments.output_dir)

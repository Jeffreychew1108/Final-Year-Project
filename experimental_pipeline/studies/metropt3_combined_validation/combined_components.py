"""Prepare aligned causal IF and DAE component scores from frozen weights.

Preparation scores training and validation only. All records retain the original
timestamp, split and reference label. Model fitting is performed in prior studies.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
IF_ROOT = ROOT.parent / 'metropt3_if_tuning'
DAE_ROOT = ROOT.parent / 'metropt3_dae_tuning'
DATA = ROOT.parents[2] / 'outputs/metropt3_preprocessing'
IF_PRIOR = IF_ROOT / 'results/2026-10-26-precision/final'
DAE_PRIOR = DAE_ROOT / 'results/2026-10-27'
DAE_MEMBERS = DAE_ROOT / 'results/2026-11-01-stability/member_manifest.json'
DEFAULT_OUTPUT = ROOT / 'results/2026-11-01'
SEEDS = [42, 0, 1]

# Load the IF helpers first, so its internal imports resolve consistently.
sys.path.insert(0, str(IF_ROOT))
import tune_if_precision as if_runner

sys.path.insert(0, str(DAE_ROOT))
import dae_stability_models as dae_members
import dae_selection

spec = importlib.util.spec_from_file_location(
    'combined_original_baseline', DAE_ROOT / 'source/fixed_threshold_baseline.py')
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


def sha256(path):
    return if_runner.baseline.sha256_file(Path(path))


def write_json(path, value):
    if_runner.write_json(path, value)


def load_frames(splits):
    requested = list(splits)
    if not requested or any(split not in ['train', 'validation', 'test'] for split in requested):
        raise ValueError('Provide supported chronological split names.')
    metadata = json.loads((DATA / 'preprocessing_metadata.json').read_text())
    return {split: baseline.read_split(DATA, split, metadata) for split in requested}


@lru_cache(maxsize=3)
def _if_bundle(path, expected):
    if sha256(path) != expected:
        raise ValueError(f'Frozen IF estimator changed: {path}')
    return pickle.loads(Path(path).read_bytes())


def predict_pair(member, frame):
    """Score both components at each current observation without future values."""
    bundle = _if_bundle(member['if_model_path'], member['if_model_sha256'])
    if_scores = np.asarray(if_runner.score_bundle(bundle, frame), dtype=np.float64)
    residuals = dae_members.predict_member(member['dae_member'], frame)
    # Match the archived DAE arithmetic before causal score smoothing.
    raw_mse = np.square(residuals).mean(axis=1, dtype=np.float64)
    dae_scores = dae_selection.smooth(frame, raw_mse, 30)
    if if_scores.shape != (len(frame),) or dae_scores.shape != (len(frame),):
        raise ValueError('Each component must produce one score per input record.')
    if not np.isfinite(if_scores).all() or not np.isfinite(dae_scores).all():
        raise ValueError('Component scores must be finite.')
    return {'IF': if_scores, 'DAE': dae_scores}


def verify_manifest(manifest):
    if manifest.get('test_values_read') is not False:
        raise ValueError('Preparation manifest must record validation-only preparation.')
    for name, expected in manifest['artifact_sha256'].items():
        if not Path(name).is_file() or sha256(name) != expected:
            raise ValueError(f'Component source, input or artifact changed: {name}')


def source_paths():
    return [Path(__file__), IF_ROOT / 'tune_if_precision.py',
            IF_ROOT / 'fixed_threshold_baseline.py', IF_ROOT / 'if_precision_features.py',
            IF_ROOT / 'isolation_forest_running.py', IF_ROOT / 'isolation_forest_refined.py',
            IF_ROOT / 'isolation_forest_cycles.py', DAE_ROOT / 'dae_stability_models.py',
            DAE_ROOT / 'dae_model.py', DAE_ROOT / 'dae_selection.py',
            DAE_ROOT / 'source/denoising_autoencoder.py',
            DAE_ROOT / 'source/fixed_threshold_baseline.py',
            DAE_ROOT / 'results/2026-10-27/protocol.json']


def verify_dae_member(member):
    folder = Path(member['model_path']).parent
    ready = json.loads((folder / 'ready.json').read_text())
    manifest_path = folder / 'manifest.json'
    if ready['manifest_sha256'] != sha256(manifest_path):
        raise ValueError('Archived DAE ready receipt changed.')
    state = json.loads(manifest_path.read_text())
    if state['seed'] != member['seed'] or state['config_id'] != 'a3_n0.1_lr0.001':
        raise ValueError('Unexpected DAE member identity.')
    paths = {}
    for name in ['model.keras', 'history.csv', 'config.json', 'scales.json']:
        path = folder / name
        expected = state['artifact_sha256'][name]
        if sha256(path) != expected:
            raise ValueError(f'Archived DAE artifact changed: {path}')
        paths[str(path.resolve())] = expected
    for path in [manifest_path, folder / 'ready.json']:
        paths[str(path.resolve())] = sha256(path)
    return paths


def prepare(out=DEFAULT_OUTPUT):
    out = Path(out).resolve()
    manifest_path = out / 'component_manifest.json'
    if manifest_path.exists():
        cached = json.loads(manifest_path.read_text())
        verify_manifest(cached)
        return cached
    out.mkdir(parents=True, exist_ok=True)
    old_if = json.loads((IF_PRIOR / 'parameters.json').read_text())
    old_dae = json.loads((DAE_PRIOR / 'selection.json').read_text())['tracks']['refined_baseline']
    signed_members = json.loads(DAE_MEMBERS.read_text())['members']
    metadata = json.loads((DATA / 'preprocessing_metadata.json').read_text())
    inputs = [DATA / metadata['data_files'][split] for split in ['train', 'validation']]
    inputs += [DATA / 'preprocessing_metadata.json', DATA / 'scaler_parameters.json',
               IF_PRIOR / 'parameters.json', DAE_PRIOR / 'selection.json', DAE_MEMBERS]
    artifact_hashes = {str(path.resolve()): sha256(path) for path in [*source_paths(), *inputs]}
    state = dict(seeds=SEEDS, config_ids={'IF': old_if['config_id'], 'DAE': old_dae['config_id']},
                 test_values_read=False, artifact_sha256=artifact_hashes)
    started = out / 'component_preparation_started.json'
    if started.exists() and json.loads(started.read_text()) != state:
        raise ValueError('Component preparation sources or inputs differ from the started run.')
    write_json(started, state)
    frames = load_frames(['train', 'validation'])
    members = {}
    comparisons = []
    primary_if_scores = np.load(IF_PRIOR / 'selected_development_scores.npz')
    artifact_hashes[str((IF_PRIOR / 'selected_development_scores.npz').resolve())] = sha256(IF_PRIOR / 'selected_development_scores.npz')
    for seed in SEEDS:
        if_path = (IF_PRIOR / 'selected_bundle.pkl' if seed == 42 else
                   IF_PRIOR / 'seed_stability' / f'seed_{seed}_bundle.pkl')
        if seed != 42:
            checkpoint = IF_PRIOR / 'seed_stability' / f'seed_{seed}_checkpoint.json'
            expected = json.loads(checkpoint.read_text())[if_path.name]
            if sha256(if_path) != expected:
                raise ValueError(f'Supplementary IF bundle checkpoint changed: seed{seed}')
            artifact_hashes[str(checkpoint.resolve())] = sha256(checkpoint)
        dae_member = dict(signed_members[str(seed)])
        artifact_hashes.update(verify_dae_member(dae_member))
        artifact_hashes[str(if_path.resolve())] = sha256(if_path)
        member = dict(seed=seed, if_model_path=str(if_path.resolve()), if_model_sha256=sha256(if_path),
                      dae_member=dae_member, training_quantiles={'IF': .974, 'DAE': .99},
                      smoothing_minutes={'IF': 2, 'DAE': 30}, if_cycle_gap_seconds=120)
        values = {split: predict_pair(member, frame) for split, frame in frames.items()}
        member['cutoffs'] = ({'IF': float(old_if['threshold']), 'DAE': float(old_dae['threshold'])}
                             if seed == 42 else
                             {name: float(np.quantile(values['train'][name], quantile))
                              for name, quantile in member['training_quantiles'].items()})
        folder = out / 'components' / f'seed_{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        score_path = folder / 'scores.npz'
        temporary = folder / 'scores.npz.partial'
        arrays = {f'{name.lower()}_{split}': values[split][name]
                  for name in ['IF', 'DAE'] for split in frames}
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, **arrays)
        temporary.replace(score_path)
        member['score_path'] = str(score_path.resolve())
        member['score_sha256'] = sha256(score_path)
        artifact_hashes[str(score_path.resolve())] = member['score_sha256']
        if seed == 42:
            for split in frames:
                expected = primary_if_scores[split]
                np.testing.assert_array_equal(values[split]['IF'], expected)
                comparisons.append(dict(seed=seed, split=split, component='IF',
                                        rows=len(expected), max_difference=0., flags_identical=True))
            # Archived raw sensor errors offer an independent train/validation control.
            errors_path = DAE_PRIOR / 'models/a3_n0.1_lr0.001/seed_42/errors.npz'
            with np.load(errors_path) as errors:
                for split in frames:
                    raw = errors[split].mean(axis=1, dtype=np.float64)
                    expected = dae_selection.smooth(frames[split], raw, 30)
                    np.testing.assert_array_equal(values[split]['DAE'], expected)
                    comparisons.append(dict(seed=seed, split=split, component='DAE',
                                            rows=len(expected), max_difference=0., flags_identical=True))
            artifact_hashes[str(errors_path.resolve())] = sha256(errors_path)
            old_prediction_path = DAE_PRIOR / 'evaluation/refined_baseline/validation_predictions.csv.gz'
            exported = pd.read_csv(old_prediction_path, usecols=['timestamp', 'anomaly_score', 'is_anomaly'],
                                   parse_dates=['timestamp'], float_precision='round_trip')
            np.testing.assert_array_equal(exported.timestamp, frames['validation'].timestamp)
            np.testing.assert_array_equal(exported.anomaly_score, values['validation']['DAE'])
            np.testing.assert_array_equal(exported.is_anomaly, values['validation']['DAE'] > member['cutoffs']['DAE'])
            artifact_hashes[str(old_prediction_path.resolve())] = sha256(old_prediction_path)
        prefix = frames['validation'].iloc[:2048]
        prefix_values = predict_pair(member, prefix)
        for name in ['IF', 'DAE']:
            np.testing.assert_allclose(prefix_values[name], values['validation'][name][:len(prefix)], rtol=0, atol=1e-12)
        members[str(seed)] = member
        print(f'COMPONENT_READY seed={seed} IF={member["cutoffs"]["IF"]:.12g} DAE={member["cutoffs"]["DAE"]:.12g}', flush=True)
    primary_if_scores.close()
    for path in [started]:
        artifact_hashes[str(path.resolve())] = sha256(path)
    result = dict(seeds=SEEDS, members=members, primary_seed=42, new_fits=0,
                  groups={'primary': [42], 'repeat_seeds': [0, 1]},
                  splits={split: len(frame) for split, frame in frames.items()},
                  alignment='Each component score available at the original observation timestamp; causal running histories.',
                  score_contract='Higher is more anomalous; strict score > own fixed cutoff. Ratios are not probabilities.',
                  component_verification=comparisons, prefix_checks_passed=True,
                  test_values_read=False, completed_at=datetime.now(timezone.utc).isoformat(),
                  artifact_sha256=artifact_hashes)
    verify_manifest(result)
    write_json(manifest_path, result)
    print('COMPONENT_PREPARATION_COMPLETE seeds42,0,1 train/validation only', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    prepare(parser.parse_args().output_dir)

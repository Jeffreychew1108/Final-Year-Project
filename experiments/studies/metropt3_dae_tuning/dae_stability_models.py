"""Prepare fixed DAE member groups and signed clean reconstruction residuals.

Preparation reads train and validation only. The six new fits reuse the original
DAE training procedure. The saved standardizer, all observations and chronology
are retained. Ensemble selection belongs to the separate experiment runner.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

import dae_model as legacy

ROOT = Path(__file__).resolve().parent
OLD = ROOT / 'results/2026-10-27'
DEFAULT_OUTPUT = ROOT / 'results/2026-11-01-stability'
CONFIG_ID = 'a3_n0.1_lr0.001'
GROUPS = {'primary': [42, 0, 1], 'replicateA': [2, 3, 4], 'replicateB': [5, 6, 7]}
SEEDS = [42, 0, 1, 2, 3, 4, 5, 6, 7]
SCALER_PATH = legacy.DATA_DIR / 'scaler_parameters.json'


def write_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def input_lineage() -> dict:
    inputs = legacy._input_paths()
    sources = [Path(__file__), Path(legacy.__file__), legacy.PROTOCOL_PATH,
               legacy.SOURCE_DIR / 'denoising_autoencoder.py',
               legacy.SOURCE_DIR / 'fixed_threshold_baseline.py']
    return {
        'input_sha256': {name: legacy.sha256_file(path) for name, path in inputs.items()},
        'source_sha256': {str(path.resolve()): legacy.sha256_file(path) for path in sources},
        'environment': legacy._lineage()['environment'],
    }


def read_development() -> dict[str, pd.DataFrame]:
    metadata = json.loads((legacy.DATA_DIR / 'preprocessing_metadata.json').read_text())
    baseline = legacy._original_module().baseline
    return {split: baseline.read_split(legacy.DATA_DIR, split, metadata)
            for split in ['train', 'validation']}


def standardized_inputs(frame: pd.DataFrame) -> np.ndarray:
    return legacy.standardise(frame, json.loads(SCALER_PATH.read_text()))


@lru_cache(maxsize=1)
def _load_model(model_path: str, expected_hash: str):
    path = Path(model_path)
    if legacy.sha256_file(path) != expected_hash:
        raise RuntimeError(f'Saved member model changed: {path}')
    return legacy.keras.models.load_model(path, compile=False)


def predict_member(member: dict, frame: pd.DataFrame) -> np.ndarray:
    """Clean float32 residuals in the seven original sensor positions."""
    values = standardized_inputs(frame)
    model = _load_model(member['model_path'], member['model_sha256'])
    reconstruction = np.asarray(model.predict(values, batch_size=8192, verbose=0), dtype=np.float32)
    if reconstruction.shape != values.shape or not np.isfinite(reconstruction).all():
        raise RuntimeError('Member reconstruction must preserve finite input shape.')
    residuals = np.asarray(values - reconstruction, dtype=np.float32)
    if not np.isfinite(residuals).all():
        raise RuntimeError('Nonfinite signed member residuals.')
    return residuals


def verify_model_folder(folder: Path, seed: int, lineage: dict) -> dict:
    manifest_path = folder / 'manifest.json'
    ready = json.loads((folder / 'ready.json').read_text())
    if ready.get('manifest_sha256') != legacy.sha256_file(manifest_path):
        raise RuntimeError(f'Member ready receipt mismatch: {folder}')
    state = json.loads(manifest_path.read_text())
    if state.get('config_id') != CONFIG_ID or state.get('seed') != seed or not state.get('complete'):
        raise RuntimeError(f'Member identity mismatch: {folder}')
    if state['lineage']['input_sha256'] != lineage['input_sha256']:
        raise RuntimeError(f'Member data/scaler lineage mismatch: {folder}')
    if state['lineage']['environment'] != lineage['environment']:
        raise RuntimeError(f'Member environment mismatch: {folder}')
    for name in ['model.keras', 'history.csv', 'config.json', 'scales.json']:
        if legacy.sha256_file(folder / name) != state['artifact_sha256'][name]:
            raise RuntimeError(f'Member artifact changed: {folder / name}')
    expected = next(config for config in legacy.CONFIGS if config['id'] == CONFIG_ID)
    if state['config'] != expected:
        raise RuntimeError(f'Member hyperparameters differ: {folder}')
    return state


def member_folder(out: Path, seed: int) -> Path:
    if seed == 42:
        return OLD / 'models' / CONFIG_ID / 'seed_42'
    if seed in [0, 1]:
        return OLD / 'refined_control_repeat/models' / CONFIG_ID / f'seed_{seed}'
    return out / 'models' / CONFIG_ID / f'seed_{seed}'


def prepare(out: Path = DEFAULT_OUTPUT) -> dict:
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lineage = input_lineage()
    state_path = out / 'member_preparation_started.json'
    started = {'groups': GROUPS, 'config_id': CONFIG_ID, **lineage, 'test_values_read': False}
    if state_path.exists() and json.loads(state_path.read_text()) != started:
        raise RuntimeError('Preparation source/input/runtime state changed on resume.')
    write_json(state_path, started)
    frames = read_development()
    members = {}
    cache_root = out / 'signed_residuals'
    cache_root.mkdir(exist_ok=True)
    for seed in SEEDS:
        folder = member_folder(out, seed)
        if seed in range(2, 8):
            legacy.prepare_model(CONFIG_ID, out, seed)
        model_state = verify_model_folder(folder, seed, lineage)
        model_path = folder / 'model.keras'
        residual_path = cache_root / f'seed_{seed}.npz'
        receipt_path = cache_root / f'seed_{seed}.json'
        member = {
            'seed': seed, 'config_id': CONFIG_ID,
            'model_path': str(model_path.resolve()),
            'model_sha256': legacy.sha256_file(model_path),
            'model_manifest_path': str((folder / 'manifest.json').resolve()),
            'model_manifest_sha256': legacy.sha256_file(folder / 'manifest.json'),
            'history': model_state['history'],
            'residual_path': str(residual_path.resolve()),
            'reused_existing_model': seed in [42, 0, 1],
        }
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt['lineage'] != lineage or receipt['member'] != member:
                raise RuntimeError(f'Signed residual cache lineage mismatch: seed {seed}')
            if legacy.sha256_file(residual_path) != receipt['residual_sha256']:
                raise RuntimeError(f'Signed residual cache hash mismatch: seed {seed}')
        else:
            arrays = {split: predict_member(member, frame) for split, frame in frames.items()}
            for split, values in arrays.items():
                if values.shape != (len(frames[split]), 7) or values.dtype != np.float32:
                    raise RuntimeError('Residual cache dtype/shape mismatch.')
            temporary = residual_path.with_name(residual_path.name + '.partial')
            with temporary.open('wb') as handle:
                np.savez_compressed(handle, **arrays)
            temporary.replace(residual_path)
            receipt = {
                'member': member, 'lineage': lineage,
                'residual_sha256': legacy.sha256_file(residual_path),
                'splits': {name: list(values.shape) for name, values in arrays.items()},
                'dtype': 'float32', 'sign': 'standardized clean input minus clean reconstruction',
                'noise_at_inference': False, 'test_values_read': False,
            }
            write_json(receipt_path, receipt)
        member['residual_sha256'] = receipt['residual_sha256']
        member['residual_receipt_path'] = str(receipt_path.resolve())
        member['residual_receipt_sha256'] = legacy.sha256_file(receipt_path)
        members[str(seed)] = member
        print(f'SIGNED_RESIDUAL_READY seed={seed} reused={member["reused_existing_model"]}', flush=True)
    if input_lineage() != lineage:
        raise RuntimeError('Preparation lineage changed during member preparation.')
    result = {
        'groups': GROUPS, 'config_id': CONFIG_ID, 'members': members, 'lineage': lineage,
        'training': legacy.TRAINING,
        'training_contract': 'Original 7-16-8-3-8-16-7 DAE; train-fitted scaler; fit first85%; clean final15% monitor; original GaussianNoise.1/Adam.001/MSE/batch512/max50/patience5; restore best clean-monitor weights',
        'inference_contract': 'float32 standardized clean input minus clean reconstruction; noise inactive; all train/validation rows kept',
        'splits': {name: len(frame) for name, frame in frames.items()},
        'fresh_fits': 6, 'reused_models': 3, 'test_values_read': False,
        'completed_at': datetime.now(timezone.utc).isoformat(),
    }
    write_json(out / 'member_manifest.json', result)
    print('MEMBER_PREPARATION_COMPLETE fresh=6 reused=3', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUTPUT)
    prepare(parser.parse_args().out)

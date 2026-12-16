"""Protocol-bound Keras denoising autoencoders; preparation reads train/validation only."""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import sys

os.environ["KERAS_BACKEND"] = "torch"
os.environ["KERAS_TORCH_DEVICE"] = "cpu"
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / "diagnostics/matplotlib_cache"))

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)

import keras
from keras import layers

ROOT = Path(__file__).resolve().parent
PROTOCOL_PATH = ROOT / "results/2026-10-27/protocol.json"
PROTOCOL = json.loads(PROTOCOL_PATH.read_text())
CONFIGS = PROTOCOL["configs"]
TRAINING = dict(PROTOCOL["training"])
SENSORS = PROTOCOL["input_sensors"]
SOURCE_DIR = Path(PROTOCOL["source_dir"])
DATA_DIR = Path(PROTOCOL["data_dir"])
_IMPORTED_CORE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_IMPORTED_PROTOCOL_HASH = hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()
_IMPORTED_SOURCE_HASHES = {name: hashlib.sha256((SOURCE_DIR / name).read_bytes()).hexdigest() for name in ["denoising_autoencoder.py", "fixed_threshold_baseline.py"]}
_INPUT_CACHE = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _values(values) -> np.ndarray:
    values = np.asarray(values, dtype="float32")
    if values.ndim != 2 or values.shape[1] != len(SENSORS) or not len(values) or not np.isfinite(values).all():
        raise ValueError("Inputs must be a non-empty finite array with seven sensor columns.")
    return values


def standardise(frame: pd.DataFrame, scaler: dict) -> np.ndarray:
    if scaler.get("feature_order") != SENSORS or any(sensor not in frame for sensor in SENSORS):
        raise ValueError("Sensor columns or saved scaler order differ from the protocol.")
    mean, scale = np.asarray(scaler["mean"]), np.asarray(scaler["scale"])
    if mean.shape != (7,) or scale.shape != (7,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Saved scaler must contain seven finite means and positive scales.")
    return _values((frame[SENSORS].to_numpy(dtype=float) - mean) / scale)


@lru_cache(maxsize=1)
def _original_module():
    sys.path.insert(0, str(SOURCE_DIR))
    spec = importlib.util.spec_from_file_location("downloaded_original_dae", SOURCE_DIR / "denoising_autoencoder.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_model(config: dict, seed: int) -> keras.Model:
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = keras.Sequential([
        keras.Input((7,)), layers.GaussianNoise(config["noise_std"]),
        *[layers.Dense(units, activation="relu") for units in config["encoder"]],
        layers.Dense(config["bottleneck"]),
        *[layers.Dense(units, activation="relu") for units in reversed(config["encoder"])],
        layers.Dense(7),
    ], name="denoising_autoencoder")
    model.compile(optimizer=keras.optimizers.Adam(config["learning_rate"]), loss="mse")
    return model


def train_model(values, config: dict, seed: int = 42) -> tuple[keras.Model, pd.DataFrame]:
    values = _values(values)
    if config not in CONFIGS:
        raise ValueError("Configuration is outside the immutable protocol.")
    if config["id"] == PROTOCOL["baseline_id"]:
        return _original_module().fit_autoencoder(values, seed)
    cut = int(len(values) * (1 - TRAINING["monitor_fraction"]))
    if not 0 < cut < len(values):
        raise ValueError("Insufficient training rows for the chronological monitor.")
    fitted, monitor = values[:cut], values[cut:]
    model = _build_model(config, seed)
    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=TRAINING["patience"], min_delta=TRAINING["min_delta"],
        restore_best_weights=True,
    )
    history = model.fit(
        fitted, fitted, validation_data=(monitor, monitor), batch_size=TRAINING["batch_size"],
        epochs=TRAINING["max_epochs"], shuffle=True, callbacks=[stop], verbose=0,
    ).history
    table = pd.DataFrame({
        "epoch": np.arange(1, len(history["loss"]) + 1),
        "noisy_input_fit_loss": history["loss"], "clean_monitor_loss": history["val_loss"],
    })
    if not np.isfinite(table.to_numpy()).all():
        raise RuntimeError("Non-finite training history.")
    table["restored"] = table.clean_monitor_loss.eq(table.clean_monitor_loss.min())
    return model, table


def sensor_errors(model: keras.Model, values) -> np.ndarray:
    values = _values(values)
    reconstruction = np.asarray(model.predict(values, batch_size=8192, verbose=0), dtype="float32")
    if reconstruction.shape != values.shape or not np.isfinite(reconstruction).all():
        raise RuntimeError("Reconstruction must preserve shape and be finite.")
    errors = np.square(values - reconstruction)
    if not np.isfinite(errors).all():
        raise RuntimeError("Non-finite squared reconstruction errors.")
    return errors


def _errors(errors) -> np.ndarray:
    errors = np.asarray(errors)
    if errors.ndim != 2 or errors.shape[1] != 7 or not len(errors) or not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("Errors must be a non-empty finite non-negative array with seven columns.")
    return errors


def fit_scales(train_errors) -> np.ndarray:
    errors = _errors(train_errors)
    cut = int(len(errors) * (1 - TRAINING["monitor_fraction"]))
    if not 0 < cut < len(errors):
        raise ValueError("Insufficient rows for monitor-only calibration.")
    return np.maximum(np.quantile(errors[cut:].astype("float64", copy=False), .95, axis=0), 1e-4)


def score_errors(errors, kind: str, scales=None) -> np.ndarray:
    errors = _errors(errors)
    if kind == "mse":
        return errors.mean(axis=1, dtype="float64")
    scales = np.asarray(scales, dtype="float64")
    if scales.shape != (7,) or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Calibrated scoring requires seven finite positive scales.")
    calibrated = errors / scales
    if kind == "scaled_mean":
        return calibrated.mean(axis=1, dtype="float64")
    if kind == "scaled_top2":
        return np.partition(calibrated, -2, axis=1)[:, -2:].mean(axis=1, dtype="float64")
    raise ValueError(f"Unknown error score {kind!r}.")


def _input_paths() -> dict[str, Path]:
    metadata_path = DATA_DIR / "preprocessing_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    # The test filename is deliberately never resolved or parsed here.
    return {
        "train": DATA_DIR / metadata["data_files"]["train"],
        "validation": DATA_DIR / metadata["data_files"]["validation"],
        "scaler": DATA_DIR / "scaler_parameters.json", "metadata": metadata_path,
    }


def _lineage() -> dict:
    paths = _input_paths()
    source_hashes = {name: sha256_file(SOURCE_DIR / name) for name in _IMPORTED_SOURCE_HASHES}
    if sha256_file(Path(__file__)) != _IMPORTED_CORE_HASH or sha256_file(PROTOCOL_PATH) != _IMPORTED_PROTOCOL_HASH or source_hashes != _IMPORTED_SOURCE_HASHES:
        raise RuntimeError("Source/protocol lineage changed since module import; refusing stale executable state.")
    environment = {
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "keras": keras.__version__, "torch": torch.__version__, "backend": keras.backend.backend(),
        "device": "cpu", "intraop_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
    return {
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "model_core_sha256": sha256_file(Path(__file__)),
        "original_source_sha256": source_hashes,
        "input_sha256": {name: sha256_file(path) for name, path in paths.items()},
        "environment": environment,
        "environment_sha256": hashlib.sha256(json.dumps(environment, sort_keys=True).encode()).hexdigest(),
    }


def _load_inputs() -> tuple[dict[str, np.ndarray], dict]:
    global _INPUT_CACHE
    paths = _input_paths()
    signature = tuple((name, str(path), path.stat().st_size, path.stat().st_mtime_ns) for name, path in paths.items())
    if _INPUT_CACHE is not None and _INPUT_CACHE[0] == signature:
        return _INPUT_CACHE[1]
    scaler = json.loads(paths["scaler"].read_text())
    values = {
        split: standardise(pd.read_csv(paths[split], usecols=SENSORS, float_precision="round_trip"), scaler)
        for split in ["train", "validation"]
    }
    if len(values["train"]) != int(scaler["n_samples_seen"]):
        raise RuntimeError("Training row count differs from the frozen scaler.")
    _INPUT_CACHE = (signature, (values, scaler))
    return values, scaler


def _history_metadata(history: pd.DataFrame, rows: int) -> dict:
    required = {"epoch", "noisy_input_fit_loss", "clean_monitor_loss", "restored"}
    if not required.issubset(history) or not len(history):
        raise RuntimeError("Original training history is incomplete.")
    if not np.isfinite(history[["epoch", "noisy_input_fit_loss", "clean_monitor_loss"]].to_numpy()).all():
        raise RuntimeError("Training history contains non-finite values.")
    restored = history.loc[history.clean_monitor_loss.eq(history.clean_monitor_loss.min())].iloc[0]
    cut = int(rows * (1 - TRAINING["monitor_fraction"]))
    return {
        "epochs_run": len(history), "restored_epoch": int(restored.epoch),
        "clean_monitor_loss": float(restored.clean_monitor_loss),
        "fitted_rows": cut, "monitor_rows": rows - cut,
        "monitor_start_index": cut, "monitor_end_index_exclusive": rows,
    }


def _adopt_original(output_dir: Path, values: dict, scaler: dict):
    folder = output_dir / "baseline_original"
    names = ["denoising_autoencoder.keras", "training_history.csv", "denoising_autoencoder_model.json"]
    paths = {name: folder / name for name in names}
    if not all(path.is_file() for path in paths.values()):
        raise RuntimeError("Original baseline is not complete; wait for baseline_original before preparing its seed42 cache.")
    before = {name: sha256_file(path) for name, path in paths.items()}
    params = json.loads(paths["denoising_autoencoder_model.json"].read_text())
    expected = {
        "features": SENSORS, "layers": [16, 8, 3, 8, 16, 7], "gaussian_noise_std": .1,
        "learning_rate": .001, "batch_size": 512, "max_epochs": 50,
        "early_stopping_patience": 5, "random_state": 42, "training_rows": len(values["train"]),
    }
    if any(params.get(key) != value for key, value in expected.items()) or params.get("input_scaling") != {"mean": scaler["mean"], "scale": scaler["scale"]}:
        raise RuntimeError("Completed original baseline does not match the protocol/scaler.")
    model = keras.saving.load_model(paths["denoising_autoencoder.keras"])
    history = pd.read_csv(paths["training_history.csv"], float_precision="round_trip")
    if before != {name: sha256_file(path) for name, path in paths.items()}:
        raise RuntimeError("Original baseline changed while adopting.")
    provenance = {"method": "adopt_original_source_fit", "directory": str(folder.resolve()), "artifact_sha256": before}
    return model, history, provenance, paths["denoising_autoencoder.keras"]


def prepare_model(config_id: str, output_dir, seed: int = 42) -> dict:
    """Prepare a guarded train/validation error cache, or reuse its verified receipt."""
    matches = [config for config in CONFIGS if config["id"] == config_id]
    if len(matches) != 1:
        raise ValueError(f"Unknown protocol configuration {config_id!r}.")
    config = matches[0]
    output_dir = Path(output_dir).resolve()
    folder = output_dir / "models" / config_id / f"seed_{int(seed)}"
    lineage = _lineage()
    manifest_path, ready_path = folder / "manifest.json", folder / "ready.json"
    if manifest_path.is_file():
        cached = json.loads(manifest_path.read_text())
        if cached.get("lineage") != lineage or cached.get("config") != config or cached.get("seed") != int(seed):
            raise RuntimeError(f"Cache lineage mismatch: {folder}")
        if cached.get("complete"):
            if not ready_path.is_file() or json.loads(ready_path.read_text()).get("manifest_sha256") != sha256_file(manifest_path):
                raise RuntimeError(f"Cache artifact ready receipt mismatch: {folder}")
            for name, digest in cached["artifact_sha256"].items():
                if not (folder / name).is_file() or sha256_file(folder / name) != digest:
                    raise RuntimeError(f"Cache artifact mismatch: {folder / name}")
            return cached
    elif any(folder.glob("*")):
        raise RuntimeError(f"Cache lineage manifest missing for a non-empty directory: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    ready_path.unlink(missing_ok=True)
    _write_json(manifest_path, {"config": config, "seed": int(seed), "lineage": lineage, "complete": False})
    values, scaler = _load_inputs()
    print(f"FIT_START config={config_id} seed={seed} utc={datetime.now(timezone.utc).isoformat()}", flush=True)
    if config_id == PROTOCOL["baseline_id"] and int(seed) == 42:
        model, history, provenance, adopted_path = _adopt_original(output_dir, values, scaler)
    else:
        model, history = train_model(values["train"], config, int(seed))
        provenance, adopted_path = {"method": "protocol_keras_fit"}, None
    history_metadata = _history_metadata(history, len(values["train"]))
    errors = {split: sensor_errors(model, array) for split, array in values.items()}
    scales = fit_scales(errors["train"])
    if _lineage() != lineage:
        raise RuntimeError("Source, environment or input lineage changed during fitting; refusing to freeze.")
    model_path = folder / "model.keras"
    if adopted_path is not None:
        shutil.copyfile(adopted_path, folder / "model.partial.keras")
    else:
        model.save(folder / "model.partial.keras")
    (folder / "model.partial.keras").replace(model_path)
    history.to_csv(folder / "history.csv.partial", index=False)
    (folder / "history.csv.partial").replace(folder / "history.csv")
    with (folder / "errors.npz.partial").open("wb") as handle:
        np.savez_compressed(handle, **errors)
    (folder / "errors.npz.partial").replace(folder / "errors.npz")
    _write_json(folder / "scales.json", {"scales": scales.tolist(), "quantile": .95, "floor": 1e-4, "fit_rows": "last15% training monitor"})
    _write_json(folder / "config.json", {"config": config, "seed": int(seed), "training": TRAINING, "history": history_metadata, "provenance": provenance})
    artifacts = ["model.keras", "history.csv", "errors.npz", "scales.json", "config.json"]
    result = {
        "config_id": config_id, "config": config, "seed": int(seed), "cache_dir": str(folder),
        "model_path": str(model_path), "history_path": str(folder / "history.csv"),
        "errors_path": str(folder / "errors.npz"), "scales_path": str(folder / "scales.json"),
        "config_path": str(folder / "config.json"), "manifest_path": str(manifest_path),
        "scales": scales.tolist(), "history": history_metadata, "provenance": provenance,
        "lineage": lineage, "artifact_sha256": {name: sha256_file(folder / name) for name in artifacts},
        "complete": True, "prepared_at": datetime.now(timezone.utc).isoformat(),
        "splits": {name: len(array) for name, array in values.items()}, "test_values_read": False,
    }
    _write_json(manifest_path, result)
    _write_json(ready_path, {"manifest_sha256": sha256_file(manifest_path), "complete": True})
    print(f"READY config={config_id} seed={seed} epochs={history_metadata['epochs_run']} restored={history_metadata['restored_epoch']} manifest={sha256_file(manifest_path)}", flush=True)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/2026-10-27")
    parser.add_argument("--config-id", choices=[config["id"] for config in CONFIGS])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    selected = [args.config_id] if args.config_id else [config["id"] for config in CONFIGS]
    for identifier in selected:
        prepare_model(identifier, args.output_dir, args.seed)
    print(f"EOF_READY prepared={len(selected)} seed={args.seed}", flush=True)

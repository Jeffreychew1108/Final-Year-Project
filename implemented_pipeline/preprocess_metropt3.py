"""Reconstruct IR sections 3.4.2.1–3.4.2.10 without changing raw sensor readings.

Run with Python 3.14.5 (the installed IR environment), pandas, NumPy,
scikit-learn and Matplotlib. The notebook exposes the same steps individually.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ANALOG_SENSORS = ['TP2', 'TP3', 'H1', 'DV_pressure', 'Reservoirs', 'Oil_temperature', 'Motor_current']
CONTEXT_COLUMNS = ['timestamp', 'split', 'segment_id', 'operating_cycle_id', 'COMP', 'reported_failure_reference']
DIGITAL_SENSORS = ['COMP', 'DV_eletric', 'Towers', 'MPG', 'LPS', 'Pressure_switch', 'Oil_level', 'Caudal_impulses']
SENSOR_COLUMNS = ANALOG_SENSORS + DIGITAL_SENSORS
STANDARDISED_COLUMNS = [f'{name}_standardised' for name in ANALOG_SENSORS]
ENGINEERED_FEATURES = [
    'time_difference_seconds', 'segment_id', 'hour', 'day_of_week', 'is_weekend',
    'hour_sin', 'hour_cos', 'day_of_week_sin', 'day_of_week_cos',
    'comp_rising_transition', 'operating_cycle_id', 'digital_state_change', 'operating_state_episode_id',
]
TRAIN_END = pd.Timestamp('2020-04-17 23:59:59')
VALIDATION_START = pd.Timestamp('2020-04-18 00:00:00')
VALIDATION_END = pd.Timestamp('2020-05-31 23:59:59')
TEST_START = pd.Timestamp('2020-06-01 00:00:00')
SPLIT_ORDER = ['train', 'validation', 'test']
FAILURE_WINDOWS = [
    {'Failure': 'Failure 1', 'Start': '2020-04-18 00:00:00', 'End': '2020-04-18 23:59:59'},
    {'Failure': 'Failure 2', 'Start': '2020-05-29 23:30:00', 'End': '2020-05-30 06:00:00'},
    {'Failure': 'Failure 3', 'Start': '2020-06-05 10:00:00', 'End': '2020-06-07 14:30:00'},
    {'Failure': 'Failure 4', 'Start': '2020-07-15 14:30:00', 'End': '2020-07-15 19:00:00'},
]
EXPECTED_IR_COUNTS = {
    'observations': 1516948, 'gaps_over_20_seconds': 351, 'segments': 352,
    'operating_cycles': 17255, 'state_episodes': 78551, 'reference_rows': 29960,
    'train_rows': 562564, 'validation_rows': 294268, 'test_rows': 660116,
    'train_reference_rows': 0, 'validation_reference_rows': 11023, 'test_reference_rows': 18937,
}
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path(os.environ.get('METROPT3_RAW_CSV', str(REPO_ROOT / 'data/MetroPT3(AirCompressor).csv'))).expanduser()


def smooth(row_frame: pd.DataFrame, values: np.ndarray, minutes: int) -> np.ndarray:
    """Median over the trailing `minutes` of the same 20-second segment (as in the refined autoencoder)."""
    values = np.asarray(values, dtype=float)
    if minutes == 0:
        return values
    table = pd.DataFrame({'value': values, 'timestamp': row_frame['timestamp'].to_numpy(),
                          'segment_id': row_frame['segment_id'].to_numpy()})
    rolled = table.groupby('segment_id', sort=False).rolling(f'{minutes}min', on='timestamp')['value'].median()
    return rolled.reset_index(level=0, drop=True).sort_index().to_numpy()


def read_split(data_dir: Path, split: str, metadata: dict) -> pd.DataFrame:
    path = Path(data_dir) / metadata['data_files'][split]
    frame = pd.read_csv(path, usecols=CONTEXT_COLUMNS + ANALOG_SENSORS,
                        parse_dates=['timestamp'], float_precision='round_trip')
    if len(frame) != metadata['counts'][f'{split}_rows'] or not frame['split'].eq(split).all():
        raise ValueError(f'{split} data does not match the saved preprocessing metadata.')
    if not frame.timestamp.is_unique or not frame.timestamp.diff().dropna().gt(pd.Timedelta(0)).all():
        raise ValueError(f'{split} timestamps must be unique and increasing.')
    expected_refs = metadata['counts'][f'{split}_reference_rows']
    if int(frame.reported_failure_reference.sum()) != expected_refs:
        raise ValueError(f'{split} reference counts differ from the IR reconstruction.')
    return frame


def audit_raw(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Inspect data, rejecting unsupported defects instead of silently repairing them."""
    missing_columns = [name for name in ['timestamp', *SENSOR_COLUMNS] if name not in raw]
    if missing_columns:
        raise ValueError(f'Missing required columns: {missing_columns}')
    if raw.empty:
        raise ValueError('The source dataset is empty.')
    missing = raw.isna().sum()
    missing_summary = pd.DataFrame({
        'Variable': raw.columns, 'Missing count': missing.to_numpy(),
        'Missing percentage': missing.to_numpy() / len(raw) * 100,
        'Treatment': ['No treatment required' if count == 0 else 'Review required' for count in missing],
    })
    timestamps = pd.to_datetime(raw['timestamp'], errors='raise')
    numeric = raw[SENSOR_COLUMNS].to_numpy(dtype=float)
    invalid_digital = int((~raw[DIGITAL_SENSORS].isin([0, 1])).sum().sum())
    stats = {
        'missing_values': int(missing.sum()),
        'duplicate_rows': int(raw.drop(columns=['Unnamed: 0'], errors='ignore').duplicated().sum()),
        'duplicate_timestamps': int(timestamps.duplicated().sum()),
        'non_increasing_timestamps': int(timestamps.diff().dt.total_seconds().le(0).sum()),
        'infinite_numeric_values': int(np.isinf(numeric).sum()),
        'invalid_digital_values': invalid_digital,
    }
    quality_summary = pd.DataFrame({
        'Check': list(stats), 'Count': list(stats.values()),
        'Treatment': ['No treatment required' if n == 0 else 'Review required' for n in stats.values()],
    })
    # Unsorted unique timestamps can be sorted losslessly; the current source is already sorted.
    errors = {name: value for name, value in stats.items() if value and name != 'non_increasing_timestamps'}
    if errors:
        raise ValueError(f'Data quality defects require review; no rows were changed: {errors}')
    return missing_summary, quality_summary, stats


def outlier_summary(raw: pd.DataFrame) -> pd.DataFrame:
    """IR IQR assessment over all source rows. It never clips or removes readings."""
    values = raw[ANALOG_SENSORS]
    q1, q3 = values.quantile(.25), values.quantile(.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    counts = ((values < lower) | (values > upper)).sum()
    return pd.DataFrame({
        'Sensor': ANALOG_SENSORS, 'Q1': q1.to_numpy(), 'Q3': q3.to_numpy(),
        'IQR': iqr.to_numpy(), 'Lower boundary': lower.to_numpy(), 'Upper boundary': upper.to_numpy(),
        'Outlier count': counts.to_numpy(), 'Outlier percentage': counts.to_numpy() / len(raw) * 100,
        'Treatment': 'Retained for anomaly detection',
    })


def transform_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop redundant index, segment gaps and add inclusive failure-reference windows."""
    df = raw.drop(columns=['Unnamed: 0'], errors='ignore').copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='raise')
    df = df.sort_values('timestamp', kind='stable').reset_index(drop=True)
    intervals = df['timestamp'].diff().dt.total_seconds()
    starts = intervals.isna() | intervals.le(0) | intervals.gt(20)
    df['time_difference_seconds'] = intervals.fillna(0).astype('float32')
    df['segment_id'] = starts.cumsum().astype('int32')
    reference = pd.Series(False, index=df.index)
    for window in FAILURE_WINDOWS:
        reference |= df['timestamp'].between(window['Start'], window['End'], inclusive='both')
    df['reported_failure_reference'] = reference
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the report's 13 engineered features, including segment-safe IDs."""
    df = df.copy()
    df['hour'] = df['timestamp'].dt.hour.astype('int8')
    df['day_of_week'] = df['timestamp'].dt.dayofweek.astype('int8')
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype('int8')
    for name, period in [('hour', 24), ('day_of_week', 7)]:
        df[f'{name}_sin'] = np.sin(2 * np.pi * df[name] / period).astype('float32')
        df[f'{name}_cos'] = np.cos(2 * np.pi * df[name] / period).astype('float32')
    segment_start = df['segment_id'].ne(df['segment_id'].shift())
    previous_comp = df.groupby('segment_id', sort=False)['COMP'].shift()
    df['comp_rising_transition'] = (df['COMP'].eq(1) & previous_comp.eq(0)).astype('int8')
    cycle_start = segment_start | df['comp_rising_transition'].eq(1)
    df['operating_cycle_id'] = cycle_start.cumsum().astype('int32')
    previous_digital = df.groupby('segment_id', sort=False)[DIGITAL_SENSORS].shift()
    # Each segment starts a new state episode, matching the IR code's NaN comparison.
    changes = df[DIGITAL_SENSORS].ne(previous_digital).any(axis=1)
    df['digital_state_change'] = changes.astype('int8')
    df['operating_state_episode_id'] = changes.cumsum().astype('int32')
    return df


def standardise(df: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler, pd.DataFrame]:
    """Fit exactly the seven analogue channels on training rows only; keep originals."""
    df = df.copy()
    train_mask = df['timestamp'].le(TRAIN_END)
    if not train_mask.any():
        raise ValueError('The training period contains no observations.')
    scaler = StandardScaler().fit(df.loc[train_mask, ANALOG_SENSORS])
    df[STANDARDISED_COLUMNS] = scaler.transform(df[ANALOG_SENSORS]).astype('float32')
    training = df.loc[train_mask, STANDARDISED_COLUMNS].astype('float64')
    summary = pd.DataFrame({
        'Sensor': ANALOG_SENSORS,
        'Training mean after standardisation': training.mean().to_numpy(),
        'Training standard deviation after standardisation': training.std(ddof=0).to_numpy(),
        'Digital sensors changed': False,
    })
    return df, scaler, summary


def normalisation_assessment(df: pd.DataFrame) -> pd.DataFrame:
    """Assess Min-Max on training only, without adding its values to model data."""
    training = df.loc[df['timestamp'].le(TRAIN_END), ANALOG_SENSORS]
    scaled = MinMaxScaler().fit_transform(training)
    return pd.DataFrame({
        'Sensor': ANALOG_SENSORS,
        'Original training minimum': training.min().to_numpy(),
        'Original training maximum': training.max().to_numpy(),
        'Min-Max training minimum': scaled.min(axis=0), 'Min-Max training maximum': scaled.max(axis=0),
        'Selected for modelling': False,
    })


def assign_split(df: pd.DataFrame) -> pd.DataFrame:
    """Assign each observation to the exact chronological boundaries in the IR."""
    df = df.copy()
    conditions = [df.timestamp.le(TRAIN_END),
                  df.timestamp.between(VALIDATION_START, VALIDATION_END, inclusive='both'),
                  df.timestamp.ge(TEST_START)]
    df['split'] = np.select(conditions, SPLIT_ORDER, default='unassigned')
    if df['split'].eq('unassigned').any():
        raise ValueError('Some observations were not assigned to a temporal split.')
    return df


def temporal_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (df.groupby('split', observed=False).agg(
        Observations=('timestamp', 'size'), Start=('timestamp', 'min'), End=('timestamp', 'max'),
        Reported_failure_reference=('reported_failure_reference', 'sum'),
    ).reindex(SPLIT_ORDER).reset_index())
    summary['Percentage'] = (summary['Observations'] / len(df) * 100).round(4)
    return summary


def write_dataframe(df: pd.DataFrame, path: Path) -> None:
    """Write atomically, using gzip for large data files and full float precision."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    compression = {'method': 'gzip', 'compresslevel': 6, 'mtime': 0} if path.name.endswith('.gz') else None
    df.to_csv(temp, index=False, compression=compression, date_format='%Y-%m-%d %H:%M:%S', chunksize=100000)
    temp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_data_manifest(paths: dict[str, Path], output: Path) -> None:
    """Record exported data hashes so downstream scoring can verify its inputs."""
    lines = [f'{sha256_file(path)}  {Path(path).name}' for path in sorted(paths.values())]
    (Path(output) / 'checksums.sha256').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def plot_outliers(raw: pd.DataFrame, output: Path) -> Path:
    """Use the report's reproducible 200,000-row sample for visualisation only."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    sample = raw[ANALOG_SENSORS].sample(n=min(200000, len(raw)), random_state=42)
    fig, axes = plt.subplots(2, 4, figsize=(15, 8), layout='constrained')
    for ax, sensor in zip(axes.flat, ANALOG_SENSORS):
        ax.boxplot(sample[sensor].to_numpy(), patch_artist=True, showfliers=True,
                   boxprops={'facecolor': '#bdd7ee'}, flierprops={'markersize': 1.5, 'alpha': .2})
        ax.set_title(sensor)
        ax.set_xticks([])
        unit = '°C' if sensor == 'Oil_temperature' else ('A' if sensor == 'Motor_current' else 'bar')
        ax.set_ylabel(unit)
        ax.grid(axis='y', alpha=.2)
    axes.flat[-1].axis('off')
    axes.flat[-1].text(.05, .85, 'Visualisation sample: 200,000 rows\nRandom seed: 42\n\nAll source rows are retained.\nIQR outlier counts use the full dataset.',
                      va='top', fontsize=11, transform=axes.flat[-1].transAxes)
    fig.suptitle('MetroPT-3 analogue sensor distributions', fontsize=16)
    path = Path(output) / 'outlier_boxplots.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def export_outputs(raw: pd.DataFrame, df: pd.DataFrame, scaler: StandardScaler,
                   summaries: dict[str, pd.DataFrame], source: Path, output: Path,
                   source_hash: str) -> tuple[dict[str, Path], dict]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = {'full': output / 'metropt3_preprocessed.csv.gz'}
    paths.update({name: output / f'metropt3_{name}.csv.gz' for name in SPLIT_ORDER})
    for name, path in paths.items():
        part = df if name == 'full' else df.loc[df['split'].eq(name)]
        print(f'Exporting {name}: {len(part):,} rows -> {path.name}', flush=True)
        write_dataframe(part, path)
    for name, table in summaries.items():
        write_dataframe(table, output / f'{name}.csv')
    write_dataframe(pd.DataFrame(FAILURE_WINDOWS), output / 'reported_failure_windows.csv')
    scaler_path = output / 'standard_scaler.pkl'
    with scaler_path.open('wb') as f:
        pickle.dump(scaler, f, protocol=pickle.HIGHEST_PROTOCOL)
    scaler_parameters = {
        'feature_order': ANALOG_SENSORS,
        'standardised_columns': STANDARDISED_COLUMNS,
        'n_samples_seen': int(scaler.n_samples_seen_),
        'mean': scaler.mean_.tolist(), 'variance': scaler.var_.tolist(), 'scale': scaler.scale_.tolist(),
        'parameters_by_sensor': {name: {'mean': float(mean), 'variance': float(var), 'scale': float(scale)}
                                 for name, mean, var, scale in zip(ANALOG_SENSORS, scaler.mean_, scaler.var_, scaler.scale_)},
    }
    (output / 'scaler_parameters.json').write_text(json.dumps(scaler_parameters, indent=2), encoding='utf-8')
    cross_split = df.groupby('operating_cycle_id')['split'].nunique()
    cross_split_ids = [int(x) for x in cross_split[cross_split.gt(1)].index]
    counts = {
        'observations': len(df), 'gaps_over_20_seconds': int(df.time_difference_seconds.gt(20).sum()),
        'segments': int(df.segment_id.nunique()), 'operating_cycles': int(df.operating_cycle_id.nunique()),
        'state_episodes': int(df.operating_state_episode_id.nunique()),
        'reference_rows': int(df.reported_failure_reference.sum()),
    }
    for name in SPLIT_ORDER:
        mask = df['split'].eq(name)
        counts[f'{name}_rows'] = int(mask.sum())
        counts[f'{name}_reference_rows'] = int(df.loc[mask, 'reported_failure_reference'].sum())
    metadata = {
        'generated_at': datetime.now().astimezone().isoformat(),
        'specification': 'Investigation report, sections 3.4.2.1–3.4.2.10',
        'source_path': str(Path(source).resolve()), 'source_sha256': source_hash,
        'source_observations': len(raw), 'final_observations': len(df),
        'source_columns': len(raw.columns), 'final_columns': len(df.columns),
        'removed_columns': ['Unnamed: 0'] if 'Unnamed: 0' in raw else [],
        'counts': counts, 'expected_ir_counts': EXPECTED_IR_COUNTS,
        'analog_sensors': ANALOG_SENSORS, 'digital_sensors': DIGITAL_SENSORS,
        'engineered_features': ENGINEERED_FEATURES, 'standardised_features': STANDARDISED_COLUMNS,
        'dtypes': {name: str(dtype) for name, dtype in df.dtypes.items()},
        'split_boundaries': {'train_end': str(TRAIN_END), 'validation_start': str(VALIDATION_START),
                             'validation_end': str(VALIDATION_END), 'test_start': str(TEST_START)},
        'segment_gap_seconds': 20, 'cycle_definition': 'Segment start or within-segment COMP 0-to-1 transition',
        'failure_windows': FAILURE_WINDOWS, 'reference_label_is_complete_ground_truth': False,
        'outlier_treatment': 'All finite sensor readings retained; IQR assessment only',
        'normalisation_decision': 'Min-Max assessed on training only; not selected',
        'scaler_fitted_on': 'Training observations only', 'float32_columns': [name for name, dtype in df.dtypes.items() if str(dtype) == 'float32'],
        'cycles_crossing_split_boundaries': cross_split_ids,
        'cycle_aggregation_guidance': 'Do not aggregate a cycle across train/validation/test. Identify incomplete cycles before later modelling.',
        'excluded_model_inputs': ['timestamp', 'segment_id', 'operating_cycle_id', 'operating_state_episode_id', 'reported_failure_reference', 'split'],
        'versions': {'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__, 'scikit_learn': sklearn.__version__},
        'data_files': {name: path.name for name, path in paths.items()},
    }
    (output / 'preprocessing_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    write_data_manifest(paths, output)
    return paths, metadata


def validate_exports(raw: pd.DataFrame, df: pd.DataFrame, scaler: StandardScaler,
                     paths: dict[str, Path], metadata: dict, output: Path,
                     source: Path, source_hash: str) -> pd.DataFrame:
    """Read every exported row and compare all columns, plus scaler and IR counts."""
    checks = []
    def record(name, passed, detail):
        checks.append({'Check': name, 'Passed': bool(passed), 'Detail': str(detail)})

    sorted_raw = raw.sort_values('timestamp', kind='stable').reset_index(drop=True)
    record('Row count preserved', len(df) == len(raw), len(df))
    record('Original sensor values preserved', np.array_equal(sorted_raw[SENSOR_COLUMNS].to_numpy(), df[SENSOR_COLUMNS].to_numpy()), 'All 15 channels, all rows')
    record('No missing values in prepared data', not df.isna().any().any(), int(df.isna().sum().sum()))
    record('Unique strictly increasing timestamps', df.timestamp.is_unique and df.timestamp.diff().dropna().gt(pd.Timedelta(0)).all(), 'All rows checked')
    record('Digital states remain binary', df[DIGITAL_SENSORS].isin([0, 1]).all().all(), '8 channels')
    record('Cycle IDs never bridge gaps', df.groupby('operating_cycle_id')['segment_id'].nunique().eq(1).all(), 'Every cycle belongs to one segment')
    record('State episodes never bridge gaps', df.groupby('operating_state_episode_id')['segment_id'].nunique().eq(1).all(), 'Every episode belongs to one segment')
    record('Exactly seven standardised model inputs', len(STANDARDISED_COLUMNS) == 7, ', '.join(STANDARDISED_COLUMNS))
    train = df.loc[df['split'].eq('train')]
    record('Scaler fitted on train rows only', int(scaler.n_samples_seen_) == len(train) and np.allclose(scaler.mean_, train[ANALOG_SENSORS].mean().to_numpy(), rtol=0, atol=1e-12), scaler.n_samples_seen_)
    record('Training standardised mean is zero', np.allclose(train[STANDARDISED_COLUMNS].astype(float).mean(), 0, atol=1e-6), 'Tolerance 1e-6')
    record('Training standardised population std is one', np.allclose(train[STANDARDISED_COLUMNS].astype(float).std(ddof=0), 1, atol=1e-6), 'Tolerance 1e-6')
    total = sum(int(df['split'].eq(name).sum()) for name in SPLIT_ORDER)
    record('Temporal splits cover all rows', total == len(df), total)
    for key, expected in EXPECTED_IR_COUNTS.items():
        actual = metadata['counts'][key]
        record(f'IR count: {key}', actual == expected, f'Actual={actual}; expected={expected}')
    for name, path in paths.items():
        expected = df if name == 'full' else df.loc[df['split'].eq(name)]
        offset = 0
        match = True
        for chunk in pd.read_csv(path, parse_dates=['timestamp'], chunksize=100000, float_precision='round_trip'):
            wanted = expected.iloc[offset:offset + len(chunk)]
            if len(wanted) != len(chunk) or list(chunk.columns) != list(expected.columns):
                match = False
                break
            for column in expected.columns:
                actual_values = chunk[column].to_numpy()
                if pd.api.types.is_numeric_dtype(expected[column].dtype):
                    actual_values = actual_values.astype(expected[column].dtype)
                if not np.array_equal(actual_values, wanted[column].to_numpy()):
                    match = False
                    print(f'Round-trip mismatch: {name}/{column}', flush=True)
                    break
            if not match:
                break
            offset += len(chunk)
        record(f'Saved {name} CSV round trip', match and offset == len(expected), f'{offset:,} rows, all {len(df.columns)} columns')
        print(f'Verified {name} CSV: {offset:,} rows', flush=True)
    with (Path(output) / 'standard_scaler.pkl').open('rb') as f:
        reloaded = pickle.load(f)
    transformed = reloaded.transform(df[ANALOG_SENSORS]).astype('float32')
    record('Reloaded scaler reproduces all scores', np.array_equal(transformed, df[STANDARDISED_COLUMNS].to_numpy()), 'All rows, seven columns')
    record('Original source file unchanged', sha256_file(source) == source_hash, source_hash)
    results = pd.DataFrame(checks)
    write_dataframe(results, Path(output) / 'final_validation_summary.csv')
    if not results['Passed'].all():
        failed = results.loc[~results.Passed, 'Check'].tolist()
        raise AssertionError(f'Preprocessing verification failed: {failed}')
    return results


def run_pipeline(source: Path, output: Path) -> dict:
    """Rebuild, export and verify the supplied dataset end to end."""
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(output / '.matplotlib_cache'))
    original_hash = sha256_file(source)
    raw = pd.read_csv(source, parse_dates=['timestamp'])
    missing, quality, stats = audit_raw(raw)
    outliers = outlier_summary(raw)
    df = add_features(transform_data(raw))
    df, scaler, scaling = standardise(df)
    minmax = normalisation_assessment(df)
    df = assign_split(df)
    feature_summary = pd.DataFrame({'Feature': ENGINEERED_FEATURES,
                                    'Data type': [str(df[name].dtype) for name in ENGINEERED_FEATURES],
                                    'Unique values': [df[name].nunique() for name in ENGINEERED_FEATURES]})
    transformation = pd.DataFrame({'Check': ['Source rows', 'Prepared rows', 'Continuous segments', 'Gaps over 20 seconds', 'Reported failure-reference rows'],
                                    'Result': [len(raw), len(df), df.segment_id.nunique(), df.time_difference_seconds.gt(20).sum(), df.reported_failure_reference.sum()]})
    summaries = {'missing_value_summary': missing, 'quality_treatment_summary': quality,
                 'outlier_summary': outliers, 'feature_summary': feature_summary,
                 'standardisation_summary': scaling, 'normalisation_assessment': minmax,
                 'transformation_summary': transformation, 'temporal_split_summary': temporal_summary(df)}
    plot_outliers(raw, output)
    paths, metadata = export_outputs(raw, df, scaler, summaries, source, output, original_hash)
    checks = validate_exports(raw, df, scaler, paths, metadata, output, source, original_hash)
    print(f'All {len(checks)} preprocessing checks passed.', flush=True)
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output-dir', type=Path, default=REPO_ROOT / 'data/processed')
    args = parser.parse_args()
    run_pipeline(args.source, args.output_dir)

"""Evaluate the frozen DAE using its validation calibration arithmetic.

NumPy returned float32 calibration arrays during selection. Restoring the JSON
list with a default float64 dtype changes score ties. This adapter explicitly
restores float32, with the archived evaluation retained in its original folder.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

import tune_dae_max as runner


def evaluate(source):
    source = source.resolve()
    output = source / 'evaluation_float32'
    if (output / 'repair_receipt.json').exists():
        raise FileExistsError('The corrected evaluation is already complete.')
    runner.verify_frozen(json.loads((source / 'freeze.json').read_text()))
    output.mkdir(exist_ok=True)
    for name in ['selection.json', 'freeze.json']:
        shutil.copyfile(source / name, output / name)
    original_files = [source / name for name in [
        'decision.json', 'before_test.json', 'test_metrics.csv',
        'test_events.csv', 'test_predictions.csv.gz'] if (source / name).exists()]
    runner.write_json(output / 'repair_started.json', dict(
        reason='Restore float32 calibration arithmetic used by frozen validation selection',
        source_sha256=runner.sha256(Path(__file__)),
        original_evaluation_sha256={str(p): runner.sha256(p) for p in original_files},
        selection_sha256=runner.sha256(source / 'selection.json'),
        freeze_sha256=runner.sha256(source / 'freeze.json')))

    original_score = runner.residual_score

    def restored_dtype(errors, scales, kind):
        return original_score(errors, np.asarray(scales, dtype=np.float32), kind)

    runner.residual_score = restored_dtype
    try:
        runner.evaluate(output)
    finally:
        runner.residual_score = original_score

    unchanged_flags = None
    if (source / 'test_predictions.csv.gz').exists():
        original = pd.read_csv(source / 'test_predictions.csv.gz',
                               usecols=['timestamp', 'is_anomaly'])
        repaired = pd.read_csv(output / 'test_predictions.csv.gz',
                               usecols=['timestamp', 'is_anomaly'])
        pd.testing.assert_frame_equal(original, repaired)
        old_metrics = pd.read_csv(source / 'test_metrics.csv', float_precision='round_trip')
        new_metrics = pd.read_csv(output / 'test_metrics.csv', float_precision='round_trip')
        for column in ['seed', 'tp', 'fp', 'fn', 'tn', 'precision', 'recall', 'f1',
                       'window_tp_0', 'window_tp_1', 'timely_0', 'timely_1',
                       'total_episodes', 'pure_outside_episodes', 'all_preserved']:
            pd.testing.assert_series_equal(old_metrics[column], new_metrics[column])
        unchanged_flags = True

    receipt = dict(
        selection_sha256=runner.sha256(source / 'selection.json'),
        freeze_sha256=runner.sha256(source / 'freeze.json'),
        source_sha256=runner.sha256(Path(__file__)),
        original_flags_and_counts_unchanged=unchanged_flags,
        artifact_sha256={str(p): runner.sha256(p) for p in output.iterdir() if p.is_file()})
    runner.write_json(output / 'repair_receipt.json', receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=runner.nets.DEFAULT / 'final')
    evaluate(parser.parse_args().out)

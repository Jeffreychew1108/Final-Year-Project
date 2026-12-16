"""Score a reading against the retained seven-sensor statistical baseline."""
import numpy as np
import pandas as pd

from implemented_pipeline.preprocess_metropt3 import CONTEXT_COLUMNS


def score_frame(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    features = params['features']
    missing = [name for name in features if name not in frame]
    if missing:
        raise ValueError(f'Missing model inputs: {missing}')
    values = frame[features].to_numpy(dtype=float)
    scale = np.asarray(params['scale'], dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Scoring requires finite readings and positive scales.')
    deviations = np.abs((values - np.asarray(params['mean'], dtype=float)) / scale)
    result = frame[[name for name in CONTEXT_COLUMNS if name in frame]].copy().reset_index(drop=True)
    result['anomaly_score'] = deviations.max(axis=1)
    result['is_anomaly'] = result['anomaly_score'].gt(float(params['k']))
    result['violating_sensor_count'] = (deviations > float(params['k'])).sum(axis=1).astype('int8')
    result['top_sensor'] = np.asarray(features)[deviations.argmax(axis=1)]
    return result

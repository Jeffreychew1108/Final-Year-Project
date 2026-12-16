"""Score the retained autoencoder with its training scaler and 30-minute median."""
import numpy as np

from implemented_pipeline.preprocess_metropt3 import smooth


def score(frame, model, scaler):
    """Return smoothed scores and each sensor's squared reconstruction error."""
    values = frame[scaler["feature_order"]].to_numpy()
    values = ((values - scaler["mean"]) / scaler["scale"]).astype("float32")
    predictions = model.predict(values, batch_size=8192, verbose=0)
    errors = np.square(values - predictions)
    scores = smooth(frame, errors.mean(axis=1, dtype=np.float64), 30)
    return scores, errors

"""Score a chronological split with the selected compressor anomaly detectors."""
import numpy as np
import pandas as pd

from implemented_pipeline import denoising_autoencoder, fixed_threshold, isolation_forest


def score_split(frame, forest, dae, settings, scaler, fixed_params):
    """Return per-reading detector decisions and per-sensor reconstruction errors."""
    cutoffs = settings["cutoffs"]
    if_score = isolation_forest.score(frame, forest, settings)
    dae_score, errors = denoising_autoencoder.score(frame, dae, scaler)
    combined = np.minimum(if_score / cutoffs["IF"], dae_score / (1.02 * cutoffs["DAE"]))
    scores = {"fixed": fixed_threshold.score_frame(frame, fixed_params)}
    for key, vector, limit in [("if", if_score, cutoffs["IF"]), ("dae", dae_score, cutoffs["DAE"]),
                               ("combined", combined, 1)]:
        scores[key] = pd.DataFrame({"anomaly_score": vector, "is_anomaly": vector > limit})
    return scores, errors

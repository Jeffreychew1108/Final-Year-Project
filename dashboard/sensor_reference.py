"""Build the dashboard's February–March sensor averages by intake-valve state."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

if __package__:
    from .dashboard_data import DEFAULT_DB, SENSORS, WORKSPACE
else:
    from dashboard_data import DEFAULT_DB, SENSORS, WORKSPACE


def sensor_reference(training_file):
    readings = pd.read_csv(training_file, usecols=["timestamp", "COMP", *SENSORS],
                           parse_dates=["timestamp"])
    history = readings.loc[readings.timestamp.between("2020-02-01", "2020-04-01", inclusive="left")]
    averages = history.groupby("COMP")[SENSORS].mean()
    if set(averages.index) != {0, 1} or averages.isna().any().any():
        raise ValueError("Expected February–March sensor data for both COMP states.")
    return {
        "reference_start": str(history.timestamp.min()),
        "reference_end": str(history.timestamp.max()),
        "sensor_average": {str(int(state)): row.to_dict() for state, row in averages.iterrows()},
    }


def main():
    source = WORKSPACE / "outputs/metropt3_preprocessing/metropt3_train.csv.gz"
    target = DEFAULT_DB.with_name("engineering_reference.json")
    payload = json.dumps(sensor_reference(source), allow_nan=False, indent=2)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=target.parent, delete=False) as tmp:
        tmp.write(payload + "\n")
    Path(tmp.name).replace(target)


if __name__ == "__main__":
    main()

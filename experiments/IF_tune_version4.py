"""IF version 4: compare running-cycle configurations.

The code for this version is in studies/metropt3_if_tuning/tune_isolation_forest.py. This file runs that script
so every version can be started from the same folder.
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "studies/metropt3_if_tuning/tune_isolation_forest.py"), run_name="__main__")

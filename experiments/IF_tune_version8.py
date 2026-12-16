"""IF version 8: compare sampling and fitting choices.

The code for this version is in studies/metropt3_if_tuning/tune_if_precision_followup.py. This file runs that script
so every version can be started from the same folder.
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "studies/metropt3_if_tuning/tune_if_precision_followup.py"), run_name="__main__")

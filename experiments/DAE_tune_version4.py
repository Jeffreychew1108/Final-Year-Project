"""DAE version 4: extend the architecture and scoring search.

The code for this version is in studies/metropt3_dae_tuning/tune_dae_max.py. This file runs that script
so every version can be started from the same folder.
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "studies/metropt3_dae_tuning/tune_dae_max.py"), run_name="__main__")

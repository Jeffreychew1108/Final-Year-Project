"""DAE version 5: compare fixed seed groups.

The code for this version is in studies/metropt3_dae_tuning/tune_dae_stability.py. This file runs that script
so every version can be started from the same folder.
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "studies/metropt3_dae_tuning/tune_dae_stability.py"), run_name="__main__")

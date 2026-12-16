"""IF version 6: compare sensor feature subsets.

The code for this version is in ../src/training/run_if_precision_ablation.py. This file runs that script
so every version can be started from the same folder.
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "../src/training/run_if_precision_ablation.py"), run_name="__main__")

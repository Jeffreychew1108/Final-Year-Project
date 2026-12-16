"""DAE version 1: train the reconstruction model.

The code for this version is in ../src/training/denoising_autoencoder.py. This file runs that script
so every version can be started from the same folder.
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "../src/training/denoising_autoencoder.py"), run_name="__main__")

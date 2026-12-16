"""Re-export the denoising autoencoder training code from src/training."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from src.training import denoising_autoencoder as _source

globals().update({name: value for name, value in vars(_source).items() if not name.startswith("__")})

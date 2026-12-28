"""Mistral Small 24B as a reader, trained on all eight chips of a Kaggle TPU."""
import importlib.util, subprocess, sys

missing = [p for p in ("optax", "transformers", "safetensors", "huggingface_hub", "pyarrow", "torch") if importlib.util.find_spec(p) is None]
if missing: subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
import reader_jax

reader_jax.main()

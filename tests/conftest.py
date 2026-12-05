# XGBoost before PyTorch, and PyTorch on one thread, as in run_experiments.py:
# otherwise XGBoost crashes or hangs on macOS (src/regabl/__init__.py).
import regabl  # noqa: F401  (before torch)
import torch

torch.set_num_threads(1)

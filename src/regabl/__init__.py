"""Ablation of the regularizers of an MLP on tabular data (ML 2026 project).

On macOS XGBoost and PyTorch use two different OpenMP libraries: if PyTorch is
loaded first, XGBoost crashes with a segmentation fault (torch 2.15.0, xgboost
3.4.1; docs/search.md, section 8). Importing regabl therefore loads XGBoost first;
xgb.py refuses to start if PyTorch was loaded before it. With PyTorch on more than one
thread the process can also hang: XGBoost trains only with torch.set_num_threads(1).
"""
try:
    import xgboost  # noqa: F401  (before torch: see above)
except (ImportError, ValueError):  # ValueError: XGBoostError, e.g. no libomp on macOS
    pass  # the rest of the package works without XGBoost; xgb.py raises the error

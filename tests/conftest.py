# XGBoost before PyTorch, and PyTorch on one thread, as in run_experiments.py:
# otherwise XGBoost crashes or hangs on macOS (src/regabl/__init__.py).
import regabl  # noqa: F401  (before torch)
import torch

torch.set_num_threads(1)

import types  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def fake(tmp_path_factory):
    """Fake results of the whole design (tests/fake_results.py) and their analysis."""
    import fake_results
    from regabl import analysis

    root = tmp_path_factory.mktemp("fake_results")
    built = fake_results.build(root)
    return types.SimpleNamespace(root=root, built=built, tables=analysis.analyze(root))

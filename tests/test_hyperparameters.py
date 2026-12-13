from pathlib import Path

import yaml

from regabl.hyperparameters import describe

PATH = Path(__file__).resolve().parents[1] / "hyperparameters-setting.yaml"


def test_file_matches_the_code():
    # if this fails: python scripts/write_hyperparameters.py
    assert yaml.safe_load(PATH.read_text(encoding="utf-8")) == describe()


def test_file_states_the_design():
    """Values written by hand from the design (README.md, section 5), not taken from the
    code."""
    content = yaml.safe_load(PATH.read_text(encoding="utf-8"))
    assert content["network"]["hidden_layers"] == "grid: layers"
    assert content["grid"]["layers"] == [6, 2]
    assert content["grid"]["momentum"] == [0.9] and content["grid"]["units"] == [256]
    assert "dataset_grids" not in content
    assert content["network"]["dropout_after_hidden_layers"] == {2: [1], 6: [2, 4]}
    assert content["training"]["epochs"] == 105 and content["training"]["batch_size"] == 128
    configurations = content["configurations"]
    assert len(configurations) == 20
    assert {name: configurations[name]["combinations"] for name in ("B0", "B1", "CT", "CT-L2")} \
        == {"B0": 6, "B1": 24, "CT": 72, "CT-L2": 24}
    assert configurations["B0"]["search_runs_from"] == "B1"
    regularizers = content["regularizers"]
    assert "[15, 45, 105]" in regularizers["SE"] and "probabilities" in regularizers["SE"]
    assert "[15, 45]" in regularizers["SE+SWA"]
    assert "(i + 1) mod 5" in content["model_selection"]["split"]
    boosting = content["xgboost"]
    assert boosting["grid"] == {"learning_rate": [0.03, 0.1, 0.3], "max_depth": [3, 6, 10],
                                "n_estimators": [100, 300]}
    assert boosting["combinations"] == 18
    assert boosting["model_selection"]["search_seed"] == 100
    assert boosting["model_assessment"]["seeds"] == [0]

import math

import numpy as np
import pytest

from regabl import analysis as an
from regabl import experiments as exp
from regabl import results as res
from regabl.data import DATASETS

FOLD_SHIFT = [0.0, 0.5, -0.5, 1.0, -1.0]  # shared by all configs, as a real split is
GOOD = {"lr": 0.03, "momentum": 0.9, "units": 64}


def effect(dataset, config):
    table = {("mfeat-factors", "B0+SWA"): -30.0, ("cnae-9", "B0+SWA"): -30.0,
             ("cnae-9", "B0+MU"): 6.0, ("cnae-9", "CT"): 8.0}
    return table.get((dataset, config), 0.0)


NOISE = {("credit-g", "B0+DO"): 3.0}  # a noisy comparison, expected inconclusive


def write(root, dataset, config, fold, phase, seed, params, val=None, test=None, train=0.9):
    record = res.make_record(
        dataset, config, fold, phase, seed, params, {"bacc": train, "loss": 0.3},
        val=None if val is None else {"bacc": val, "loss": 0.5},
        test=None if test is None else {"bacc": test, "loss": 0.5},
        seconds=1.0, device="cpu", commit="abc")
    res.append_record(root, record)


def build(root, datasets=DATASETS, skip_final=None):
    for dataset in datasets:
        for index, (config, (active, rule)) in enumerate(exp.CONFIGS.items()):
            extra = {"dropout": 0.2 if "DO" in active else None,
                     "mixup_alpha": 0.2 if "MU" in active else None}
            param = lambda lr, wd: {**GOOD, "lr": lr, "weight_decay": wd, **extra}
            derived = config in exp.SEARCH_FROM
            if rule == "any":
                combos = [(param(0.03, 1e-3), 0.75), (param(0.1, 1e-3), 0.70),
                          (param(0.03, 0), 0.72)]
            elif rule == "zero" and derived:
                combos = [(param(0.03, 0), 0.72)]
            elif rule == "zero":
                combos = [(param(0.03, 0), 0.75), (param(0.1, 0), 0.70)]
            else:
                combos = [(param(0.03, 1e-3), 0.75), (param(0.1, 1e-3), 0.70)]
            best, best_val = combos[0]
            for fold in range(5):
                if not derived:
                    for params, val in combos:
                        write(root, dataset, config, fold, "search", 100, params, val=val)
                for seed in (101, 102, 103):
                    write(root, dataset, config, fold, "rerun", seed, best, val=best_val)
                rng = np.random.RandomState(index * 10 + fold)
                sd = NOISE.get((dataset, config), 0.2)
                level = 80 + FOLD_SHIFT[fold] + effect(dataset, config) + rng.normal(0, sd)
                for seed in (0, 1, 2, 3, 4):
                    if (dataset, config, fold, seed) == skip_final:
                        continue
                    write(root, dataset, config, fold, "final", seed, best,
                          test=(level + 0.05 * seed) / 100, train=0.95)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    path = tmp_path_factory.mktemp("results")
    build(path)
    return path


@pytest.fixture(scope="module")
def comp(root):
    return an.compare_all(res.load_all(root))


def test_nadeau_bengio_matches_hand_calculation():
    mean, se, lo, hi = an.nadeau_bengio([1, 2, 3, 4, 5])
    assert mean == 3
    assert se == pytest.approx(math.sqrt(0.45 * 2.5))
    assert lo == pytest.approx(3 - 2.7764451 * se, abs=1e-5)
    assert hi == pytest.approx(3 + 2.7764451 * se, abs=1e-5)


@pytest.mark.parametrize("lo, hi, expected", [
    (-0.8, 1.1, "trascurabile"), (0.3, 1.2, "trascurabile"),
    (2.5, 6.0, "rilevante"), (-6.0, -2.5, "rilevante"),
    (-1.0, 4.0, "inconcludente"), (-2.5, 1.0, "inconcludente")])
def test_verdict(lo, hi, expected):
    assert an.verdict(lo, hi) == expected


def test_pairs_count():
    assert len(an.pairs()) == 19
    assert sum(1 for p in an.pairs() if p[0] == "loo") == 6


def test_complete_results_have_no_problems(root):
    report = an.check_completeness(root)
    assert report["problems"] == []
    assert report["warnings"] == []


def test_missing_final_seed_is_reported(tmp_path):
    build(tmp_path, datasets=("credit-g",), skip_final=("credit-g", "B1", 2, 4))
    problems = an.check_completeness(tmp_path, datasets=("credit-g",))["problems"]
    assert problems == ["credit-g/B1/fold2: missing final seeds [4]"]
    with pytest.raises(ValueError):
        an.require_complete(tmp_path, datasets=("credit-g",))


def test_final_with_other_parameters_is_reported(tmp_path):
    build(tmp_path, datasets=("credit-g",))
    write(tmp_path, "credit-g", "B1", 0, "final", 0,
          {**GOOD, "lr": 0.1, "weight_decay": 1e-3, "dropout": None, "mixup_alpha": None},
          test=0.8)
    problems = an.check_completeness(tmp_path, datasets=("credit-g",))["problems"]
    assert any("do not use the winning parameters" in p for p in problems)


def test_winners_and_summary(root):
    table = res.load_all(root)
    wins = an.winners(root)
    b1 = wins[(wins.dataset == "cnae-9") & (wins.config == "B1")]
    assert (b1["lr"] == 0.03).all() and (b1["weight_decay"] == 1e-3).all()
    b0 = wins[(wins.dataset == "cnae-9") & (wins.config == "B0")]
    assert (b0["weight_decay"] == 0).all() and (b0["n_runs"] == 4).all()
    summary = an.summarize(table, wins)
    row = summary[(summary.dataset == "cnae-9") & (summary.config == "B1")].iloc[0]
    assert row["val_bacc"] == pytest.approx(75.0)
    assert row["train_bacc"] == pytest.approx(90.0)
    assert row["test_bacc"] == pytest.approx(80.1, abs=0.5)
    assert row["test_err"] == pytest.approx(100 - row["test_bacc"])
    assert row["test_sd_seeds"] == pytest.approx(0.05 * np.std(range(5), ddof=1), abs=1e-6)


def test_verdicts(comp):
    def get(dataset, group, label):
        return comp[(comp.dataset == dataset) & (comp.group == group)
                    & (comp.label == label)].iloc[0]

    swa = get("cnae-9", "single", "SWA")
    assert swa["diff"] == pytest.approx(-30, abs=1) and swa["verdict"] == "rilevante"
    assert get("cnae-9", "single", "WD")["verdict"] == "trascurabile"
    assert get("credit-g", "single", "DO")["verdict"] == "inconcludente"
    assert get("phoneme", "cocktail", "CT vs B0")["verdict"] == "trascurabile"
    assert get("cnae-9", "loo", "DO")["diff"] == pytest.approx(-8, abs=1)


def test_hypotheses(comp):
    outcome = {name: status for name, status, _ in an.hypotheses(comp)}
    assert outcome == {"H1": "confermata", "H2": "confermata", "H3": "confermata"}
    detail = an.hypotheses(comp)[2][2]
    assert detail["pairs"] == 24 and detail["rilevante"] == 6


def test_hypotheses_not_evaluable_with_one_dataset(root):
    table = res.load_all(root)
    comp = an.compare_all(table, datasets=("cnae-9",))
    assert {n: s for n, s, _ in an.hypotheses(comp)}["H3"] == "non valutabile"
    assert {n: s for n, s, _ in an.hypotheses(comp)}["H1"] == "non valutabile"


def test_paper_comparison(comp):
    table = an.paper_comparison(comp).set_index(["dataset", "label"])
    swa = table.loc[("cnae-9", "SWA")]
    assert swa["same_sign"] and not swa["compatible"]  # -30 vs -37.5, threshold ~6.6
    assert table.loc[("cnae-9", "MU")]["compatible"]   # +6 vs +6.94
    assert table.loc[("credit-g", "SWA")]["same_sign"] is None  # paper effect is 0

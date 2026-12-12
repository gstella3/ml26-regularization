"""Protocol of one fold (search.py). Most tests replace the training with FakeTrain."""
import json
import math
import types
import zlib
from dataclasses import replace

import pytest
import torch

from regabl import experiments as exp
from regabl import results as res
from regabl import search
from regabl import train as tr
from regabl.data import fake_fold

ALL = list(exp.CONFIGS)
DATASET = "mfeat-factors"  # searched here with GRID: its own grid is left out (fixture)


@pytest.fixture(autouse=True)
def dataset_with_grid(monkeypatch):
    """The protocol tests count the searches of GRID, as in the proposal; every dataset now
    has its own grid (DATASET_GRIDS), so DATASET gets GRID here."""
    monkeypatch.delitem(exp.DATASET_GRIDS, DATASET)


def score(params, seed, predictor):
    """Deterministic pseudo-random validation accuracy in [0.5, 0.9]."""
    text = repr((search.frozen(params), seed, predictor)).encode()
    return 0.5 + (zlib.crc32(text) % 1000) / 2500


class FakeTrain:
    """Stands in for train.train_run: no training, deterministic metrics, call log."""

    def __init__(self, events, diverge=lambda params, seed: False, fail_after=None):
        self.events, self.diverge, self.fail_after, self.calls = events, diverge, fail_after, 0

    def __call__(self, data, active, params, seed, *, predictors, curves, device):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RuntimeError("interrupted")
        self.calls += 1
        self.events.append(("train", data.final, seed))
        diverged = self.diverge(params, seed)
        metrics = {}
        for name in predictors:
            bacc = math.nan if diverged else score(params, seed, name)
            values = {"bacc": bacc, "loss": 1.2 - bacc}
            metrics[name] = {"train": dict(values), "eval": dict(values)}
        history = {key: [0.5, 0.6, 0.7] for key in res.CURVE_KEYS} if curves else {}
        return tr.RunResult(metrics, history, diverged, tr.EPOCHS, 0.01)


def fake_loader(events):
    def load(dataset, fold, final=False, numeric="standard"):
        events.append(("load", final))
        return types.SimpleNamespace(final=final, numeric=numeric)
    return load


def run(tmp_path, events, **kwargs):
    kwargs.setdefault("train", FakeTrain(events))
    return search.run_fold(tmp_path, DATASET, 0, load=fake_loader(events), commit="abc",
                           log=lambda message: None, **kwargs)


def rows(root, config, phase=None):
    found = res.read_records(res.result_path(root, DATASET, config, 0))
    return [r for r in found if phase is None or r["phase"] == phase]


def comparable(root):
    """All rows (without time and commit) and curves, for comparisons between runs."""
    found = [repr((r["config"], r["phase"], r["seed"], search.frozen(r["params"]),
                   r["train"], r["val"], r["test"]))
             for config in ALL for r in rows(root, config)]
    found += [repr((c["config"], c["phase"], c["seed"], search.frozen(c["params"]),
                    [c[key] for key in res.CURVE_KEYS]))
              for config in ALL for c in res.read_curves(root, DATASET, config, 0)]
    return sorted(found)


# ---------------------------------------------------------------- search plan

def test_search_plan_matches_the_design():
    plan = search.search_plan(ALL)
    assert len(plan) == 2 * 768  # searches per fold in the proposal, x 2 (layers 6 or 2)
    assert len({(regs, search.frozen(p)) for regs, p, _ in plan}) == len(plan)
    served = {c for _, _, configs in plan for c in configs}
    assert served == set(ALL) - set(exp.SEARCH_FROM)
    for regs, params, configs in plan:
        for config in configs:
            assert search.training_regs(config) == regs and exp.fits(config, params)
    b1 = [configs for _, p, configs in plan if "B1" in configs]
    assert all(set(c) == {"B1", "B1+SE", "B1+SWA"} for c in b1)


def test_search_plan_includes_the_parent_of_a_reusing_configuration():
    plan = search.search_plan(["B0"])
    assert len(plan) == 96 and all(configs == ["B1"] for _, _, configs in plan)


def test_family_predictors():
    assert search.family_predictors(frozenset()) == ("last", "SE", "SWA")
    assert search.family_predictors(frozenset({"DO", "BN", "MU"})) == ("SE", "SWA", "SE+SWA")
    assert search.family_predictors(frozenset({"DO"})) == ("last",)


# ---------------------------------------------------------------- selection rules

def grid_params(config, i):
    return exp.grid(config)[i]


def row(phase, seed, params, bacc, loss):
    val = {"bacc": bacc, "loss": loss}
    return {"phase": phase, "seed": seed, "params": params, "val": val}


def test_top_combinations_order_and_ties():
    p = [grid_params("B1", i) for i in range(5)]
    rows_ = [row("search", 100, p[0], 0.80, 0.5),
             row("search", 100, p[1], 0.90, 0.5),
             row("search", 100, p[2], 0.80, 0.4),   # same bacc as p[0], lower loss
             row("search", 100, p[3], 0.80, 0.5),   # exact tie with p[0]: grid order
             row("search", 100, p[4], None, None)]  # diverged
    assert search.top_combinations(rows_, "B1") == [p[1], p[2], p[0]]
    assert search.top_combinations(rows_, "B1", k=5) == [p[1], p[2], p[0], p[3]]
    assert search.top_combinations(rows_[4:], "B1") == []


def equal_fractions():
    """Two balanced accuracies of 392/400 correct (10 classes x 40) that differ as floats."""
    y = torch.arange(10).repeat_interleave(40)

    def bacc(errors):
        pred = y.clone()
        for c, e in enumerate(errors):
            pred[torch.nonzero(y == c).flatten()[:e]] = (c + 1) % 10
        return tr.balanced_accuracy(pred, y, 10)

    high, low = bacc([4, 4, 0, 0, 0, 0, 0, 0, 0, 0]), bacc([1, 0, 0, 7, 0, 0, 0, 0, 0, 0])
    assert high > low and high == pytest.approx(low)  # same value, different last digit
    return high, low


def test_equal_balanced_accuracies_go_to_the_tie_break():
    high, low = equal_fractions()
    p = [grid_params("B1", i) for i in range(3)]
    rows_ = [row("search", 100, p[0], high, 0.30),
             row("search", 100, p[1], low, 0.05),    # same accuracy, lower loss: first
             row("search", 100, p[2], 0.90, 0.01)]
    assert search.top_combinations(rows_, "B1") == [p[1], p[0], p[2]]
    for params, bacc, loss in ((p[0], high, 0.30), (p[1], low, 0.05), (p[2], 0.9, 0.01)):
        rows_ += [row("rerun", seed, params, bacc, loss) for seed in exp.PHASE_SEEDS["rerun"]]
    assert search.select_winner(rows_, "B1") == p[1]


def test_runs_outside_the_current_grid_give_a_clear_error():
    outside = {**grid_params("B1", 0), "lr": 0.5}
    with pytest.raises(ValueError, match="design changed"):
        search.top_combinations([row("search", 100, outside, 0.8, 0.5)], "B1")


def full_rows(config, values):
    """Search and rerun rows: values[i] = (search bacc, [rerun bacc x3]) for grid row i."""
    out = []
    for i, (first, others) in enumerate(values):
        params = grid_params(config, i)
        out.append(row("search", 100, params, first, 0.5))
        for seed, bacc in zip(exp.PHASE_SEEDS["rerun"], others):
            out.append(row("rerun", seed, params, bacc, 0.5))
    return out


def test_winner_is_the_best_mean_over_four_seeds():
    rows_ = full_rows("B1", [(0.90, [0.70, 0.70, 0.70]),   # best search, mean 0.75
                             (0.85, [0.85, 0.85, 0.85]),   # mean 0.85: winner
                             (0.80, [0.84, 0.84, 0.84])])
    assert search.select_winner(rows_, "B1") == grid_params("B1", 1)


def test_winner_ties_break_on_loss_then_grid_order():
    rows_ = full_rows("B1", [(0.80, [0.80] * 3), (0.80, [0.80] * 3), (0.80, [0.80] * 3)])
    assert search.select_winner(rows_, "B1") == grid_params("B1", 0)
    for r in rows_:
        if r["params"] == grid_params("B1", 2):
            r["val"]["loss"] = 0.4
    assert search.select_winner(rows_, "B1") == grid_params("B1", 2)


def test_winner_never_has_a_diverged_seed():
    rows_ = full_rows("B1", [(0.95, [0.95, None, 0.95]), (0.80, [0.80] * 3), (0.70, [0.7] * 3)])
    for r in rows_:
        if r["val"]["bacc"] is None:
            r["val"]["loss"] = None
    assert search.select_winner(rows_, "B1") == grid_params("B1", 1)
    only_diverged = full_rows("B1", [(0.95, [None] * 3)])
    for r in only_diverged:
        r["val"]["loss"] = None if r["val"]["bacc"] is None else 0.5
    assert search.select_winner(only_diverged, "B1") is None


def test_no_winner_if_each_top_combination_has_a_diverged_rerun():
    rows_ = full_rows("B1", [(0.95, [0.95, None, 0.95]), (0.90, [None, 0.9, 0.9]),
                             (0.85, [0.85, 0.85, None]), (0.80, [])])
    for r in rows_:
        if r["val"]["bacc"] is None:
            r["val"]["loss"] = None
    assert search.select_winner(rows_, "B1") is None  # the 4th has no reruns: not a candidate


def test_missing_rerun_is_an_error():
    rows_ = full_rows("B1", [(0.9, [0.9, 0.9])])
    with pytest.raises(ValueError):
        search.select_winner(rows_, "B1")


# ---------------------------------------------------------------- whole fold, fake training

def test_whole_fold(tmp_path):
    events = []
    summary = run(tmp_path, events)
    trainings = [e for e in events if e[0] == "train"]
    # at most the count of the design: 2 x 768 searches (layers 6 or 2) + 280 after them
    assert summary.trained == len(trainings) <= 2 * 768 + 280
    assert sum(1 for e in trainings if e[2] == 100) == 2 * 768
    for config in ALL:
        searched = 0 if config in exp.SEARCH_FROM else len(exp.grid(config))
        assert len(rows(tmp_path, config, "search")) == searched
        assert len(rows(tmp_path, config, "rerun")) == 9
        finals = rows(tmp_path, config, "final")
        assert sorted(r["seed"] for r in finals) == list(exp.PHASE_SEEDS["final"])
        assert all(r["params"] == summary.winners[config] and r["val"] is None
                   and r["test"]["bacc"] is not None for r in finals)
    assert summary.winners["B0"]["weight_decay"] == 0
    assert summary.winners["B0+L2"]["weight_decay"] > 0
    assert summary.winners["CT-L2"]["weight_decay"] == 0
    # the test set is loaded once, after every training on the training set
    loads = [i for i, e in enumerate(events) if e == ("load", True)]
    last_selection_training = max(i for i, e in enumerate(events) if e[:2] == ("train", False))
    assert len(loads) == 1 and loads[0] > last_selection_training
    # curves only for B1 and CT
    curves = {p.parent.name for p in tmp_path.glob(f"curves/{DATASET}/*/fold0.jsonl")}
    assert curves == set(search.CURVE_CONFIGS)
    # each training counted once: the durations add up to the computing time
    seconds = sum(r["seconds"] for config in ALL for r in rows(tmp_path, config))
    assert seconds == pytest.approx(0.01 * summary.trained)


def test_each_configuration_selects_with_its_own_predictor(tmp_path):
    summary = run(tmp_path, [])
    for config, predictor in (("B1", "last"), ("B1+SE", "SE"), ("B1+SWA", "SWA")):
        for r in rows(tmp_path, config, "search") + rows(tmp_path, config, "rerun"):
            assert r["val"]["bacc"] == pytest.approx(score(r["params"], r["seed"], predictor))
    winners = {summary.winners[c] and search.frozen(summary.winners[c])
               for c in ("B1", "B1+SE", "B1+SWA")}
    assert len(winners) > 1  # same trainings, different choices


def test_resume_trains_nothing_more(tmp_path):
    run(tmp_path, [])
    before = comparable(tmp_path)
    events = []
    summary = run(tmp_path, events)
    assert summary.trained == summary.saved == 0
    assert ("load", True) not in events  # nothing left to do on the test set
    assert comparable(tmp_path) == before


@pytest.mark.parametrize("left", [200, 3])  # stopped during the reruns, or the finals
def test_interrupted_fold_ends_as_an_uninterrupted_one(tmp_path, left):
    total = run(tmp_path / "whole", []).trained
    events = []
    with pytest.raises(RuntimeError):
        run(tmp_path / "cut", events, train=FakeTrain(events, fail_after=total - left))
    assert (("load", True) in events) == (left == 3)
    run(tmp_path / "cut", [])
    assert comparable(tmp_path / "cut") == comparable(tmp_path / "whole")


@pytest.mark.parametrize("failing", ["append_curve", "append_record"])
def test_stop_while_saving_loses_no_curve(tmp_path, monkeypatch, failing):
    """Stopped while writing the 5th curve, or the row after it: the resume ends as a whole run."""
    whole = tmp_path / "whole"
    run(whole, [])
    original, calls = getattr(res, failing), []

    def stop_at_fifth(root, record, *args):
        calls.append(record["config"])
        if record["config"] == "B1" and calls.count("B1") == 5:
            raise RuntimeError("interrupted while saving")
        return original(root, record, *args)

    monkeypatch.setattr(res, failing, stop_at_fifth)
    with pytest.raises(RuntimeError):
        run(tmp_path / "cut", [])
    monkeypatch.setattr(res, failing, original)
    run(tmp_path / "cut", [])
    assert comparable(tmp_path / "cut") == comparable(whole)


def test_resume_after_a_change_of_the_design_stops(tmp_path, monkeypatch):
    run(tmp_path, [], configs=["B0"])
    monkeypatch.setitem(exp.GRID, "lr", (0.01, 0.03))
    with pytest.raises(ValueError, match="design changed"):
        run(tmp_path, [], configs=["B0"])


def test_diverged_runs_are_saved_and_never_chosen(tmp_path):
    def diverge(params, seed):
        return params["lr"] == 0.1 or (params["momentum"] == 0.9 and seed == 102)

    summary = run(tmp_path, [], train=FakeTrain([], diverge=diverge))
    assert summary.diverged > 0
    chosen = [params for params in summary.winners.values() if params is not None]
    assert chosen  # a configuration whose 3 best all diverge has no winner
    for params in chosen:
        assert params["lr"] != 0.1 and params["momentum"] != 0.9
    nulls = [r for r in rows(tmp_path, "B1", "search") if r["params"]["lr"] == 0.1]
    assert nulls and all(r["val"] == {"bacc": None, "loss": None} for r in nulls)


def test_no_valid_combination_gives_no_final_runs(tmp_path):
    events = []
    summary = run(tmp_path, events, train=FakeTrain(events, diverge=lambda p, s: True))
    assert all(params is None for params in summary.winners.values())
    assert all(not rows(tmp_path, c, "final") for c in ALL)
    assert ("load", True) not in events


def test_a_dataset_with_its_own_grid(tmp_path, monkeypatch):
    """The search runs are the grid of the dataset (DATASET_GRIDS, EXCLUDED)."""
    monkeypatch.setitem(exp.DATASET_GRIDS, "cnae-9", {
        "momentum": (0.9,), "units": (256,), "dropout": (0.1, 0.2, 0.5),
        "numeric": ("standard", "quantile")})
    monkeypatch.setitem(exp.EXCLUDED, "cnae-9", ({"lr": 0.1, "layers": 2},))
    events = []
    summary = search.run_fold(tmp_path, "cnae-9", 0, load=fake_loader(events),
                              train=FakeTrain(events), commit="abc", log=lambda message: None)
    plan = search.search_plan(ALL, "cnae-9")
    assert sum(1 for e in events if e[0] == "train" and e[2] == 100) == len(plan)
    for config in ALL:
        found = res.read_records(res.result_path(tmp_path, "cnae-9", config, 0))
        searched = [r["params"] for r in found if r["phase"] == "search"]
        expected = [] if config in exp.SEARCH_FROM else exp.grid(config, "cnae-9")
        assert sorted(map(search.frozen, searched)) == sorted(map(search.frozen, expected))
        assert all((r["params"]["lr"], r["params"]["layers"]) != (0.1, 2) for r in found)
        assert exp.fits(config, summary.winners[config], "cnae-9")
    assert {p["dropout"] for p in exp.grid("CT", "cnae-9")} == {0.1, 0.2, 0.5}
    assert {p["numeric"] for p in exp.grid("CT", "cnae-9")} == {"standard", "quantile"}


def test_only_some_configurations(tmp_path):
    summary = run(tmp_path, [], configs=["B0"])
    assert list(summary.winners) == ["B0"]
    assert len(rows(tmp_path, "B1", "search")) == 96  # the parent's search is done
    assert not rows(tmp_path, "B1", "final") and len(rows(tmp_path, "B0", "final")) == 5


# ---------------------------------------------------------------- guards

def test_real_experiments_need_committed_code():
    search.check_commit("abc1234", fake=False)
    search.check_commit("abc1234-dirty", fake=True)
    search.check_commit("unknown", fake=False, no_git=True)  # copy without Git (zip)
    for commit in ("abc1234-dirty", "unknown"):
        with pytest.raises(ValueError):
            search.check_commit(commit, fake=False)
    with pytest.raises(ValueError, match="only for a copy without Git"):
        search.check_commit("abc1234-dirty", fake=False, no_git=True)


def test_untracked_files_make_the_code_dirty(tmp_path):
    import subprocess
    repo, copy = tmp_path / "repo", tmp_path / "copy"
    repo.mkdir(), copy.mkdir()

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    commit = res.get_commit.__wrapped__  # without the cache
    git("init", "-q")
    (repo / "a.py").write_text("x = 1\n")
    git("add", "a.py")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "a")
    clean = commit(repo)
    assert clean != "unknown" and not clean.endswith("-dirty")
    (repo / "b.py").write_text("y = 2\n")  # never added to Git
    assert commit(repo) == clean + "-dirty"
    assert commit(copy) == "unknown"  # a copy without Git


def test_real_and_fake_results_never_share_a_folder(tmp_path):
    search.claim_root(tmp_path / "a", "fake")
    search.claim_root(tmp_path / "a", "fake", "abc-dirty")
    with pytest.raises(ValueError):
        search.claim_root(tmp_path / "a", "real", "abc")
    search.claim_root(tmp_path / "b", "real", "abc")
    with pytest.raises(ValueError):
        search.claim_root(tmp_path / "b", "fake")
    with pytest.raises(ValueError):
        search.claim_root(tmp_path / "c", "real")  # real results need a commit


def test_copy_runs_of_some_datasets(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "dest"
    for kind in ("raw", "curves"):
        (source / kind / "cnae-9" / "B1").mkdir(parents=True)
        (source / kind / "cnae-9" / "B1" / "fold0.jsonl").write_text(f"{kind}\n")
    with pytest.raises(ValueError, match="real results"):
        search.copy_runs(source, dest, ["cnae-9"])
    search.claim_root(source, "real", "aaa1111")
    search.copy_runs(source, dest, ["cnae-9"])
    copied = dest / "curves" / "cnae-9" / "B1" / "fold0.jsonl"
    assert copied.read_text() == "curves\n" and not (dest / search.ROOT_MARKER).exists()
    search.copy_runs(source, dest, ["cnae-9"])  # again: the same files, nothing to do
    copied.write_text("changed\n")
    with pytest.raises(ValueError, match="not overwritten"):
        search.copy_runs(source, dest, ["cnae-9"])
    with pytest.raises(ValueError, match="no runs of mfeat-factors"):
        search.copy_runs(source, dest, ["mfeat-factors"])


def test_copy_selection_runs_keeps_the_current_grid(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "dest"
    search.claim_root(source, "real", "aaa1111")
    inside = dict(exp.grid("B1", "cnae-9")[0])
    outside = {**inside, "units": 64}  # in GRID, not in the grid of cnae-9

    def line(phase, seed, params):
        return json.dumps({"config": "B1", "phase": phase, "seed": seed, "params": params}) + "\n"

    lines = [line("search", 100, inside), line("search", 100, outside),
             line("rerun", 101, inside), line("final", 0, inside)]
    for kind in ("raw", "curves"):
        path = source / kind / "cnae-9" / "B1" / "fold0.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("".join(lines))
    (source / "raw" / "cnae-9" / "XGB").mkdir()
    (source / "raw" / "cnae-9" / "XGB" / "fold0.jsonl").write_text("xgb\n")
    search.copy_selection_runs(source, dest, ["cnae-9"])
    copied = dest / "raw" / "cnae-9" / "B1" / "fold0.jsonl"
    # search and rerun rows in the grid, unchanged; no final rows; XGBoost as it is
    assert copied.read_text() == (dest / "curves" / "cnae-9" / "B1" / "fold0.jsonl").read_text() \
        == lines[0] + lines[2]
    assert (dest / "raw" / "cnae-9" / "XGB" / "fold0.jsonl").read_text() == "xgb\n"
    with open(copied, "a") as handle:  # a run appends its rows: copying again does nothing
        handle.write(lines[3])
    search.copy_selection_runs(source, dest, ["cnae-9"])
    assert copied.read_text() == lines[0] + lines[2] + lines[3]
    copied.write_text(lines[2])
    with pytest.raises(ValueError, match="not overwritten"):
        search.copy_selection_runs(source, dest, ["cnae-9"])


def test_real_results_folder_keeps_one_commit(tmp_path):
    search.claim_root(tmp_path, "real", "aaa1111")
    search.claim_root(tmp_path, "real", "aaa1111")  # resume with the same code
    with pytest.raises(ValueError, match="git checkout aaa1111"):
        search.claim_root(tmp_path, "real", "bbb2222")


# ---------------------------------------------------------------- real training, tiny design

def test_real_training_on_a_tiny_design(tmp_path, monkeypatch):
    for name, values in (("lr", (0.03,)), ("momentum", (0.9,)), ("weight_decay", (0.0, 1e-4)),
                         ("units", (64,)), ("layers", (6,)), ("dropout", (0.2,)),
                         ("mixup_alpha", (0.2,))):
        monkeypatch.setitem(exp.GRID, name, values)

    def load(dataset, fold, final=False, numeric="standard"):
        data = fake_fold(dataset, fold, final, numeric)
        n = 96 if final else 64
        return replace(data, X_train=data.X_train[:n], y_train=data.y_train[:n])

    summary = search.run_fold(tmp_path, DATASET, 0, configs=["B1", "CT"], load=load,
                              commit="abc", log=lambda message: None)
    assert summary.trained == 3 + 9 + 10  # searches, reruns (2 + 1 combinations), finals
    for config in ("B1", "CT"):
        assert len(rows(tmp_path, config, "final")) == 5
        assert len(res.read_curves(tmp_path, DATASET, config, 0)) == len(
            rows(tmp_path, config, "search")) + len(rows(tmp_path, config, "rerun"))
    table = res.load_all(tmp_path)
    assert table["test_bacc"].notna().sum() == 10

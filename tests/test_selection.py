from regabl import selection as sel


def row(phase, seed, lr, val, loss=0.5, train=0.9):
    return {"phase": phase, "seed": seed,
            "params": {"lr": lr, "weight_decay": 0.001, "dropout": None},
            "train": {"bacc": train, "loss": 0.3}, "val": {"bacc": val, "loss": loss}}


def test_top_k_uses_search_runs_only():
    rows = [row("search", 100, 0.01, 0.6), row("search", 100, 0.03, 0.8),
            row("search", 100, 0.1, 0.7), row("rerun", 101, 0.01, 0.99)]
    assert [p["lr"] for p in sel.top_k(rows, k=2)] == [0.03, 0.1]


def test_tie_broken_by_loss():
    rows = [row("search", 100, 0.01, 0.8, loss=0.6), row("search", 100, 0.03, 0.8, loss=0.4)]
    assert sel.top_k(rows, k=1)[0]["lr"] == 0.03


def test_winner_averages_over_all_seeds_of_candidates():
    rows = [row("search", 100, 0.01, 0.90), row("search", 100, 0.03, 0.80),
            row("rerun", 101, 0.01, 0.60), row("rerun", 101, 0.03, 0.78)]
    best = sel.winner(rows)
    # lr 0.01 looked best with one seed (0.90) but averages 0.75 over two
    assert best["params"]["lr"] == 0.03
    assert abs(best["val_bacc"] - 0.79) < 1e-12 and best["n_runs"] == 2


def test_winner_needs_rerun_runs():
    try:
        sel.winner([row("search", 100, 0.01, 0.9)])
    except ValueError:
        return
    raise AssertionError("expected ValueError")

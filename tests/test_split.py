from regabl.demo import load_fold


def test_split_sizes():
    data = load_fold(0)
    n = {k: len(y) for k, (_, y) in data.items()}
    assert sum(n.values()) == 1797
    assert n["train"] > n["val"] and n["train"] > n["test"]

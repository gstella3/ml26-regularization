import torch
from torch import nn

from regabl.model import build_mlp, decayed_parameters, dropout_after, N_HIDDEN


def kinds(model):
    return [type(m).__name__ for m in model]


def test_dropout_positions_follow_the_authors():
    assert dropout_after(9) == (2, 4, 6, 8)  # the authors' network
    assert dropout_after(N_HIDDEN) == (2, 4)
    assert dropout_after(3) == (2,)
    assert dropout_after(2) == (1,)  # no even layer but the last: after the first


def test_number_of_hidden_layers():
    model = build_mlp(20, 3, 64, layers=2, batch_norm=True, dropout=0.5)
    assert kinds(model) == ["Linear", "BatchNorm1d", "ReLU", "Dropout",
                            "Linear", "BatchNorm1d", "ReLU", "Linear"]


def test_layers_in_order():
    plain = build_mlp(20, 3, 64)
    assert kinds(plain) == ["Linear", "ReLU"] * N_HIDDEN + ["Linear"]
    full = build_mlp(20, 3, 64, batch_norm=True, dropout=0.5)
    expected = []
    for layer in range(1, N_HIDDEN + 1):
        expected += ["Linear", "BatchNorm1d", "ReLU"]
        if layer in (2, 4):
            expected.append("Dropout")
    assert kinds(full) == expected + ["Linear"]
    assert all(m.p == 0.5 for m in full if isinstance(m, nn.Dropout))


def test_sizes_come_from_the_arguments():
    model = build_mlp(856, 9, 256)
    linears = [m for m in model if isinstance(m, nn.Linear)]
    assert linears[0].in_features == 856 and linears[-1].out_features == 9
    assert all(m.out_features == 256 for m in linears[:-1])


def test_same_generator_gives_the_same_initial_weights():
    def weights(**kwargs):
        model = build_mlp(20, 3, 64, generator=torch.Generator().manual_seed(7), **kwargs)
        return [m.weight for m in model if isinstance(m, nn.Linear)]

    reference = weights()
    for other in (weights(batch_norm=True), weights(dropout=0.2),
                  weights(batch_norm=True, dropout=0.5)):
        assert all(torch.equal(a, b) for a, b in zip(reference, other))
    different = build_mlp(20, 3, 64, generator=torch.Generator().manual_seed(8))
    assert not torch.equal(reference[0], different[0].weight)


def test_he_initialisation_of_the_hidden_layers():
    model = build_mlp(256, 3, 256, generator=torch.Generator().manual_seed(0))
    hidden = [m for m in model if isinstance(m, nn.Linear)][:-1]
    for layer in hidden:
        assert torch.count_nonzero(layer.bias) == 0
        expected = (2 / layer.in_features) ** 0.5
        assert abs(layer.weight.std().item() / expected - 1) < 0.05
    # output layer: PyTorch default, uniform in +-1/sqrt(fan_in) for weights and bias
    out = [m for m in model if isinstance(m, nn.Linear)][-1]
    bound = out.in_features ** -0.5
    assert out.weight.abs().max() <= bound and out.bias.abs().max() <= bound
    assert out.weight.std() < 0.7 * bound and torch.count_nonzero(out.bias) == 3


def test_l2_only_on_the_linear_weights():
    model = build_mlp(20, 3, 64, batch_norm=True, dropout=0.2)
    decayed = {id(p) for p in decayed_parameters(model)}
    assert decayed == {id(m.weight) for m in model if isinstance(m, nn.Linear)}
    excluded = [p for p in model.parameters() if id(p) not in decayed]
    n_bias = N_HIDDEN + 1
    n_bn = 2 * N_HIDDEN  # weight and bias of each BatchNorm
    assert len(excluded) == n_bias + n_bn

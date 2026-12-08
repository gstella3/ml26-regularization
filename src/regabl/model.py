"""The MLP of the experiments (docs/model.md, definitions in docs/proposal.md)."""
import math

import torch
from torch import nn

N_HIDDEN = 6  # default number of hidden layers; the experiments take it from the grid (layers)


def dropout_after(n_hidden=N_HIDDEN):
    """Hidden layers (1-based) followed by Dropout: the even ones, except the last.

    Same positions as the authors' network: once per block, never on the input and
    never right before the output (with 9 layers: 2, 4, 6, 8). With 2 hidden layers
    there is no even layer but the last: Dropout goes after the first.
    """
    return tuple(range(2, n_hidden, 2)) or tuple(range(1, n_hidden))


def build_mlp(n_features, n_classes, units, *, layers=N_HIDDEN, batch_norm=False,
              dropout=None, generator=None):
    """MLP with `layers` hidden layers: Linear -> [BatchNorm] -> ReLU -> [Dropout].

    BatchNorm and Dropout are added only if requested. The output layer gives logits
    (the softmax is in the loss). The weights are drawn from `generator`, so with the
    same generator state the Linear layers start equal, whatever BN and Dropout.
    """
    modules, width = [], n_features
    for layer in range(1, layers + 1):
        modules.append(nn.Linear(width, units))
        if batch_norm:
            modules.append(nn.BatchNorm1d(units))
        modules.append(nn.ReLU())
        if dropout is not None and layer in dropout_after(layers):
            modules.append(nn.Dropout(dropout))
        width = units
    modules.append(nn.Linear(width, n_classes))
    model = nn.Sequential(*modules)
    init_weights(model, generator)
    return model


def init_weights(model, generator=None):
    """He (Kaiming normal) and zero bias for the hidden layers; PyTorch default for the
    output layer, which is not followed by a ReLU.

    BatchNorm keeps its own initialisation (weight 1, bias 0).
    """
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for layer in linears[:-1]:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu", generator=generator)
            nn.init.zeros_(layer.bias)
        out = linears[-1]
        # same formulas as nn.Linear.reset_parameters, with our generator
        nn.init.kaiming_uniform_(out.weight, a=math.sqrt(5), generator=generator)
        bound = 1 / math.sqrt(out.in_features)
        nn.init.uniform_(out.bias, -bound, bound, generator=generator)


def decayed_parameters(model):
    """Parameters penalised by L2: the weights of the Linear layers only.

    Biases and BatchNorm parameters are excluded (docs/regularizers.md).
    """
    return [m.weight for m in model.modules() if isinstance(m, nn.Linear)]

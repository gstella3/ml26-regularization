"""One training run and its predictors (docs/regularizers.md, docs/model.md).

A run trains one network on `data.X_train` with one parameter combination and one
seed, then evaluates on `data.X_train` and `data.X_eval` (validation, or test if the
data were loaded with final=True) the predictors asked for: the last weights, the
snapshot ensemble (SE), the averaged weights (SWA), or SE + SWA. SE and SWA only copy
the weights at the end of the cycles, so one training serves all four predictors.
Saving and model selection are done elsewhere.
"""
import copy
import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import swa_utils

from regabl import experiments as exp
from regabl.model import build_mlp, decayed_parameters

EPOCHS = 105
BATCH_SIZE = 128
T_0, T_MULT = 15, 2  # cosine annealing with warm restarts: cycles of 15, 30, 60 epochs
SNAPSHOT_EPOCHS = (15, 45, 105)  # last epoch of each cycle
PREDICTORS = ("last", "SE", "SWA", "SE+SWA")
TRAINING_REGULARIZERS = frozenset(exp.REGULARIZERS) - exp.PREDICTOR_ONLY  # DO, BN, MU


def predictor_of(active):
    """Predictor used by a configuration with the regularizers `active`."""
    se, swa = "SE" in active, "SWA" in active
    return "SE+SWA" if se and swa else "SE" if se else "SWA" if swa else "last"


def random_streams(seed):
    """Four independent seeds derived from `seed`: init, batch order, Mix-Up, Dropout.

    With separate streams the same seed gives the same initial weights and the same
    batches in every configuration: only the regularizers make runs differ.
    """
    children = np.random.SeedSequence(seed).spawn(4)
    return tuple(int(child.generate_state(1)[0]) for child in children)


def make_optimizer(model, params):
    """SGD with momentum; L2 (coupled weight decay) only on the Linear weights."""
    decayed = decayed_parameters(model)
    ids = {id(p) for p in decayed}
    others = [p for p in model.parameters() if id(p) not in ids]
    return torch.optim.SGD(
        [{"params": decayed, "weight_decay": params["weight_decay"]},
         {"params": others, "weight_decay": 0.0}],
        lr=params["lr"], momentum=params["momentum"])


def make_scheduler(optimizer):
    """Stepped once at the end of every epoch, as in the authors' code."""
    return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=T_0, T_mult=T_MULT, eta_min=0.0)


def mixup_loss(logits, y, y_partner, gamma, class_weights):
    """gamma * L(y) + (1 - gamma) * L(y_partner), L the weighted cross-entropy."""
    return (gamma * F.cross_entropy(logits, y, weight=class_weights)
            + (1 - gamma) * F.cross_entropy(logits, y_partner, weight=class_weights))


def balanced_accuracy(pred, y, n_classes):
    """Mean recall over the classes present in `y` (as scikit-learn).

    Computed in float64 on the CPU: same value on every device (MPS has no float64).
    """
    counts = torch.bincount(y, minlength=n_classes).cpu()
    hits = torch.bincount(y[pred == y], minlength=n_classes).cpu()
    present = counts > 0
    return (hits[present].double() / counts[present]).mean().item()


@torch.no_grad()
def log_probabilities(models, X):
    """Log of the mean softmax of `models` (one model: its log-softmax), eval mode."""
    outs = []
    for model in models:
        model.eval()
        outs.append(F.log_softmax(model(X), dim=1))
    if len(outs) == 1:
        return outs[0]
    return torch.logsumexp(torch.stack(outs), dim=0) - math.log(len(outs))


def metrics(log_probs, y, class_weights, n_classes):
    """Balanced accuracy and weighted cross-entropy (same reduction as the training loss)."""
    loss = F.nll_loss(log_probs, y, weight=class_weights).item()
    return {"bacc": balanced_accuracy(log_probs.argmax(dim=1), y, n_classes), "loss": loss}


@dataclass
class Trained:
    """State at the end of fit()."""

    model: torch.nn.Module        # weights at the last epoch done
    snapshots: list               # copies at SNAPSHOT_EPOCHS reached
    swa: object                   # AveragedModel, BN recomputed; None if not asked
    history: dict                 # per-epoch curves (empty if curves=False)
    diverged: bool                # a training loss was not finite: stopped there
    epochs: int                   # epochs done


@dataclass
class RunResult:
    metrics: dict    # predictor -> {"train": {"bacc", "loss"}, "eval": {"bacc", "loss"}}
    history: dict    # train_loss, train_bacc, val_loss, val_bacc: one value per epoch
    diverged: bool
    epochs: int
    seconds: float


def _training_settings(active, params):
    """Dropout rate and Mix-Up alpha of a run (None if off); checks they agree."""
    active = frozenset(active)
    unknown = active - set(exp.REGULARIZERS)
    if unknown:
        raise ValueError(f"unknown regularizers {sorted(unknown)}")
    for reg, name in (("DO", "dropout"), ("MU", "mixup_alpha")):
        if (params.get(name) is not None) != (reg in active):
            raise ValueError(f"{name} must be set if and only if {reg} is active")
    return params.get("dropout"), params.get("mixup_alpha"), "BN" in active


def finite(loss_sum, model):
    """False if the training losses of the epoch or the current weights are not finite.

    Checking the weights too catches a last step that leaves them NaN or infinite.
    """
    return bool(torch.isfinite(loss_sum)) and all(
        bool(torch.isfinite(p).all()) for p in model.parameters())


def bn_batches(X, generator):
    """Shuffled batches for recomputing BatchNorm, as the authors' training loader.

    In the order of the dataset a batch may hold a single class (mfeat-factors is
    sorted by class): the variance would come out too small.
    """
    return X[torch.randperm(len(X), generator=generator).to(X.device)].split(BATCH_SIZE)


def fit(data, active, params, seed, *, curves, device="cpu", keep_swa=False):
    """Train one network for EPOCHS epochs. See train_run() for the arguments.

    Stops at the end of the first epoch with non-finite training losses or weights.
    """
    dropout, alpha, batch_norm = _training_settings(active, params)
    init_seed, batch_seed, mixup_seed, dropout_seed = random_streams(seed)

    model = build_mlp(data.n_features, data.n_classes, params["units"],
                      layers=params["layers"], batch_norm=batch_norm, dropout=dropout,
                      generator=torch.Generator().manual_seed(init_seed)).to(device)
    optimizer = make_optimizer(model, params)
    scheduler = make_scheduler(optimizer)
    batch_gen = torch.Generator().manual_seed(batch_seed)
    mixup_gen = torch.Generator().manual_seed(mixup_seed)
    mixup_rng = np.random.default_rng(mixup_seed)
    torch.manual_seed(dropout_seed)  # Dropout draws from the global generator

    X, y = data.X_train.to(device), data.y_train.to(device)
    X_eval, y_eval = data.X_eval.to(device), data.y_eval.to(device)
    weights = data.class_weights.to(device)
    swa = swa_utils.AveragedModel(model) if keep_swa else None
    snapshots, history = [], {}
    diverged, epoch = False, 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = torch.zeros((), device=device)
        for idx in torch.randperm(len(X), generator=batch_gen).to(device).split(BATCH_SIZE):
            xb, yb = X[idx], y[idx]
            optimizer.zero_grad()
            if alpha is None:
                loss = F.cross_entropy(model(xb), yb, weight=weights)
            else:
                gamma = float(mixup_rng.beta(alpha, alpha))
                partner = torch.randperm(len(idx), generator=mixup_gen).to(device)
                logits = model(gamma * xb + (1 - gamma) * xb[partner])
                loss = mixup_loss(logits, yb, yb[partner], gamma, weights)
            loss.backward()
            optimizer.step()
            total += loss.detach()
        scheduler.step()

        if curves:
            for name, (Xs, ys) in (("train", (X, y)), ("val", (X_eval, y_eval))):
                values = metrics(log_probabilities([model], Xs), ys, weights, data.n_classes)
                history.setdefault(f"{name}_loss", []).append(values["loss"])
                history.setdefault(f"{name}_bacc", []).append(values["bacc"])
        if not finite(total, model):
            diverged = True
            break
        if epoch in SNAPSHOT_EPOCHS:
            snapshots.append(copy.deepcopy(model))
            if swa is not None:
                swa.update_parameters(model)

    if swa is not None and not diverged and batch_norm:
        # train mode: Dropout stays on, as in the authors' code; no Mix-Up
        swa_utils.update_bn(bn_batches(X, batch_gen), swa)
    return Trained(model, snapshots, swa, history, diverged, epoch)


def predictor_models(trained, name):
    """Networks whose mean probabilities give the predictor `name`."""
    if name == "last":
        return [trained.model]
    if name == "SE":
        return trained.snapshots
    if name == "SWA":
        return [trained.swa]
    if name == "SE+SWA":
        return trained.snapshots[:-1] + [trained.swa]
    raise ValueError(f"unknown predictor {name!r}, choose from {PREDICTORS}")


def train_run(data, active, params, seed, predictors=None, *, curves, device="cpu"):
    """Train once and evaluate the predictors asked for.

    Args:
        data: FoldData (load_fold or fake_fold).
        active: regularizers of the configuration (names in experiments.REGULARIZERS).
            SE and SWA do not change the training: they only choose the predictor.
        params: one combination of experiments.grid(); unused values are None.
        seed: training seed (experiments.PHASE_SEEDS).
        predictors: names in PREDICTORS; default: the one of `active`.
        curves: per-epoch curves on the current weights, in eval mode (no Dropout,
            no Mix-Up), on X_train and X_eval. Required: True for search and rerun,
            False for the final runs, whose X_eval is the test set.

    A diverged run (non-finite training loss or weights) stops early; all its
    metrics are NaN.
    """
    start = time.perf_counter()
    predictors = (predictor_of(active),) if predictors is None else tuple(predictors)
    for name in predictors:
        if name not in PREDICTORS:
            raise ValueError(f"unknown predictor {name!r}, choose from {PREDICTORS}")
    keep_swa = any("SWA" in name for name in predictors)
    trained = fit(data, active, params, seed, device=device, curves=curves,
                  keep_swa=keep_swa)

    nan = {"bacc": math.nan, "loss": math.nan}
    weights = data.class_weights.to(device)
    sets = {"train": (data.X_train, data.y_train), "eval": (data.X_eval, data.y_eval)}
    results = {}
    for name in predictors:
        if trained.diverged:
            results[name] = {split: dict(nan) for split in sets}
            continue
        models = predictor_models(trained, name)
        results[name] = {
            split: metrics(log_probabilities(models, Xs.to(device)), ys.to(device),
                           weights, data.n_classes)
            for split, (Xs, ys) in sets.items()}
    return RunResult(results, trained.history, trained.diverged, trained.epochs,
                     time.perf_counter() - start)

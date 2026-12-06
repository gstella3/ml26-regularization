"""Demo: a small MLP on 'digits', only to try the environment (no longer used)."""
import torch
from sklearn.datasets import load_digits
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch import nn


def load_fold(fold, seed=0):
    """Part `fold` = test, the next one = validation, the other 3 = training."""
    X, y = load_digits(return_X_y=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    parts = [idx for _, idx in skf.split(X, y)]
    te, va = parts[fold], parts[(fold + 1) % 5]
    tr = [i for k, p in enumerate(parts) if k not in (fold, (fold + 1) % 5) for i in p]
    scaler = StandardScaler().fit(X[tr])  # statistics from the training set only
    return {name: (torch.tensor(scaler.transform(X[i]), dtype=torch.float32),
                   torch.tensor(y[i]))
            for name, i in (("train", tr), ("val", va), ("test", te))}


def run_one(fold, device, epochs=20, seed=100):
    torch.manual_seed(seed)
    data = {k: (X.to(device), y.to(device)) for k, (X, y) in load_fold(fold).items()}
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()
    X, y = data["train"]
    for _ in range(epochs):
        for idx in torch.randperm(len(X), device=device).split(128):
            opt.zero_grad()
            loss_fn(model(X[idx]), y[idx]).backward()
            opt.step()
    model.eval()
    result = {"fold": fold, "seed": seed, "epochs": epochs}
    with torch.no_grad():
        for split in ("train", "val"):  # the demo never touches the test set
            Xs, ys = data[split]
            pred = model(Xs).argmax(1)
            result[f"{split}_bacc"] = float(balanced_accuracy_score(ys.cpu(), pred.cpu()))
    return result

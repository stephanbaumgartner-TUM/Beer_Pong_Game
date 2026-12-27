"""Task 7b, step 1: choose the settings by cross-validation and train the model.

Usage: python train_landing_model.py --root <project folder>
"""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from landing_model import LandingNet, build_samples, load_dataset, save_model

SEED = 0
TEST_SHARE = 0.3                    # 70/30 split by throws
FOLDS = 5
LEARNING_RATE = 0.01
MAX_EPOCHS = 1500
HIDDEN_CANDIDATES = [4, 8, 16]      # 46, 90 and 178 parameters
WEIGHT_DECAY_CANDIDATES = [1e-4, 1e-3, 1e-2]


def train(X, Y, hidden, weight_decay, epochs, X_val=None, Y_val=None):
    """Train with MSE loss and Adam. Return model, training and validation loss."""
    torch.manual_seed(SEED)
    X, Y = (torch.as_tensor(a, dtype=torch.float32) for a in (X, Y))
    model = LandingNet(hidden)
    model.set_normalization(X, Y)
    target = (Y - model.y_mean) / model.y_std
    if X_val is not None:
        X_val, Y_val = (torch.as_tensor(a, dtype=torch.float32) for a in (X_val, Y_val))
        target_val = (Y_val - model.y_mean) / model.y_std
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=weight_decay)
    loss_function = torch.nn.MSELoss()
    train_loss, val_loss = [], []
    for _ in range(epochs):
        if X_val is not None:
            with torch.no_grad():
                val_loss.append(loss_function(model(X_val), target_val).item())
        optimizer.zero_grad()
        loss = loss_function(model(X), target)
        loss.backward()
        optimizer.step()
        train_loss.append(loss.item())
    return model, np.array(train_loss), np.array(val_loss)


def mean_error_cm(model, X, Y):
    """Mean distance between predicted and measured landing position."""
    return float(np.linalg.norm(model.predict_cm(X) - Y, axis=1).mean())


def cross_validate(dataset, names, hidden, weight_decay):
    """Average loss curves over the folds. All frames of a throw stay together."""
    curves = []
    for fold in np.array_split(names, FOLDS):
        X, Y, _ = build_samples(dataset, [n for n in names if n not in fold])
        X_val, Y_val, _ = build_samples(dataset, fold)
        curves.append(train(X, Y, hidden, weight_decay, MAX_EPOCHS, X_val, Y_val)[1:])
    return np.mean(curves, axis=0)


def plot_loss(train_loss, val_loss, best_epoch, path, note):
    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    epochs = np.arange(1, len(train_loss) + 1)
    ax.plot(epochs, train_loss, color="#257de0", lw=2, label="Training")
    ax.plot(epochs, val_loss, color="#f47230", lw=2, label="Validation")
    ax.axvline(best_epoch, color="#666666", lw=1, ls="--", label=f"Chosen: {best_epoch} epochs")
    ax.set(xlabel="Epoch", ylabel="MSE (normalized)", yscale="log",
           title="Loss during training, mean of 5 folds" + note)
    ax.grid(color="#e7e7e7", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=200)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="project folder with data/ and results/")
    root = Path(parser.parse_args().root)
    out = root / "results" / "task7"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    # 1. Split by throws. The test throws are not used for any decision.
    dataset = load_dataset(root)
    names = np.random.default_rng(SEED).permutation(sorted(dataset)).tolist()
    n_test = round(TEST_SHARE * len(names))
    split = {"test": sorted(names[:n_test]), "train": sorted(names[n_test:])}
    print(f"{len(names)} throws: {len(split['train'])} training, {n_test} test")

    # 2. Choose network size, weight decay and number of epochs by cross-validation.
    table, curves = [], {}
    for hidden, decay in itertools.product(HIDDEN_CANDIDATES, WEIGHT_DECAY_CANDIDATES):
        curve = cross_validate(dataset, names[n_test:], hidden, decay)
        epochs = max(1, int(np.argmin(curve[1])))
        curves[hidden, decay] = curve
        table.append({"hidden": hidden, "parameters": 11 * hidden + 2, "weight_decay": decay,
                      "epochs": epochs, "validation_mse": curve[1][epochs]})
    table = pd.DataFrame(table).sort_values("validation_mse")
    table.to_csv(out / "task7_cross_validation.csv", index=False)
    print(table.to_string(index=False))
    best = table.iloc[0]
    hidden, decay, epochs = int(best.hidden), float(best.weight_decay), int(best.epochs)

    # 3. Final training on all training throws with the chosen settings.
    X, Y, _ = build_samples(dataset, split["train"])
    model, _, _ = train(X, Y, hidden, decay, epochs)
    X_test, Y_test, _ = build_samples(dataset, split["test"])
    settings = {"hidden": hidden, "parameters": 11 * hidden + 2, "weight_decay": decay,
                "learning_rate": LEARNING_RATE, "epochs": epochs, "seed": SEED,
                "simulated_data": (root / "SIMULATED_DATA.txt").exists()}
    save_model(model, out / "landing_model.pt", split, settings)
    summary = {"settings": settings, "split": split,
               "samples": {"train": len(X), "test": len(X_test)},
               "mean_error_cm": {"train": mean_error_cm(model, X, Y),
                                 "test": mean_error_cm(model, X_test, Y_test)}}
    (out / "task7_training_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["settings"]), json.dumps(summary["mean_error_cm"]))
    note = " (SIMULATED DATA)" if settings["simulated_data"] else ""
    plot_loss(*curves[hidden, decay], epochs, out / "figures" / "task7_training_loss.png", note)


if __name__ == "__main__":
    main()

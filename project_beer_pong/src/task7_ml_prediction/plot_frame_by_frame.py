"""Task 7b, step 2: show the frame-by-frame prediction for one example throw.

Usage: python plot_frame_by_frame.py --root <project folder> [--traj traj012]

Without --traj, the test throw with the median mean error is used, so the
example is typical and neither the best nor the worst case.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from landing_model import load_dataset, load_model, predict_frame_by_frame

BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#191919", "#e7e7e7"
FRAMES_CMAP = LinearSegmentedColormap.from_list("frames", ["#84b9f3", "#257de0", "#0e3d7e"])


def errors_cm(prediction, target):
    return np.hypot(prediction.x_pred_cm - target[0], prediction.y_pred_cm - target[1])


def choose_typical_throw(model, dataset, test_names):
    mean_error = {n: errors_cm(predict_frame_by_frame(model, dataset[n][0]), dataset[n][1]).mean()
                  for n in test_names}
    ranked = sorted(mean_error, key=mean_error.get)
    return ranked[len(ranked) // 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--traj", help="for example the throw used in task 6b")
    args = parser.parse_args()
    out = Path(args.root) / "results" / "task7"

    dataset = load_dataset(args.root)
    model, info = load_model(out / "landing_model.pt")
    name = args.traj or choose_typical_throw(model, dataset, info["split"]["test"])
    if name in info["split"]["train"]:
        print(f"WARNING: {name} was used for training, choose a test throw instead.")
    df, target = dataset[name]
    prediction = predict_frame_by_frame(model, df)
    prediction["error_cm"] = errors_cm(prediction, target)
    prediction.to_csv(out / f"task7_frame_by_frame_{name}.csv", index=False)

    fig = plt.figure(figsize=(10, 5), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.15, 1])
    ax_map = fig.add_subplot(grid[:, 0])
    ax_x = fig.add_subplot(grid[0, 1])
    ax_y = fig.add_subplot(grid[1, 1], sharex=ax_x)

    # Left: predictions on the target sheet, seen from above
    ax_map.add_patch(plt.Rectangle((-30, -30), 60, 60, fill=False, ec="#666666", lw=1))
    ax_map.plot(prediction.x_pred_cm, prediction.y_pred_cm, color="#c2c2c2", lw=1, zorder=1)
    points = ax_map.scatter(prediction.x_pred_cm, prediction.y_pred_cm, c=prediction.n_frames,
                            cmap=FRAMES_CMAP, s=45, ec="white", lw=0.8, zorder=2,
                            label="Predicted")
    ax_map.scatter(*target, marker="X", s=130, color=ORANGE, ec="white", zorder=3, label="Measured")
    fig.colorbar(points, ax=ax_map, label="Frames seen", shrink=0.7)
    ax_map.set(xlabel="x in cm", ylabel="y in cm (flight direction)", aspect="equal",
               title="Predicted landing position on the target sheet")
    ax_map.margins(0.08)
    ax_map.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))

    # Right: x and y over the number of frames
    for ax, column, value, label in [(ax_x, "x_pred_cm", target[0], "x in cm"),
                                     (ax_y, "y_pred_cm", target[1], "y in cm")]:
        ax.axhline(value, color=ORANGE, lw=2, label="Measured")
        ax.plot(prediction.n_frames, prediction[column], color=BLUE, lw=2, marker="o", ms=4,
                label="Predicted")
        low, high = ax.get_ylim()
        middle, half = (low + high) / 2, max((high - low) / 2, 5)
        ax.set(ylabel=label, ylim=(middle - half, middle + half))
        ax.grid(color=GRID, lw=0.6)
    ax_x.set_title("Prediction after each frame")
    ax_x.legend(frameon=False, ncol=2)
    ax_y.set_xlabel("Frames seen")
    for ax in (ax_map, ax_x, ax_y):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    note = " | SIMULATED DATA" if info["settings"]["simulated_data"] else ""
    fig.suptitle(f"ML-based prediction, {name}{note}", color=INK)
    fig.savefig(out / "figures" / f"task7_frame_by_frame_{name}.png", dpi=200)
    print(prediction.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

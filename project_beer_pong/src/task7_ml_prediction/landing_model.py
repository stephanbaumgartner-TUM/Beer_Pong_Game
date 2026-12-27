"""Task 7: ML model that predicts the landing position (x, y) of the ball.

Shared by training (7b), the example figure (7b), the evaluation (7c) and the
prediction on the new data sets (8c).

Input  : 8 features computed from all frames seen so far
Output : landing position x, y in cm, measured from the target center
Model  : 8 inputs -> hidden layer (tanh) -> 2 outputs (90 parameters with 8 neurons)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

# --- File format -------------------------------------------------------------
# Adapt these names if the team agrees on other column names (A4c, A2b).
COL_FRAME, COL_TIME = "frame", "t_s"
COLS_XYZ = ["x_cm", "y_cm", "z_cm"]
COL_TRAJ = "trajectory"
COLS_LANDING = ["x_cm", "y_cm"]

# --- Model input -------------------------------------------------------------
FEATURES = ["x", "y", "z", "vx", "vy", "vz", "t_seen", "n_frames"]
MIN_FRAMES = 3          # first prediction after three frames
GRAVITY = 981.0         # cm/s^2
BOUNCE_MAX_Z = 20.0     # a bounce is only searched for below this height in cm


def load_trajectory(path):
    """Read one trajectory. Frames without a detected ball (NaN) are dropped."""
    df = pd.read_csv(path).dropna(subset=[COL_TIME] + COLS_XYZ)
    return df.sort_values(COL_TIME).reset_index(drop=True)


def cut_after_landing(df):
    """Keep only the flight before the first bounce.

    A bounce is the first frame close to the table after which the ball rises
    again. This frame is dropped too, since it may already be after the bounce.
    """
    z = df[COLS_XYZ[2]].to_numpy()
    for i in range(1, len(z) - 1):
        lowest_point = z[i] < z[i - 1] and z[i] < z[i + 1]
        rises_again = z[i + 1:i + 4].max() > z[i] + 3.0    # clearly more than noise
        if z[i] < BOUNCE_MAX_Z and lowest_point and rises_again:
            return df.iloc[:i].reset_index(drop=True)
    return df


def load_dataset(root):
    """Return {trajectory name: (trajectory, measured landing position)}."""
    root = Path(root)
    landing = pd.read_csv(root / "data" / "landing_positions.csv").set_index(COL_TRAJ)
    dataset = {}
    folder = root / "results" / "task4" / "trajectories"
    for path in sorted(folder.glob("traj*_locations.csv")):
        name = path.name.split("_")[0]
        if name not in landing.index:
            print(f"{name}: no landing position, skipped")
            continue
        target = landing.loc[name, COLS_LANDING].to_numpy(dtype=float)
        df = cut_after_landing(load_trajectory(path))
        if np.isnan(target).any() or len(df) < MIN_FRAMES:
            print(f"{name}: incomplete, skipped")
            continue
        dataset[name] = (df, target)
    if not dataset:
        raise FileNotFoundError(f"No usable trajectories in {folder}")
    return dataset


def compute_features(df, n):
    """Compute the 8 features from the first n frames.

    x(t) and y(t) are fitted with a straight line, z(t) with a parabola whose
    curvature is fixed by gravity. All n frames contribute, so every new frame
    updates the estimated position and velocity. The time axis is shifted to the
    newest frame, so the intercept is the current position and the slope the
    current velocity.
    """
    t = df[COL_TIME].to_numpy()[:n]
    xyz = df[COLS_XYZ].to_numpy()[:n].copy()
    tau = t - t[-1]
    xyz[:, 2] += 0.5 * GRAVITY * tau**2          # remove gravity -> z is linear too
    design = np.column_stack([np.ones(n), tau])
    (position, velocity), *_ = np.linalg.lstsq(design, xyz, rcond=None)
    return np.concatenate([position, velocity, [t[-1] - t[0], n]])


def build_samples(dataset, names):
    """One sample per throw and number of seen frames n = MIN_FRAMES ... all."""
    X, Y, groups = [], [], []
    for name in names:
        df, target = dataset[name]
        for n in range(MIN_FRAMES, len(df) + 1):
            X.append(compute_features(df, n))
            Y.append(target)
            groups.append(name)
    return np.array(X), np.array(Y), np.array(groups)


class LandingNet(nn.Module):
    """Small feed-forward network. Normalization is stored inside the model."""

    def __init__(self, hidden=8):
        super().__init__()
        self.hidden = hidden
        self.net = nn.Sequential(nn.Linear(len(FEATURES), hidden), nn.Tanh(),
                                 nn.Linear(hidden, len(COLS_LANDING)))
        for name, size in [("x_mean", len(FEATURES)), ("x_std", len(FEATURES)),
                           ("y_mean", len(COLS_LANDING)), ("y_std", len(COLS_LANDING))]:
            self.register_buffer(name, torch.zeros(size))

    def set_normalization(self, X, Y):
        """Mean and standard deviation, computed from training data only."""
        self.x_mean, self.x_std = X.mean(0), X.std(0).clamp_min(1e-6)
        self.y_mean, self.y_std = Y.mean(0), Y.std(0).clamp_min(1e-6)

    def forward(self, X):
        """Physical features -> normalized landing position."""
        return self.net((X - self.x_mean) / self.x_std)

    def predict_cm(self, X):
        """Physical features -> landing position in cm."""
        with torch.no_grad():
            X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
            return (self(X) * self.y_std + self.y_mean).numpy()


def predict_frame_by_frame(model, df):
    """Simulate the real-time scenario: update the prediction with every frame."""
    rows = []
    for n in range(MIN_FRAMES, len(df) + 1):
        x, y = model.predict_cm(compute_features(df, n)[None])[0]
        rows.append({"n_frames": n, "t_seen_s": df[COL_TIME].iloc[n - 1] - df[COL_TIME].iloc[0],
                     "x_pred_cm": float(x), "y_pred_cm": float(y)})
    return pd.DataFrame(rows)


def save_model(model, path, split, settings):
    """Save weights, normalization, data split and settings in one file."""
    torch.save({"state": model.state_dict(), "hidden": model.hidden,
                "features": FEATURES, "split": split, "settings": settings}, path)


def load_model(path):
    """Return (model, stored information)."""
    info = torch.load(path, weights_only=True)
    if info["features"] != FEATURES:
        raise ValueError("The saved model was trained with other input features.")
    model = LandingNet(info["hidden"])
    model.load_state_dict(info["state"])
    return model.eval(), info

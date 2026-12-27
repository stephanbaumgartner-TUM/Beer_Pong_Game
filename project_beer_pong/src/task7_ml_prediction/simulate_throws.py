"""Create SIMULATED throws to test the task 7 code before the real data exist.

Do not use the results in the report and do not hand in this data.
Usage: python simulate_throws.py --root simulated
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 60
NOISE_CM = 1.0              # assumed error of the 3D ball position
LANDING_NOISE_CM = 0.5      # assumed error of the measured landing position
BALL_RADIUS = 2.0           # cm, height of the ball center at landing
DRAG = 0.00126              # 1/cm, from cw = 0.45, d = 4 cm, m = 2.7 g
GRAVITY = np.array([0.0, 0.0, -981.0])


def simulate_throw(rng):
    """Integrate a flight with air drag, then one bounce. Return (positions, landing)."""
    position = np.array([rng.normal(0, 8), rng.normal(-215, 8), rng.normal(35, 6)])
    aim = np.array([rng.uniform(-25, 25), rng.uniform(-25, 25), BALL_RADIUS])
    flight_time = rng.uniform(0.5, 0.7)
    velocity = (aim - position) / flight_time - 0.5 * GRAVITY * flight_time
    velocity[1] *= 1.15                         # roughly compensates the drag
    steps, dt = 20, 1 / FPS / 20
    frames, landing = [position.copy()], None
    while landing is None or len(frames) < landing_frame + 5:
        for _ in range(steps):
            velocity += (GRAVITY - DRAG * np.linalg.norm(velocity) * velocity) * dt
            position += velocity * dt
            if position[2] < BALL_RADIUS and velocity[2] < 0:
                velocity[2] *= -0.8
                if landing is None:
                    landing, landing_frame = position[:2].copy(), len(frames)
        frames.append(position.copy())
    return np.array(frames), landing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="simulated")
    parser.add_argument("--throws", type=int, default=30)
    args = parser.parse_args()
    root, rng = Path(args.root), np.random.default_rng(1)
    if (root / "data" / "landing_positions.csv").exists() and not (root / "SIMULATED_DATA.txt").exists():
        raise SystemExit("This folder contains real data. Choose another folder.")
    folder = root / "results" / "task4" / "trajectories"
    folder.mkdir(parents=True, exist_ok=True)
    (root / "data").mkdir(exist_ok=True)
    (root / "SIMULATED_DATA.txt").write_text("All data in this folder are simulated.\n")
    landings = []
    for i in range(1, args.throws + 1):
        xyz, landing = simulate_throw(rng)
        xyz = xyz + rng.normal(0, NOISE_CM, xyz.shape)
        frame = np.arange(len(xyz))
        pd.DataFrame({"frame": frame, "t_s": frame / FPS, "x_cm": xyz[:, 0], "y_cm": xyz[:, 1],
                      "z_cm": xyz[:, 2]}).round(4).to_csv(folder / f"traj{i:03d}_locations.csv", index=False)
        x, y = landing + rng.normal(0, LANDING_NOISE_CM, 2)
        landings.append({"trajectory": f"traj{i:03d}", "x_cm": round(x, 1), "y_cm": round(y, 1)})
    pd.DataFrame(landings).to_csv(root / "data" / "landing_positions.csv", index=False)


if __name__ == "__main__":
    main()

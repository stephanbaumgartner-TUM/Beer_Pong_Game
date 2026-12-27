# Task 7: ML-based prediction of the landing position

| File | Purpose |
| -- | -- |
| `landing_model.py` | Features, network, loading and saving, frame-by-frame prediction |
| `train_landing_model.py` | 7b: split, cross-validation, final training |
| `plot_frame_by_frame.py` | 7b: figure for one example throw |
| `simulate_throws.py` | Simulated throws for testing only, do not hand in |

## Run

    pip install torch numpy pandas matplotlib
    python train_landing_model.py --root <project folder>
    python plot_frame_by_frame.py --root <project folder> --traj traj012

`--traj` is optional. Without it, the test throw with the median mean error is shown.

## Input files

| File | Columns |
| -- | -- |
| `results/task4/trajectories/trajNNN_locations.csv` | `frame, t_s, x_cm, y_cm, z_cm` |
| `data/landing_positions.csv` | `trajectory, x_cm, y_cm` (trajectory as `traj001`) |

Other column names can be set at the top of `landing_model.py`. Units are cm and
seconds, the origin is the target center, y points in flight direction, z up.
Frames without a detection stay empty. Throws without a landing position are skipped.

## Output in `results/task7/`

- `landing_model.pt`: weights, normalization, data split, settings (reused in 7c and 8c)
- `task7_cross_validation.csv`: comparison of the tested settings
- `task7_training_summary.json`: chosen settings, split, training and test error
- `task7_frame_by_frame_trajNNN.csv` and `figures/`

## Test with simulated throws

    python simulate_throws.py --root simulated
    python train_landing_model.py --root simulated
    python plot_frame_by_frame.py --root simulated

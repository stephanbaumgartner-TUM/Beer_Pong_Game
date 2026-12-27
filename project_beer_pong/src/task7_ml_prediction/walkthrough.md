# Walkthrough: how the Task 7 landing prediction works

The code watches a ball fly and predicts where it will land. After three frames it makes
a first guess, and it updates that guess with every new frame.

> **All graphs and numbers here come from simulated throws** (`simulate_throws.py`, 30 throws).
> They show how the code behaves, not how good it is on our recordings. Do not use them in the report.

## 1. The big picture

```mermaid
flowchart TD
    A["3D trajectories from Task 4<br/>trajNNN_locations.csv"] --> C["Load and cut off at the bounce"]
    B["Measured landing positions<br/>landing_positions.csv"] --> C
    C --> D["Split by throw: 70 % training, 30 % test"]
    D -->|training throws| E["5-fold cross-validation<br/>chooses the settings"]
    E --> F["Final training on all training throws"]
    F --> G["landing_model.pt"]
    D -->|test throws| H["Prediction after every frame"]
    G --> H
    H --> I["Table and figure for one throw"]
```

| File | Role |
| --- | --- |
| `landing_model.py` | Shared parts: loading, features, network, prediction |
| `train_landing_model.py` | Chooses the settings, trains and saves the model |
| `plot_frame_by_frame.py` | Shows the prediction for one throw |
| `simulate_throws.py` | Creates fake throws for testing |

Units are cm and seconds. The origin is the target center, y points in flight direction, z points up.

## 2. Cut the trajectory at the bounce

*`load_trajectory` and `cut_after_landing` in `landing_model.py`*

Frames without a detected ball are removed. Then the code looks for the first bounce, because
only the flight before it helps to predict the landing. A frame counts as the bounce if:

- it is lower than the frame before and the frame after,
- it is below 20 cm, and
- the ball rises more than 3 cm above it within the next three frames.

The bounce frame is dropped too, since the ball may already have hit the table by then.

![Side view of a throw with the bounce removed](walkthrough_figures/1_bounce_cut.png)

## 3. Turn the frames into 8 numbers

*`compute_features` in `landing_model.py`*

The network needs a fixed number of inputs, but the number of frames grows during the throw.
So all frames seen so far are summarized in 8 features:

| Feature | Meaning |
| --- | --- |
| `x`, `y`, `z` | Estimated current position |
| `vx`, `vy`, `vz` | Estimated current velocity |
| `t_seen` | Time since the first frame |
| `n_frames` | Number of frames seen |

Position and velocity come from a line fitted through **all** frames seen so far, which averages
out measurement noise. Time is counted from the newest frame (τ = 0 now, negative before), so the
line's value at τ = 0 is the current position and its slope is the current velocity.

This works directly for x and y. Height follows a parabola, so the code first adds ½·g·τ²
to remove gravity. What remains is close to a straight line:

![Height before and after removing gravity](walkthrough_figures/2_feature_fit.png)

The fit ignores air drag. The network can learn to correct for that from the data.

## 4. Build the training samples

*`build_samples` in `landing_model.py`*

Each throw gives many samples: one for the first 3 frames, one for the first 4, and so on.
All of them have the same answer, the measured landing position. This teaches the network to
predict from both short and long observations. In the simulated run, 21 training throws gave
713 samples.

Samples from one throw are very similar, so they always stay together: a throw is entirely in
training or entirely in test. Otherwise the test error would look better than it really is.

## 5. The network

*`LandingNet` in `landing_model.py`*

```mermaid
flowchart LR
    A["8 features"] --> B["Normalize"]
    B --> C["Hidden layer<br/>4, 8 or 16 neurons, tanh"]
    C --> D["2 outputs"]
    D --> E["Convert back to cm"]
    E --> F["Landing position x, y"]
```

Normalizing puts all inputs on a similar scale. The mean and standard deviation come from
training data only and are saved with the model. The network is small on purpose,
because there are only a few throws to learn from.

## 6. Choose the settings and train

*`train_landing_model.py`*

Nine combinations are tested: 4, 8 or 16 neurons, each with weight decay 0.0001, 0.001 or 0.01
(weight decay keeps the weights small and so limits overfitting).

For each combination, the training throws are divided into 5 groups. The network trains on four
groups and is checked on the fifth, until each group has been the check once. The combination and
number of epochs with the lowest average validation loss win. The final model is then trained
on all training throws. The test throws play no part in these choices.

![Training and validation loss](walkthrough_figures/3_training_loss.png)

Training loss keeps falling, but validation loss rises again after about 200 epochs. From there
the network memorizes the training throws instead of learning a general rule, so training stops
at the dashed line.

The simulated run chose 16 neurons (178 parameters), weight decay 0.0001 and 200 epochs.
Real data may lead to a different choice.

## 7. Predict frame by frame

*`predict_frame_by_frame` in `landing_model.py`, figure from `plot_frame_by_frame.py`*

The trained model now replays a throw as if it were live: 3 frames, predict, 4 frames, predict, and so on.
Without `--traj`, the script picks the test throw with the median error, so the example is typical.

![Frame-by-frame prediction for one throw](walkthrough_figures/4_frame_by_frame.png)

Left: the target sheet from above, with darker dots for later predictions. Right: x and y after
each frame. For this throw the prediction is stable but stays about 5 to 8 cm away from the
measured point, so more frames do not help every throw.

Across all 9 test throws, the average error does fall as more frames arrive:

![Error over the number of frames seen](walkthrough_figures/5_error_over_frames.png)

| Simulated data | Mean error |
| --- | --- |
| Test, after 3 frames | 13.3 cm |
| Test, after 15 frames | 6.1 cm |
| Test, after 31 frames | 4.7 cm |
| Test, all samples | 6.8 cm |
| Training, all samples | 3.1 cm |
| For comparison: always guessing the average training landing position | 16.7 cm |

The graph ends at 31 frames because the shortest test throw has only 31. The test error is about twice
the training error, so some overfitting remains. With only 9 test throws, these values are rough.

## 8. Run it yourself

Run these commands in this folder (`src/task7_ml_prediction/`):

```bash
pip install torch numpy pandas matplotlib
python simulate_throws.py --root simulated
python train_landing_model.py --root simulated
python plot_frame_by_frame.py --root simulated
```

Training took about 4 minutes on a laptop. Do not commit the `simulated/` folder. For real data, skip the simulation and use the
project folder as `--root` (`--root ../..` from here). This needs filled-in landing positions (the file currently has
only a header) and the trajectories from Task 4.

Results are written to `<root>/results/task7/`:

| File | Content |
| --- | --- |
| `landing_model.pt` | Trained model with normalization, split and settings |
| `task7_cross_validation.csv` | All nine tested combinations |
| `task7_training_summary.json` | Chosen settings, split and errors |
| `task7_frame_by_frame_trajNNN.csv` | Prediction and error after each frame |
| `figures/` | Loss curve and frame-by-frame figure |

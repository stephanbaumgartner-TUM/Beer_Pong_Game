"""Calibrate both cameras (intrinsic parameters) from the chosen calibration frames.

Purpose : determine focal length, principal point and lens distortion with Zhang's
          method (cv2.calibrateCamera). Uses the 121 chessboard corners and the corners
          of the six ArUco markers, because the markers reach further to the right edge
          of the image than the chessboard. The printed sheet is not perfectly flat (a few
          mm), so its true shape is estimated together with the camera
          (cv2.calibrateCameraRO). The camera poses for the throws (extrinsic parameters)
          are NOT part of this script.
Subtask : 4a
Input   : results/task4/calibration_frames/camK/*.png (task4a_extract_calibration_frames.py)
          data/reference_points.csv (measured marker centres)
Output  : results/task4/task4a_camK_intrinsics.json   camera matrix, distortion, quality
          results/task4/task4a_camK_residuals.png     reprojection errors in the image
          results/task4/task4a_target_shape.csv       height of the sheet, seen by each camera
Run     : python -m src.task4_calibration_3d.task4a_calibrate_cameras
          Existing results are only replaced with --overwrite.
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.common.paths import CAMERAS, PROJECT_ROOT, REFERENCE_POINTS, results_dir
from src.task4_calibration_3d.task4a_extract_calibration_frames import (
    IMAGE_SIZE, PATTERN, SQUARE_CM, find_corners, frames_dir)

# --- parameters -------------------------------------------------------------
MARKER_CM = 15.0                    # side length of one ArUco marker
MARKER_DICTIONARY = cv2.aruco.DICT_4X4_50
# Distortion model: only k1. With the real shape of the sheet, k2, k3, p1 and p2 do not
# improve the error in unseen frames, and fewer terms are safer at the right edge of the
# image, where no points lie.
FLAGS = cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
FOLDS = 5                           # cross-validation: calibrate on 4/5, test on 1/5
RESAMPLES = 30                      # repeated calibrations for the uncertainty
ARROW_SCALE = 40                    # residuals are drawn this many times longer


@dataclass
class View:
    """All points found in one frame."""
    name: str
    index: np.ndarray               # (n,) which point of target_points()
    image: np.ndarray               # (n, 2) pixels


def intrinsics_file(camera: int) -> Path:
    return results_dir(4) / f"task4a_cam{camera}_intrinsics.json"


def residuals_file(camera: int) -> Path:
    return results_dir(4) / f"task4a_cam{camera}_residuals.png"


def shape_file() -> Path:
    return results_dir(4) / "task4a_target_shape.csv"


# --- points on the printed sheet --------------------------------------------
N_BOARD = PATTERN[0] * PATTERN[1]


def target_points() -> np.ndarray:
    """All points in cm as drawn: 121 board corners, then 4 corners for marker 0, 1, 2, ...

    The origin M is the centre of the board, z points upwards.
    """
    cols, rows = PATTERN
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * SQUARE_CM
    board = np.c_[grid - grid.mean(axis=0), np.zeros(N_BOARD)]
    offsets = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]]) * MARKER_CM / 2    # OpenCV order
    with open(REFERENCE_POINTS, newline="", encoding="utf-8") as file:
        centres = {int(row["point"].removeprefix("aruco_")): [float(row[k]) for k in ("x_cm", "y_cm", "z_cm")]
                   for row in csv.DictReader(file) if row["point"].startswith("aruco_")}
    return np.vstack([board] + [np.array(centres[i]) + offsets for i in range(len(centres))]).astype(np.float32)


def board_orders() -> list[np.ndarray]:
    """The 8 ways to number a square grid. The board looks the same from all sides."""
    index = np.arange(PATTERN[0] * PATTERN[1]).reshape(PATTERN[1], PATTERN[0])
    return [np.rot90(grid, k).ravel() for grid in (index, index[:, ::-1]) for k in range(4)]


# --- measuring one frame ----------------------------------------------------
def read_view(path: Path, target: np.ndarray) -> View:
    gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    corners = find_corners(gray)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(MARKER_DICTIONARY), parameters)
    found, ids, _ = detector.detectMarkers(gray)
    markers = {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), found)
                                      if N_BOARD + 4 * i < len(target)}
    if corners is None or not markers:
        sys.exit(f"{path.name}: chessboard or markers not found")
    index = np.concatenate([np.arange(N_BOARD)] + [N_BOARD + 4 * i + np.arange(4) for i in sorted(markers)])
    marker_image = np.vstack([markers[i] for i in sorted(markers)])

    # the markers tell which way round the board lies: keep the numbering that fits both
    flat = target[index][:, None, :2]
    best_error, best_image = np.inf, None
    for order in board_orders():
        image = np.vstack([corners[order], marker_image]).astype(np.float32)
        homography, _ = cv2.findHomography(flat, image)
        error = np.linalg.norm(cv2.perspectiveTransform(flat, homography)[:, 0] - image, axis=1).mean()
        if error < best_error:
            best_error, best_image = error, image
    return View(path.stem, index, best_image)


# --- calibration ------------------------------------------------------------
def align(shape: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Move, turn and scale the estimated shape so that it fits the drawing best."""
    a, b = shape - shape.mean(axis=0), target - target.mean(axis=0)
    u, s, vt = np.linalg.svd(a.T @ b)
    sign = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    scale = (s * sign).sum() / (a ** 2).sum()
    return (scale * a @ (u * sign @ vt) + target.mean(axis=0)).astype(np.float32)


def calibrate(views: list[View], target: np.ndarray):
    """Return camera matrix, distortion, board pose of every frame and the shape of the sheet."""
    # 1. shape of the sheet, needs frames in which every point was found
    complete = [v for v in views if len(v.index) == len(target)]
    result = cv2.calibrateCameraRO([target] * len(complete), [v.image for v in complete], IMAGE_SIZE,
                                   PATTERN[0] - 1, None, None, flags=FLAGS)
    matrix, distortion, shape = result[1], result[2], align(result[5].reshape(-1, 3), target)
    # 2. final calibration with this shape and all frames
    _, matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
        [shape[v.index] for v in views], [v.image for v in views], IMAGE_SIZE, matrix, distortion,
        flags=FLAGS | cv2.CALIB_USE_INTRINSIC_GUESS)
    return matrix, distortion, list(zip(rvecs, tvecs)), shape


def calibrate_many(samples: list[list[View]], target: np.ndarray) -> list:
    """Several independent calibrations at the same time (OpenCV releases the Python lock)."""
    with ThreadPoolExecutor(max_workers=max(1, cv2.getNumberOfCPUs() // 3)) as pool:
        return list(pool.map(lambda views: calibrate(views, target), samples))


def residuals(view: View, shape, matrix, distortion, pose) -> np.ndarray:
    """Measured minus predicted pixel positions."""
    projected, _ = cv2.projectPoints(shape[view.index], *pose, matrix, distortion)
    return view.image - projected.reshape(-1, 2)


def rms(errors: np.ndarray) -> float:
    return float(np.sqrt((errors ** 2).sum(axis=1).mean()))


def cross_validation(views: list[View], target: np.ndarray) -> float:
    """RMS error in frames that were not used for the calibration (only their pose is fitted)."""
    training = [[v for i, v in enumerate(views) if i % FOLDS != fold] for fold in range(FOLDS)]
    errors = []
    for fold, (matrix, distortion, _, shape) in enumerate(calibrate_many(training, target)):
        for view in views[fold::FOLDS]:
            _, rvec, tvec = cv2.solvePnP(shape[view.index], view.image, matrix, distortion)
            errors.append(residuals(view, shape, matrix, distortion, (rvec, tvec)))
    return rms(np.vstack(errors))


def parameter_vector(matrix, distortion) -> np.ndarray:
    return np.r_[matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2], distortion.ravel()[:5]]


def uncertainty(views: list[View], target: np.ndarray) -> np.ndarray:
    """Standard deviation of all parameters when the frames are drawn again and again."""
    random = np.random.default_rng(0)
    samples = [[views[i] for i in random.integers(0, len(views), len(views))] for _ in range(RESAMPLES)]
    runs = [parameter_vector(matrix, distortion) for matrix, distortion, _, _ in calibrate_many(samples, target)]
    return np.std(runs, axis=0)


# --- output -----------------------------------------------------------------
def draw_residuals(camera: int, views: list[View], errors: list[np.ndarray]) -> None:
    """Every point with its enlarged error: blue = chessboard, orange = marker."""
    image = np.full((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), 255, np.uint8)
    for view, error in zip(views, errors):
        for start, delta, marker in zip(view.image, error, view.index >= N_BOARD):
            colour = (48, 114, 244) if marker else (224, 125, 37)
            begin = tuple(int(round(float(c))) for c in start)
            end = tuple(int(round(float(c))) for c in start + ARROW_SCALE * delta)
            cv2.line(image, begin, end, colour, 1, cv2.LINE_AA)
            cv2.circle(image, begin, 3, colour, -1, cv2.LINE_AA)
    cv2.line(image, (1500, 1040), (1500 + ARROW_SCALE * 2, 1040), (60, 60, 60), 3)
    cv2.putText(image, "= 2 px Fehler", (1595, 1050), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 60, 60), 2, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (IMAGE_SIZE[0] - 1, IMAGE_SIZE[1] - 1), (60, 60, 60), 2)
    residuals_file(camera).write_bytes(cv2.imencode(".png", image)[1].tobytes())


def write_shape(target: np.ndarray, shapes: dict[int, np.ndarray]) -> None:
    """Height of every point above the mean plane, estimated separately by each camera."""
    with open(shape_file(), "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["point", "x_cm", "y_cm"] + [f"height_cam{c}_mm" for c in shapes])
        for i, (x, y, _) in enumerate(target):
            name = f"board_{i:03d}" if i < N_BOARD else f"aruco_{(i - N_BOARD) // 4}_corner{(i - N_BOARD) % 4}"
            writer.writerow([name, f"{x:g}", f"{y:g}"] + [f"{10 * s[i, 2]:.2f}" for s in shapes.values()])


def process_camera(camera: int) -> tuple[str, np.ndarray]:
    cv2.setNumThreads(1)    # the calibrations themselves run in parallel
    paths = sorted(frames_dir(camera).glob(f"calib_cam{camera}_frame*.png"))
    if not paths:
        sys.exit(f"no frames for cam{camera}. Run task4a_extract_calibration_frames first.")
    target = target_points()
    views = [read_view(path, target) for path in paths]
    matrix, distortion, poses, shape = calibrate(views, target)
    errors = [residuals(v, shape, matrix, distortion, pose) for v, pose in zip(views, poses)]
    everything = np.vstack(errors)
    is_marker = np.concatenate([v.index >= N_BOARD for v in views])
    points = np.vstack([v.image for v in views])
    test_rms = cross_validation(views, target)
    spread = uncertainty(views, target)

    names = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]
    result = {
        "camera": camera,
        "image_size": IMAGE_SIZE,
        "camera_matrix": matrix.tolist(),
        "distortion_k1_k2_p1_p2_k3": distortion.ravel()[:5].tolist(),
        "std_from_resampling": dict(zip(names, spread.tolist())),
        "rms_px": rms(everything),
        "rms_chessboard_px": rms(everything[~is_marker]),
        "rms_markers_px": rms(everything[is_marker]),
        "rms_unseen_frames_px": test_rms,
        "points_x_range_px": [float(points[:, 0].min()), float(points[:, 0].max())],
        "points_y_range_px": [float(points[:, 1].min()), float(points[:, 1].max())],
        "frames": {v.name: rms(e) for v, e in zip(views, errors)},
    }
    intrinsics_file(camera).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    draw_residuals(camera, views, errors)
    values = parameter_vector(matrix, distortion)
    lines = [f"cam{camera}: {len(views)} frames, {len(points)} points, RMS {result['rms_px']:.2f} px "
             f"(chessboard {result['rms_chessboard_px']:.2f}, markers {result['rms_markers_px']:.2f}), "
             f"unseen frames {test_rms:.2f} px"]
    lines += [f"  {n:3s} {v:10.4f} +- {s:.4f}" for n, v, s in zip(names, values, spread)]
    return "\n".join(lines), shape


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate the cameras (task 4a, intrinsic parameters).")
    parser.add_argument("--overwrite", action="store_true", help="replace the results of an earlier run")
    args = parser.parse_args()
    old = [p for p in [shape_file()] + [f(c) for c in CAMERAS for f in (intrinsics_file, residuals_file)] if p.exists()]
    if old and not args.overwrite:
        sys.exit(f"{old[0].relative_to(PROJECT_ROOT)} already exists. Run again with --overwrite to replace it.")
    with ProcessPoolExecutor(max_workers=len(CAMERAS)) as pool:
        results = dict(zip(CAMERAS, pool.map(process_camera, CAMERAS)))
    shapes = {camera: shape for camera, (_, shape) in results.items()}
    write_shape(target_points(), shapes)
    for summary, _ in results.values():
        print(summary)
    heights = [10 * s[:, 2] for s in shapes.values()]
    print(f"sheet: {min(h.min() for h in heights):.1f} to {max(h.max() for h in heights):.1f} mm, "
          f"the two cameras differ by {np.sqrt(np.mean((heights[0] - heights[1]) ** 2)):.1f} mm (RMS)")


if __name__ == "__main__":
    main()

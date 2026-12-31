"""Determine position and viewing direction of both cameras (extrinsic parameters).

Purpose : find for every throw where each camera stood and where it looked. The target
          sheet with the chessboard and the six ArUco markers lies on the table during
          the throws. Its 145 points are known in cm, so one image is enough
          (cv2.solvePnP). One pose per throw and not one for all, because camera 2 turned
          slowly during the session (more than 20 px in the image).
Subtask : 4a
Input   : data/frames/trajNNN/camK/*.png (one image per throw and camera)
          results/task4/task4a_camK_intrinsics.json, task4a_target_shape.csv
          (task4a_calibrate_cameras.py)
          data/reference_points.csv (markers, table corners, tape measure positions)
Output  : results/task4/task4a_camera_parameters.json   all parameters, input for the 3D points
          results/task4/task4a_camera_poses.csv         one row per throw and camera
          results/task4/task4a_camK_pose_check.png      known points drawn into one image
Run     : python -m src.task4_calibration_3d.task4a_estimate_camera_poses
          If the frames are stored somewhere else: --frames "path/to/frames"
          Existing results are only replaced with --overwrite.

The parameters belong to the images in data/frames/ as they are stored, also for camera 2
(upright, 1080 x 1920). Pixel positions of the labels can be used without turning them.
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.common.paths import CAMERAS, FRAMES, PROJECT_ROOT, REFERENCE_POINTS, frame_path, results_dir
from src.task4_calibration_3d.task4a_calibrate_cameras import intrinsics_file, read_view, rms, shape_file, target_points
from src.task4_calibration_3d.task4a_extract_calibration_frames import IMAGE_SIZE

# --- parameters -------------------------------------------------------------
FRAME_IDS = (0, 5, 10, 15, 20)      # the first image in which the whole sheet is found is used
UPRIGHT_CAMERA = 2                  # its frames are stored turned by 90 degrees clockwise
MAX_RMS_PX = 1.0                    # a larger error means that something is wrong
CHECK_POINTS = ("M1", "M2", "M3", "M4", "table_front_left", "table_front_right", "table_back_right",
                "table_back_left")  # not used for the pose, so they are an independent check


def parameters_file() -> Path:
    return results_dir(4) / "task4a_camera_parameters.json"


def poses_file() -> Path:
    return results_dir(4) / "task4a_camera_poses.csv"


def check_file(camera: int) -> Path:
    return results_dir(4) / f"task4a_cam{camera}_pose_check.png"


# --- input ------------------------------------------------------------------
def load_intrinsics(camera: int) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Camera matrix, distortion and image size (width, height) for the images in data/frames/."""
    data = json.loads(intrinsics_file(camera).read_text(encoding="utf-8"))
    matrix, distortion = np.array(data["camera_matrix"]), np.array(data["distortion_k1_k2_p1_p2_k3"])
    width, height = IMAGE_SIZE
    if camera != UPRIGHT_CAMERA:
        return matrix, distortion, (width, height)
    # Calibrated lying, stored upright: a pixel (u, v) moves to (height - 1 - v, u).
    if distortion[2:4].any():
        sys.exit("turning the image is only implemented without tangential distortion (p1 = p2 = 0)")
    fx, fy, cx, cy = matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]
    return np.array([[fy, 0, height - 1 - cy], [0, fx, cx], [0, 0, 1]]), distortion, (height, width)


def load_sheet() -> np.ndarray:
    """All 145 points in cm. The height is the mean of what both cameras measured."""
    with open(shape_file(), newline="", encoding="utf-8") as file:
        heights = [np.mean([float(row[f"height_cam{c}_mm"]) for c in CAMERAS]) / 10 for row in csv.DictReader(file)]
    points = target_points().astype(float)
    points[:, 2] = heights
    return points


def load_reference_points() -> dict[str, np.ndarray]:
    with open(REFERENCE_POINTS, newline="", encoding="utf-8") as file:
        return {row["point"]: np.array([float(row[k]) for k in ("x_cm", "y_cm", "z_cm")]) for row in csv.DictReader(file)}


def frame_file(folder: Path, trajectory: int, camera: int, frame: int) -> Path:
    return folder / frame_path(trajectory, camera, frame).relative_to(FRAMES)


# --- pose of one camera in one throw ----------------------------------------
def estimate_pose(job: tuple[Path, int, int]) -> dict:
    """Find the sheet in one image and compute where the camera is."""
    folder, trajectory, camera = job
    cv2.setNumThreads(1)            # the throws themselves run in parallel
    sheet = load_sheet()
    for frame in FRAME_IDS:
        path = frame_file(folder, trajectory, camera, frame)
        if not path.is_file():
            continue
        try:
            view = read_view(path, target_points())
        except SystemExit:          # sheet covered in this image, try the next one
            continue
        if len(view.index) == len(sheet):
            break
    else:
        sys.exit(f"traj{trajectory:03d} cam{camera}: no image with the whole sheet in frames {FRAME_IDS}")

    matrix, distortion, _ = load_intrinsics(camera)
    points = sheet[view.index]
    _, rvec, tvec = cv2.solvePnP(points, view.image.astype(float), matrix, distortion)
    projected = cv2.projectPoints(points, rvec, tvec, matrix, distortion)[0].reshape(-1, 2)
    rotation = cv2.Rodrigues(rvec)[0]
    return {
        "trajectory": trajectory,
        "camera": camera,
        "frame": frame,
        "rotation": rotation,
        "translation": tvec.ravel(),
        "position": (-rotation.T @ tvec).ravel(),
        "direction": rotation[2],   # optical axis in world coordinates
        "rms": rms(view.image - projected),
        "image": view.image,
    }


# --- output -----------------------------------------------------------------
def write_parameters(poses: list[dict]) -> None:
    """Same names as in the calibration.json of the given test sets, but one pose per throw."""
    result = {
        "units": "cm for all lengths, pixels for image coordinates",
        "world_frame": "origin M = centre of the target sheet, x to the right and y along the flight direction, z up",
        "projection_model": "camera point = R * world point + t; OpenCV distortion [k1, k2, p1, p2, k3]; "
                            "P = K [R|t] gives undistorted pixels",
        "images": "pixels of the images in data/frames/ as stored (cam2 upright, 1080 x 1920)",
        "cameras": {},
    }
    for camera in CAMERAS:
        matrix, distortion, (width, height) = load_intrinsics(camera)
        result["cameras"][f"cam{camera}"] = {
            "image_width": width,
            "image_height": height,
            "K": matrix.tolist(),
            "dist": distortion.tolist(),
            "throws": {f"traj{p['trajectory']:03d}": {
                "R_world_to_cam": p["rotation"].tolist(),
                "t_world_to_cam_cm": p["translation"].tolist(),
                "P": (matrix @ np.c_[p["rotation"], p["translation"]]).tolist(),
                "camera_centre_world_cm": p["position"].tolist(),
            } for p in poses if p["camera"] == camera},
        }
    parameters_file().write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


def image_shift(poses: list[dict]) -> np.ndarray:
    """How far the sheet moved in the image since the first throw, in pixels (x, y)."""
    return np.array([np.median(p["image"] - poses[0]["image"], axis=0) for p in poses])


def write_poses(poses: list[dict]) -> None:
    with open(poses_file(), "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["trajectory", "camera", "frame", "x_cm", "y_cm", "z_cm", "view_x", "view_y", "view_z",
                         "rms_px", "shift_x_px", "shift_y_px"])
        for camera in CAMERAS:
            own = [p for p in poses if p["camera"] == camera]
            for p, shift in zip(own, image_shift(own)):
                writer.writerow([p["trajectory"], camera, p["frame"], *(f"{v:.2f}" for v in p["position"]),
                                 *(f"{v:.4f}" for v in p["direction"]), f"{p['rms']:.3f}", *(f"{v:.2f}" for v in shift)])


def draw_check(folder: Path, pose: dict, reference: dict[str, np.ndarray]) -> None:
    """Draw table, point markers and axes. Everything next to the table is white (no people in Git)."""
    camera = pose["camera"]
    matrix, distortion, _ = load_intrinsics(camera)

    def project(points) -> np.ndarray:
        rvec = cv2.Rodrigues(pose["rotation"])[0]
        pixels = cv2.projectPoints(np.array(points, float), rvec, pose["translation"], matrix, distortion)[0]
        return np.round(pixels.reshape(-1, 2)).astype(int)

    path = frame_file(folder, pose["trajectory"], camera, pose["frame"])
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    table = project([reference[name] for name in CHECK_POINTS[4:]])
    mask = cv2.fillConvexPoly(np.zeros(image.shape[:2], np.uint8), table, 255)
    mask = cv2.dilate(mask, np.ones((25, 25), np.uint8))
    image[mask == 0] = 255
    cv2.polylines(image, [table], True, (0, 140, 255), 2, cv2.LINE_AA)
    for name, point in zip(CHECK_POINTS[:4], project([reference[name] for name in CHECK_POINTS[:4]])):
        cv2.drawMarker(image, tuple(map(int, point)), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(image, name, (int(point[0]) + 14, int(point[1]) - 8), 0, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    origin, *ends = project([[0, 0, 0], [25, 0, 0], [0, 25, 0], [0, 0, 25]])
    for end, name, colour in zip(ends, "xyz", ((0, 0, 230), (0, 150, 0), (230, 80, 0))):
        cv2.arrowedLine(image, tuple(map(int, origin)), tuple(map(int, end)), colour, 4, cv2.LINE_AA, tipLength=0.12)
        cv2.putText(image, name, (int(end[0]) + 8, int(end[1]) - 8), 0, 1.0, colour, 3, cv2.LINE_AA)
    low = np.maximum(np.minimum(table.min(axis=0), np.min(ends, axis=0)) - 40, 0)
    high = np.maximum(table.max(axis=0), np.max(ends, axis=0)) + 40
    check_file(camera).write_bytes(cv2.imencode(".png", image[low[1]:high[1], low[0]:high[0]])[1].tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate the camera poses (task 4a, extrinsic parameters).")
    parser.add_argument("--frames", type=Path, default=FRAMES, help="folder with trajNNN/camK/ (default: data/frames)")
    parser.add_argument("--overwrite", action="store_true", help="replace the results of an earlier run")
    args = parser.parse_args()
    old = [p for p in [parameters_file(), poses_file()] + [check_file(c) for c in CAMERAS] if p.exists()]
    if old and not args.overwrite:
        sys.exit(f"{old[0].relative_to(PROJECT_ROOT)} already exists. Run again with --overwrite to replace it.")
    throws = sorted(int(p.name.removeprefix("traj")) for p in args.frames.glob("traj[0-9][0-9][0-9]") if p.is_dir())
    if not throws:
        sys.exit(f"no throws (traj001, ...) in {args.frames}. Give the folder with --frames.")

    with ProcessPoolExecutor(max_workers=max(1, cv2.getNumberOfCPUs() // 2)) as pool:
        poses = list(pool.map(estimate_pose, [(args.frames, t, c) for c in CAMERAS for t in throws]))
    bad = [p for p in poses if p["rms"] > MAX_RMS_PX]
    if bad:
        sys.exit("error too large, nothing written: "
                 + ", ".join(f"traj{p['trajectory']:03d} cam{p['camera']} {p['rms']:.1f} px" for p in bad))

    reference = load_reference_points()
    write_parameters(poses)
    write_poses(poses)
    for camera in CAMERAS:
        own = [p for p in poses if p["camera"] == camera]
        draw_check(args.frames, own[0], reference)
        positions = np.array([p["position"] for p in own])
        mean, tape = positions.mean(axis=0), reference[f"cam{camera}"]
        print(f"cam{camera}: {len(own)} throws, RMS {np.mean([p['rms'] for p in own]):.2f} px "
              f"(max {max(p['rms'] for p in own):.2f})")
        print(f"  position {mean.round(1)} cm, range over all throws {np.ptp(positions, axis=0).round(1)} cm")
        print(f"  tape measure {tape} cm, difference {(mean - tape).round(1)} cm")
        print(f"  sheet moved in the image by up to {np.ptp(image_shift(own), axis=0).max():.1f} px")


if __name__ == "__main__":
    main()

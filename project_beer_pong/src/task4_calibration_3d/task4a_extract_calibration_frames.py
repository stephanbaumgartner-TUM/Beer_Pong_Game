"""Pick about 25 good chessboard frames per camera for the camera calibration.

Purpose : read every STEP-th frame of the handheld calibration video, keep the
          frames that are sharp and show all 11 x 11 inner chessboard corners,
          and choose about 25 of them that are spread over time, over the image
          area and over different board tilts. The calibration itself
          (cv2.calibrateCamera, Zhang) is a separate step.
Subtask : 4a
Input   : data/calibration/cam1/ and cam2/ (videos named in VIDEOS below)
Output  : results/task4/calibration_frames/camK/calib_camK_frameNNNNN.png  (not in Git)
          results/task4/task4a_calib_camK_frames.csv       one row per frame read
          results/task4/task4a_calib_camK_coverage.png     corners of all chosen frames
Run     : python -m src.task4_calibration_3d.task4a_extract_calibration_frames
          Existing results are only replaced with --overwrite.
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.common.paths import CALIBRATION, CAMERAS, PROJECT_ROOT, results_dir

# --- parameters -------------------------------------------------------------
VIDEOS = {
    1: "cam1_calibration_run3_moving_arround.MP4",
    2: "cam2_calibration_run3_moving_arround.MP4",
}
STEP = 30                           # read every 30th frame (0.25 s at 120 fps)
N_SELECT = 25                       # frames to choose per camera
# Lower limit for the variance of the Laplacian (whole image). It differs per camera
# because the value also depends on brightness; cam2 is much darker than cam1.
SHARPNESS_MIN = {1: 150.0, 2: 90.0}
MIN_GAP_S = 0.5                     # minimum time between two chosen frames

PATTERN = (11, 11)                  # inner corners of the 12 x 12 board
SQUARE_CM = 5.0                     # size of one square
IMAGE_SIZE = (1920, 1080)           # width, height
SEARCH_SCALE = 0.5                  # the board is searched on a smaller image first

GRID = (16, 9)                      # cells used to measure the image coverage
FOCAL_GUESS_PX = 1000.0             # rough value, only used to compare board tilts
WEIGHT_COVERAGE = 1.0               # selection: newly covered image area
WEIGHT_POSE = 0.5                   # selection: difference to the frames already chosen


@dataclass
class Frame:
    """One frame that was read from the video."""
    number: int                         # frame number in the original video, starts at 0
    sharpness: float
    corners: np.ndarray | None = None   # (121, 2) pixel positions, None: board not found
    png: bytes | None = None            # encoded image, only kept if the board was found
    selected: bool = False


def frames_dir(camera: int) -> Path:
    return results_dir(4) / "calibration_frames" / f"cam{camera}"


def frame_file(camera: int, number: int) -> Path:
    return frames_dir(camera) / f"calib_cam{camera}_frame{number:05d}.png"


def csv_file(camera: int) -> Path:
    return results_dir(4) / f"task4a_calib_cam{camera}_frames.csv"


def coverage_file(camera: int) -> Path:
    return results_dir(4) / f"task4a_calib_cam{camera}_coverage.png"


# --- measuring one frame ----------------------------------------------------
def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian: high for sharp images, low for blurred ones."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def find_corners(gray: np.ndarray) -> np.ndarray | None:
    """All 121 inner corners in full-resolution pixels, or None."""
    small = cv2.resize(gray, None, fx=SEARCH_SCALE, fy=SEARCH_SCALE, interpolation=cv2.INTER_AREA)
    found, corners = cv2.findChessboardCornersSB(small, PATTERN, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if found:
        # pixel centres: x_full + 0.5 = (x_small + 0.5) / scale
        corners = ((corners + 0.5) / SEARCH_SCALE - 0.5).astype(np.float32)
    else:
        # second try at full resolution: finds small and dark boards (cam2)
        found, corners = cv2.findChessboardCornersSB(
            gray, PATTERN, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)
        if not found:
            return None
    # refine at full resolution; the window must stay smaller than one square
    grid = corners.reshape(PATTERN[1], PATTERN[0], 2)
    spacing = min(np.linalg.norm(np.diff(grid, axis=0), axis=2).min(),
                  np.linalg.norm(np.diff(grid, axis=1), axis=2).min())
    half_window = int(np.clip(spacing * 0.3, 2, 11))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    corners = cv2.cornerSubPix(gray, corners, (half_window, half_window), (-1, -1), criteria)
    return corners.reshape(-1, 2)


# --- describing a board view ------------------------------------------------
def covered_cells(corners: np.ndarray) -> np.ndarray:
    """Boolean GRID map: cells whose centre lies inside the outline of the corners."""
    hull = cv2.convexHull(corners.astype(np.float32))
    cell_w, cell_h = IMAGE_SIZE[0] / GRID[0], IMAGE_SIZE[1] / GRID[1]
    cells = np.zeros((GRID[1], GRID[0]), bool)
    for row in range(GRID[1]):
        for col in range(GRID[0]):
            centre = ((col + 0.5) * cell_w, (row + 0.5) * cell_h)
            cells[row, col] = cv2.pointPolygonTest(hull, centre, False) >= 0
    return cells


def board_normal(corners: np.ndarray) -> np.ndarray:
    """Unit normal of the board in camera coordinates (rough, uses FOCAL_GUESS_PX)."""
    cols, rows = PATTERN
    board = np.zeros((cols * rows, 3), np.float32)
    board[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * SQUARE_CM
    camera_matrix = np.array([[FOCAL_GUESS_PX, 0, IMAGE_SIZE[0] / 2],
                              [0, FOCAL_GUESS_PX, IMAGE_SIZE[1] / 2],
                              [0, 0, 1]])
    _, rvec, _ = cv2.solvePnP(board, corners.astype(np.float32), camera_matrix, None, flags=cv2.SOLVEPNP_IPPE)
    normal = cv2.Rodrigues(rvec)[0][:, 2]
    return normal if normal[2] < 0 else -normal     # always points towards the camera


def tilt_deg(corners: np.ndarray) -> float:
    """Angle between board normal and optical axis; 0 means seen straight from above."""
    return float(np.degrees(np.arccos(np.clip(-board_normal(corners)[2], -1, 1))))


def board_size(corners: np.ndarray) -> float:
    """Square root of the board area in the image, relative to the image width."""
    return float(np.sqrt(cv2.contourArea(cv2.convexHull(corners.astype(np.float32)))) / IMAGE_SIZE[0])


def pose_features(corners: np.ndarray) -> np.ndarray:
    """Position, size and tilt of the board, each on a scale of roughly 0 to 1."""
    centre = corners.mean(axis=0) / IMAGE_SIZE
    normal = board_normal(corners)
    return np.array([centre[0], centre[1], board_size(corners), normal[0], normal[1]])


# --- choosing the frames ----------------------------------------------------
def select_frames(candidates: list[Frame], fps: float) -> list[Frame]:
    """Greedy choice: always take the frame that adds most new area and most new pose."""
    if not candidates:
        return []
    cells = np.array([covered_cells(f.corners) for f in candidates])
    poses = np.array([pose_features(f.corners) for f in candidates])
    numbers = np.array([f.number for f in candidates])
    covered = np.zeros((GRID[1], GRID[0]), bool)
    pose_distance = np.full(len(candidates), np.inf)
    free = np.ones(len(candidates), bool)
    chosen: list[int] = []

    while len(chosen) < N_SELECT and free.any():
        gain = (cells & ~covered).sum(axis=(1, 2)) / covered.size
        novelty = np.zeros(len(candidates)) if not chosen else pose_distance
        score = np.where(free, WEIGHT_COVERAGE * gain + WEIGHT_POSE * novelty, -np.inf)
        best = int(np.argmax(score))
        chosen.append(best)
        covered |= cells[best]
        pose_distance = np.minimum(pose_distance, np.linalg.norm(poses - poses[best], axis=1))
        free &= np.abs(numbers - numbers[best]) >= MIN_GAP_S * fps

    for index in chosen:
        candidates[index].selected = True
    return sorted((candidates[i] for i in chosen), key=lambda f: f.number)


# --- reading and writing ----------------------------------------------------
def open_video(camera: int) -> cv2.VideoCapture:
    path = CALIBRATION / f"cam{camera}" / VIDEOS[camera]
    if not path.is_file():
        sys.exit(f"video not found: {path}")
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        sys.exit(f"video cannot be opened: {path}")
    size = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if size != IMAGE_SIZE:
        sys.exit(f"cam{camera}: expected {IMAGE_SIZE}, video has {size}")
    return video


def read_frames(camera: int):
    """Yield (number, image) for every STEP-th frame. Counting one by one keeps the numbers exact."""
    video = open_video(camera)
    number = 0
    while video.grab():
        if number % STEP == 0:
            ok, image = video.retrieve()
            if ok:
                yield number, image
        number += 1
    video.release()


def analyse_video(camera: int) -> tuple[list[Frame], float]:
    video = open_video(camera)
    fps = video.get(cv2.CAP_PROP_FPS)
    video.release()
    frames = []
    for number, image in read_frames(camera):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        frame = Frame(number, sharpness(gray), find_corners(gray))
        if frame.corners is not None:
            frame.png = cv2.imencode(".png", image)[1].tobytes()
        frames.append(frame)
    return frames, fps


def write_csv(camera: int, frames: list[Frame]) -> None:
    with open(csv_file(camera), "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["video", "frame_nr", "schaerfe", "raster_gefunden", "ausgewaehlt"])
        for f in frames:
            writer.writerow([VIDEOS[camera], f.number, f"{f.sharpness:.1f}",
                             int(f.corners is not None), int(f.selected)])


def save_frames(camera: int, chosen: list[Frame]) -> None:
    frames_dir(camera).mkdir(parents=True, exist_ok=True)
    for f in chosen:
        frame_file(camera, f.number).write_bytes(f.png)


def draw_coverage(camera: int, chosen: list[Frame]) -> None:
    """All corners of the chosen frames in one 1920 x 1080 image, one colour per frame."""
    image = np.full((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), 255, np.uint8)
    for x in np.linspace(0, IMAGE_SIZE[0], GRID[0] + 1)[1:-1]:
        cv2.line(image, (int(x), 0), (int(x), IMAGE_SIZE[1]), (232, 232, 232), 1)
    for y in np.linspace(0, IMAGE_SIZE[1], GRID[1] + 1)[1:-1]:
        cv2.line(image, (0, int(y)), (IMAGE_SIZE[0], int(y)), (232, 232, 232), 1)
    for index, f in enumerate(chosen):
        hue = int(180 * index / len(chosen))
        colour = cv2.cvtColor(np.uint8([[[hue, 220, 190]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        hull = cv2.convexHull(f.corners.astype(np.float32)).astype(np.int32)
        cv2.polylines(image, [hull], True, colour, 1, cv2.LINE_AA)
        for x, y in f.corners:
            cv2.circle(image, (round(float(x)), round(float(y))), 4, colour, -1, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (IMAGE_SIZE[0] - 1, IMAGE_SIZE[1] - 1), (60, 60, 60), 2)
    coverage_file(camera).write_bytes(cv2.imencode(".png", image)[1].tobytes())


def existing_outputs(camera: int) -> list[Path]:
    files = sorted(frames_dir(camera).glob(f"calib_cam{camera}_frame*.png"))
    return files + [p for p in (csv_file(camera), coverage_file(camera)) if p.exists()]


# --- main -------------------------------------------------------------------
def process_camera(camera: int) -> str:
    """Complete run for one camera; returns the summary line."""
    cv2.setNumThreads(max(1, cv2.getNumberOfCPUs() // 3))   # both cameras run at the same time
    frames, fps = analyse_video(camera)
    with_board = [f for f in frames if f.corners is not None]
    candidates = [f for f in with_board if f.sharpness >= SHARPNESS_MIN[camera]]
    chosen = select_frames(candidates, fps)
    write_csv(camera, frames)
    save_frames(camera, chosen)
    draw_coverage(camera, chosen)

    covered = np.any([covered_cells(f.corners) for f in chosen], axis=0).mean() if chosen else 0
    return (f"cam{camera}: read {len(frames)}, board found {len(with_board)}, "
            f"sharp enough {len(candidates)}, selected {len(chosen)}, image covered {covered:.0%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract calibration frames (task 4a).")
    parser.add_argument("--camera", type=int, choices=CAMERAS, help="only this camera (default: both)")
    parser.add_argument("--overwrite", action="store_true", help="replace the results of an earlier run")
    args = parser.parse_args()
    cameras = [args.camera] if args.camera else list(CAMERAS)

    old = [path for camera in cameras for path in existing_outputs(camera)]
    if old and not args.overwrite:
        sys.exit(f"{len(old)} result files already exist, e.g. {old[0].relative_to(PROJECT_ROOT)}. "
                 "Run again with --overwrite to replace them.")
    for path in old:
        path.unlink()
    with ProcessPoolExecutor(max_workers=len(cameras)) as pool:
        for summary in pool.map(process_camera, cameras):
            print(summary)


if __name__ == "__main__":
    main()

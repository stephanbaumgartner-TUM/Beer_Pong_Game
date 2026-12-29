"""Build an offline HTML dashboard that explains the chosen calibration frames.

Purpose : show for both cameras how many frames were read, found and chosen, which
          part of the image the chessboard covers, and why each frame is useful.
Subtask : 4a
Input   : results/task4/task4a_calib_camK_frames.csv and
          results/task4/calibration_frames/camK/*.png
          (both written by task4a_extract_calibration_frames.py),
          task4a_dashboard_template.html (layout, next to this file)
Output  : results/task4/calibration_frames/dashboard.html  (not in Git, one file, works offline)
Run     : python -m src.task4_calibration_3d.task4a_build_calibration_dashboard
          The dashboard is always rebuilt from the files above.
"""
import base64
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from src.common.paths import CAMERAS, PROJECT_ROOT, results_dir
from src.task4_calibration_3d import task4a_extract_calibration_frames as extract

TEMPLATE = Path(__file__).with_name("task4a_dashboard_template.html")
OUTPUT = results_dir(4) / "calibration_frames" / "dashboard.html"
PREVIEW_WIDTH = 640         # width of the embedded preview images
DARK_MEAN = 60              # previews darker than this are brightened (display only)


def preview(image: np.ndarray) -> tuple[str, bool]:
    """Small JPEG as data URI and whether it was brightened for display."""
    small = cv2.resize(image, None, fx=PREVIEW_WIDTH / image.shape[1], fy=PREVIEW_WIDTH / image.shape[1],
                       interpolation=cv2.INTER_AREA)
    brighten = small.mean() < DARK_MEAN
    if brighten:
        small = np.clip(small * min(2.5, DARK_MEAN / small.mean()), 0, 255).astype(np.uint8)
    data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii"), bool(brighten)


def describe_frame(camera: int, number: int) -> dict:
    """Everything the dashboard shows about one chosen frame."""
    path = extract.frame_file(camera, number)
    if not path.is_file():
        sys.exit(f"frame is missing: {path.relative_to(PROJECT_ROOT)}. Run the extraction script again.")
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners = extract.find_corners(gray)
    # mean width of the black-white edges in pixels; OpenCV recommends less than about 3
    edge = cv2.estimateChessboardSharpness(gray, extract.PATTERN, corners.reshape(-1, 1, 2))[0][0]
    hull = cv2.convexHull(corners.astype(np.float32)).reshape(-1, 2)
    uri, brightened = preview(image)
    return {
        "nr": number,
        "bild": uri,
        "aufgehellt": brightened,
        "datei": path.relative_to(OUTPUT.parent).as_posix(),
        "ecken": corners.round(1).tolist(),
        "umriss": hull.round(1).tolist(),
        "felder": extract.covered_cells(corners).astype(int).tolist(),
        "neigung": round(extract.tilt_deg(corners)),
        "groesse": round(extract.board_size(corners) * 100),
        "kante": round(float(edge), 2),
    }


def camera_data(camera: int) -> dict:
    path = extract.csv_file(camera)
    if not path.is_file():
        sys.exit(f"{path.relative_to(PROJECT_ROOT)} is missing. Run task4a_extract_calibration_frames first.")
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    video = extract.open_video(camera)
    fps = video.get(cv2.CAP_PROP_FPS)
    video.release()
    return {
        "video": rows[0]["video"],
        "fps": fps,
        "grenze": extract.SHARPNESS_MIN[camera],
        # frame number, sharpness, board found, selected
        "gelesen": [[int(r["frame_nr"]), float(r["schaerfe"]), int(r["raster_gefunden"]), int(r["ausgewaehlt"])]
                    for r in rows],
        "frames": [describe_frame(camera, int(r["frame_nr"])) for r in rows if r["ausgewaehlt"] == "1"],
    }


def main() -> None:
    data = {
        "breite": extract.IMAGE_SIZE[0], "hoehe": extract.IMAGE_SIZE[1],
        "raster": extract.GRID, "schritt": extract.STEP, "abstand": extract.MIN_GAP_S,
        "kameras": {camera: camera_data(camera) for camera in CAMERAS},
    }
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    OUTPUT.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload), encoding="utf-8")
    print(f"{OUTPUT.relative_to(PROJECT_ROOT)} ({OUTPUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

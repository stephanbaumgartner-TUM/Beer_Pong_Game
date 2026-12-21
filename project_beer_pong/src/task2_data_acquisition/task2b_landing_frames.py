"""Export the images of the landing camera around the impact of every throw.

Purpose : Task 2b. The landing camera films the target sheet and is only used to read the landing
          point (x, y) of every throw. For every throw the script writes all its frames from
          0.25 s before to 0.25 s after the end of the range (the first contact of the ball).
          It also checks that the landing camera was not moved during the recording, by comparing
          an early and a late image; reading the landing points with one fixed mapping from pixels
          to centimetres is only valid in that case.
          These images are a tool and do not belong to the data set for the object detection.
Input   : data/throws.csv, results/task2/sync_offsets.csv, data/videos_raw/landing/
Output  : data/landing_check/trajNNN/trajNNN_landing_IIII.jpg   (local, not in Git)
          data/landing_check/index.csv   (trajectory, index, file, frame_landing, t_rel_s, impact;
                                          t_rel_s = time relative to the marked end, impact = 1 marks
                                          the image of the marked end)
          results/task2/sync_check/landing_camera_static.png   (early image, late image, difference)
Run     : python -m src.task2_data_acquisition.task2b_landing_frames [--traj 1 2 3] [--window 0.25] [--ext png]
          (from project_beer_pong/)
Needs   : opencv-python, numpy, ffprobe on PATH (time stamps of the landing camera).
"""
from __future__ import annotations

import argparse
import csv

import cv2
import numpy as np

from src.common.paths import LANDING_CAMERA, LANDING_CHECK, PROJECT_ROOT, SYNC_CHECK, THROWS, landing_check_path
from src.task2_data_acquisition.task2a_sync_by_clap import sync_maps_for
from src.task2_data_acquisition.task2a_sync_check import label, open_readers
from src.task2_data_acquisition.task2c_ranges import load_throws

INDEX_CSV = LANDING_CHECK / "index.csv"
INDEX_FIELDS = ["trajectory", "index", "file", "frame_landing", "t_rel_s", "impact"]
MOVED_PX = 2.0      # the camera (or the sheet) counts as moved if the image is displaced by more than this


def camera_shift(early: np.ndarray, late: np.ndarray) -> tuple[float, int] | None:
    """(displacement in pixels, number of matched points) between two images of the landing camera.

    Matched image features give the mapping from the early to the late image; moving things
    (ball, hands) are sorted out as outliers. The displacement is the largest one among the
    matched points, i.e. where the sheet and the floor are. None if the images cannot be matched.
    """
    grey = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in (early, late)]
    orb = cv2.ORB_create(5000)
    (points_a, desc_a), (points_b, desc_b) = (orb.detectAndCompute(g, None) for g in grey)
    if desc_a is None or desc_b is None:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(desc_a, desc_b)
    a = np.float32([points_a[m.queryIdx].pt for m in matches])
    b = np.float32([points_b[m.trainIdx].pt for m in matches])
    if len(a) == 0:
        return None
    # a grid repeats itself: only matches close to their old place are plausible for a fixed camera
    near = np.linalg.norm(a - b, axis=1) < 0.05 * early.shape[1]
    if near.sum() < 20:
        return None
    homography, inliers = cv2.findHomography(a[near], b[near], cv2.RANSAC, 2.0)
    if homography is None or int(inliers.sum()) < 20:
        return None
    points = a[near][inliers.ravel() == 1].reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(points, homography) - points
    return float(np.linalg.norm(moved, axis=2).max()), int(inliers.sum())


def check_static(early: np.ndarray, late: np.ndarray, names: tuple[str, str]) -> None:
    """Report whether the landing camera was moved between two images and write a comparison image."""
    result = camera_shift(early, late)
    difference = cv2.convertScaleAbs(cv2.absdiff(early, late), alpha=4.0)
    height = 720
    cells = [label(cv2.resize(img, (int(round(height * img.shape[1] / img.shape[0])), height),
                              interpolation=cv2.INTER_AREA), text)
             for img, text in ((early, names[0]), (late, names[1]), (difference, "difference x 4"))]
    out = SYNC_CHECK / "landing_camera_static.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.hstack(cells))
    if result is None:
        print("WARNING: the early and the late image of the landing camera cannot be matched. "
              "The camera was probably moved, or the images are too different.")
    else:
        shift, points = result
        verdict = "not moved" if shift <= MOVED_PX else "MOVED: one mapping from pixels to cm is not valid for all throws"
        print(f"landing camera between {names[0]} and {names[1]}: image displaced by up to "
              f"{shift:.2f} px ({points} matched points) -> {verdict}")
    print(f"  wrote {out.relative_to(PROJECT_ROOT).as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--traj", type=int, nargs="+", help="only these trajectories (default: all)")
    parser.add_argument("--window", type=float, default=0.25, help="seconds before and after the impact (default 0.25)")
    parser.add_argument("--ext", choices=["jpg", "png"], default="jpg", help="image format (default jpg)")
    args = parser.parse_args()

    throws = load_throws()
    if not throws:
        raise SystemExit(f"{THROWS.relative_to(PROJECT_ROOT).as_posix()} is empty: enter the ranges first")
    if args.traj:
        throws = [t for t in throws if t.trajectory in set(args.traj)]

    rows, readers, first_last = [], {}, {}
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if args.ext == "jpg" else []
    for throw in throws:
        maps = sync_maps_for(throw.video_cam1)
        if LANDING_CAMERA not in maps:
            raise SystemExit(f"no sync entry of the landing camera for {throw.video_cam1}")
        m = maps[LANDING_CAMERA]
        if throw.video_cam1 not in readers:
            readers[throw.video_cam1] = open_readers(throw.video_cam1, {LANDING_CAMERA: m})[LANDING_CAMERA]
        reader = readers[throw.video_cam1]
        half = int(round(args.window * m.fps_cam1))
        t_end = m.time(throw.end / m.fps_cam1)                   # the marked end on the landing camera timeline
        impact = m.frame(throw.end)
        first = max(0, m.frame(throw.end - half))
        last = min(m.frames - 1, m.frame(throw.end + half))
        folder = landing_check_path(throw.trajectory, 0, args.ext).parent
        if folder.is_dir():
            for old in folder.glob(f"traj{throw.trajectory:03d}_{LANDING_CAMERA}_*.*"):
                old.unlink()
        written = 0
        for index, frame in enumerate(range(first, last + 1)):
            img = reader.read(frame)
            if img is None:
                continue
            out = landing_check_path(throw.trajectory, index, args.ext)
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), img, params)
            written += 1
            rows.append({"trajectory": throw.trajectory, "index": index,
                         "file": out.relative_to(LANDING_CHECK).as_posix(), "frame_landing": frame,
                         "t_rel_s": f"{m.frame_time(frame) - t_end:.4f}", "impact": int(frame == impact)})
            first_last.setdefault("early", (img, out.name))
            first_last["late"] = (img, out.name)
        print(f"traj {throw.trajectory:03d}: {written} images, landing frames {first}-{last}, "
              f"marked end = image {impact - first:04d}")

    old = []
    exported = {t.trajectory for t in throws}
    if INDEX_CSV.exists():
        with INDEX_CSV.open(newline="") as fh:
            old = [r for r in csv.DictReader(fh) if int(r["trajectory"]) not in exported]
    table = sorted(old + rows, key=lambda r: (int(r["trajectory"]), int(r["index"])))
    INDEX_CSV.parent.mkdir(parents=True, exist_ok=True)
    with INDEX_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(table)
    print(f"{len(rows)} images in {LANDING_CHECK.relative_to(PROJECT_ROOT).as_posix()}, list in "
          f"{INDEX_CSV.relative_to(PROJECT_ROOT).as_posix()}")

    if len(first_last) == 2 and first_last["early"][1] != first_last["late"][1]:
        check_static(first_last["early"][0], first_last["late"][0], (first_last["early"][1], first_last["late"][1]))


if __name__ == "__main__":
    main()

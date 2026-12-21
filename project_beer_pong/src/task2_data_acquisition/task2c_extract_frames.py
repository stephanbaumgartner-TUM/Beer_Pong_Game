"""Export the frames of every throw from cam1 and cam2 with synchronized frame ids.

Purpose : Task 2c/2d. For each throw in data/throws.csv, frame id k (0 = start of the range,
          the clap) is cam1 frame start+k and the cam2 frame recorded closest to the same moment
          (mapping from results/task2/sync_offsets.csv). Same frame id in both cameras = same
          moment. Only cam1 and cam2 are exported (the landing camera is not part of the image
          data set), always from the raw videos. The videos are decoded sequentially, so every
          frame index is exact.
Input   : data/throws.csv (task2c_mark_throws or task2c_ranges), results/task2/sync_offsets.csv,
          data/videos_raw/
Output  : data/frames/trajNNN/camK/trajNNN_camK_frameFFFF.png (or .jpg)
          data/frame_times.csv  (trajectory, frame_id, t_s, frame_cam1, frame_cam2, dt_cam2_ms,
                                 release_frame_id)
            t_s              time since frame id 0 in seconds (cam1 timeline)
            frame_cam1/2     frame of the raw video the image was taken from
            dt_cam2_ms       how much later (+) or earlier (-) the cam2 image was recorded than
                             the cam1 image; the cameras are not triggered together
            release_frame_id frame id in which the ball has left the hand (empty: not marked)
          with --verify: results/task2/sync_check/frames_trajNNN_first.png and _last.png
Run     : python -m src.task2_data_acquisition.task2c_extract_frames --estimate
          python -m src.task2_data_acquisition.task2c_extract_frames [--traj 1 2 3] [--ext jpg] [--quality 95]
          python -m src.task2_data_acquisition.task2c_extract_frames --verify [--traj 1 2 3]
          (from project_beer_pong/)
Needs   : opencv-python, numpy, scipy (via task2a).
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.common.paths import CAMERAS, FRAME_TIMES, FRAMES, PROJECT_ROOT, SYNC_CHECK, THROWS, frame_path
from src.task2_data_acquisition.task2a_sync_by_clap import SyncMap, sync_maps_for, video_file
from src.task2_data_acquisition.task2a_sync_check import open_readers, read_frames, tile
from src.task2_data_acquisition.task2c_ranges import Throw, check_throw, load_throws

TIME_FIELDS = ["trajectory", "frame_id", "t_s", "frame_cam1", "frame_cam2", "dt_cam2_ms", "release_frame_id"]
IMAGE_EXTENSIONS = ("png", "jpg")


def rel(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def cam2_map(throw: Throw) -> SyncMap:
    maps = sync_maps_for(throw.video_cam1)
    if "cam2" not in maps:
        raise SystemExit(f"no cam2 sync entry for {throw.video_cam1}: run task2a_sync_by_clap")
    return maps["cam2"]


def checked(throws: list[Throw]) -> list[Throw]:
    """Stop if a range does not fit the current synchronization (e.g. after a new sync run)."""
    everything = load_throws()
    errors = [e for t in throws for e in check_throw(t, everything, sync_maps_for(t.video_cam1))]
    if errors:
        raise SystemExit("ranges in data/throws.csv are not valid:\n  " + "\n  ".join(dict.fromkeys(errors)))
    return throws


# --------------------------------------------------------------------------- plan
def time_rows(throw: Throw) -> list[dict]:
    """Rows of data/frame_times.csv for one throw."""
    m = cam2_map(throw)
    release = "" if throw.release_frame_id is None else throw.release_frame_id
    return [{"trajectory": throw.trajectory, "frame_id": k, "t_s": f"{k / m.fps_cam1:.6f}",
             "frame_cam1": i1, "frame_cam2": m.frame(i1), "dt_cam2_ms": f"{m.dt_ms(i1):.3f}",
             "release_frame_id": release}
            for k, i1 in enumerate(range(throw.start, throw.end + 1))]


def plan(throws: list[Throw]):
    """Which frame of which raw video becomes which image.

    Returns (jobs, rows, fps): jobs[video][source frame] = [(trajectory, camera, frame id)],
    rows = rows of frame_times.csv, fps[video] = frame rate of the raw video.
    """
    jobs = defaultdict(lambda: defaultdict(list))
    rows, fps = [], {}
    for throw in throws:
        m = cam2_map(throw)
        fps[m.video_cam1], fps[m.video] = m.fps_cam1, m.fps
        for row in time_rows(throw):
            jobs[m.video_cam1][row["frame_cam1"]].append((throw.trajectory, 1, row["frame_id"]))
            jobs[m.video][row["frame_cam2"]].append((throw.trajectory, 2, row["frame_id"]))
            rows.append(row)
    return jobs, rows, fps


# --------------------------------------------------------------------------- export
def remove_old_images(throws: list[Throw]) -> int:
    """Delete the images of earlier exports of these throws (a changed range leaves no stale frames)."""
    removed = 0
    for throw in throws:
        for camera in CAMERAS:
            folder = frame_path(throw.trajectory, camera, 0).parent
            for ext in IMAGE_EXTENSIONS:
                for old in folder.glob(f"traj{throw.trajectory:03d}_cam{camera}_frame*.{ext}"):
                    old.unlink()
                    removed += 1
    return removed


def export(video: str, wanted: dict, fps: float, ext: str, quality: int, pool: ThreadPoolExecutor,
           progress=None) -> int:
    """Decode one raw video from its first frame and write the wanted frames. Returns the number of problems.

    progress: if given, called now and then as progress(frame index, last frame index).
    """
    cap = cv2.VideoCapture(str(video_file(video)))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video_file(video)}")
    last = max(wanted)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == "jpg" else []
    pending, done, reached, off_time = [], 0, -1, 0
    for index in range(last + 1):
        if index % 500 == 0:
            print(f"  {video}: frame {index}/{last}", end="\r", flush=True)
        if progress is not None and index % 20 == 0:
            progress(index, last)
        if index not in wanted:
            if not cap.grab():
                break
            reached = index
            continue
        ok, img = cap.read()
        if not ok:
            break
        reached = index
        # the time stamp of the decoded frame must fit its index (constant frame rate)
        if abs(cap.get(cv2.CAP_PROP_POS_MSEC) - index * 1000.0 / fps) > 500.0 / fps:
            off_time += 1
        for traj, cam, k in wanted[index]:
            out = frame_path(traj, cam, k, ext)
            out.parent.mkdir(parents=True, exist_ok=True)
            pending.append(pool.submit(cv2.imwrite, str(out), img, params))
            done += 1
        if len(pending) >= 48:          # keep only a few decoded frames in memory
            failed = sum(not f.result() for f in pending[:24])
            if failed:
                raise SystemExit(f"could not write {failed} images (disk full?)")
            del pending[:24]
    cap.release()
    if not all(f.result() for f in pending):
        raise SystemExit("could not write all images (disk full?)")
    missing = sum(len(v) for i, v in wanted.items() if i > reached)
    print(f"  {video}: {done} images written" + " " * 20)
    if missing:
        print(f"  ERROR {video}: {missing} images MISSING, the video ended at frame {reached}")
    if off_time:
        print(f"  WARNING {video}: the time stamp of {off_time} frames does not fit the frame index "
              "(variable frame rate or damaged video?)")
    return missing + off_time


def write_frame_times(rows: list[dict], exported: set[int]) -> None:
    """Replace the rows of the exported trajectories in data/frame_times.csv, keep the others."""
    old = []
    if FRAME_TIMES.exists():
        with FRAME_TIMES.open(newline="") as fh:
            old = [{k: r.get(k, "") for k in TIME_FIELDS} for r in csv.DictReader(fh)
                   if int(r["trajectory"]) not in exported]
    table = sorted(old + rows, key=lambda r: (int(r["trajectory"]), int(r["frame_id"])))
    FRAME_TIMES.parent.mkdir(parents=True, exist_ok=True)
    with FRAME_TIMES.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TIME_FIELDS)
        writer.writeheader()
        writer.writerows(table)


# --------------------------------------------------------------------------- estimate
def image_sizes(throws: list[Throw], quality: int, report: bool = True) -> tuple[dict, SyncMap]:
    """Mean size of one image in bytes by (camera, format), measured on a few frames of each camera."""
    recordings = sorted({t.video_cam1 for t in throws}) or [None]
    all_maps = sync_maps_for(recordings[0])
    maps = all_maps["cam2"]
    readers = open_readers(maps.video_cam1, {"cam2": maps})
    if throws:
        picks = np.linspace(0, len(throws) - 1, min(len(throws), 6)).round().astype(int)
        frames1 = [(throws[p].start + throws[p].end) // 2 for p in picks]
    else:
        frames1 = [int(f) for f in np.linspace(0.1, 0.9, 6) * maps.frames_cam1]
    per_image = {}
    for camera in CAMERAS:
        indices = frames1 if camera == 1 else [maps.frame(i) for i in frames1]
        images = read_frames(readers[f"cam{camera}"], indices)
        for ext, params in (("png", []), ("jpg", [cv2.IMWRITE_JPEG_QUALITY, quality])):
            sizes = [len(cv2.imencode(f".{ext}", img, params)[1]) for img in images.values()]
            per_image[camera, ext] = float(np.mean(sizes))
        if report:
            print(f"cam{camera}: {len(images)} sample frames, PNG {per_image[camera, 'png'] / 1e6:.2f} MB, "
                  f"JPG (quality {quality}) {per_image[camera, 'jpg'] / 1e6:.2f} MB per image")
    return per_image, maps


def estimate(throws: list[Throw], quality: int) -> None:
    """Disk space of the export as PNG and as JPG, measured on a few frames of each camera."""
    per_image, maps = image_sizes(throws, quality)
    if throws:
        count = sum(t.frames for t in throws)
        seconds = count / maps.fps_cam1
        print(f"{len(throws)} throws, {count} frame ids ({seconds:.1f} s), {2 * count} images in total")
    else:
        count = int(round(maps.fps_cam1))
        print(f"{rel(THROWS)} is empty: numbers for 1 second of a throw ({count} frame ids, {2 * count} images)")
    for ext in IMAGE_EXTENSIONS:
        total = count * (per_image[1, ext] + per_image[2, ext])
        print(f"  {ext.upper()}: about {total / 1e9:.2f} GB")


# --------------------------------------------------------------------------- verify
def load_frame_times() -> dict[int, list[dict]]:
    """Rows of data/frame_times.csv by trajectory (empty if the file does not exist)."""
    times = defaultdict(list)
    if FRAME_TIMES.exists():
        with FRAME_TIMES.open(newline="") as fh:
            for row in csv.DictReader(fh):
                times[int(row["trajectory"])].append(row)
    return times


def throw_problems(throw: Throw, times: dict[int, list[dict]]) -> tuple[list[str], dict[int, str]]:
    """What is wrong with the exported images and the frame_times.csv rows of one throw.

    Returns (problems, image format by camera); no problems: the throw is exported completely.
    """
    problems, formats = [], {}
    name = f"traj {throw.trajectory:03d}"
    counts = {}
    for camera in CAMERAS:
        folder = frame_path(throw.trajectory, camera, 0).parent
        found = sorted(p.name for p in folder.glob("*") if p.is_file()) if folder.is_dir() else []
        used = {p.rsplit(".", 1)[-1] for p in found}
        ext = next((e for e in IMAGE_EXTENSIONS if e in used), "png")
        formats[camera] = ext
        expected = [frame_path(throw.trajectory, camera, k, ext).name for k in range(throw.frames)]
        counts[camera] = len(found)
        if found != expected:
            extra, lacking = sorted(set(found) - set(expected)), sorted(set(expected) - set(found))
            problems.append(f"{name} cam{camera}: {len(found)} files, expected {len(expected)}"
                            + (f", missing e.g. {lacking[0]}" if lacking else "")
                            + (f", unexpected e.g. {extra[0]}" if extra else ""))
    if len(set(counts.values())) > 1:
        problems.append(f"{name}: different image counts per camera {counts}")
    expected_rows = time_rows(throw)
    got = [{k: r.get(k, "") for k in TIME_FIELDS} for r in times.get(throw.trajectory, [])]
    want = [{k: str(v) for k, v in r.items()} for r in expected_rows]
    if got != want:
        problems.append(f"{name}: {rel(FRAME_TIMES)} has {len(got)} rows that do not match the "
                        f"{len(want)} rows expected from throws.csv and sync_offsets.csv")
    return problems, formats


def verify(throws: list[Throw], samples: int = 5) -> bool:
    """Check the exported data set: image counts, names, frame_times.csv, and a few images against the raw videos."""
    problems = []
    times = load_frame_times()
    if not FRAME_TIMES.exists():
        problems.append(f"{rel(FRAME_TIMES)} is missing")

    ext_of = {}
    for throw in throws:
        found, formats = throw_problems(throw, times)
        problems += found
        for camera, ext in formats.items():
            ext_of[throw.trajectory, camera] = ext
    extra_times = sorted(set(times) - {t.trajectory for t in load_throws()})
    if extra_times:
        problems.append(f"{rel(FRAME_TIMES)} has rows of trajectories that are not in throws.csv: {extra_times}")

    # spot check: first and last image pair of some throws, next to each other and against the raw videos
    complete = [t for t in throws if not any(p.startswith(f"traj {t.trajectory:03d}") for p in problems)]
    worst = 0.0
    if complete:
        picks = sorted(set(np.linspace(0, len(complete) - 1, min(len(complete), samples)).round().astype(int)))
        SYNC_CHECK.mkdir(parents=True, exist_ok=True)
        readers = {}
        for throw in (complete[p] for p in picks):
            m = cam2_map(throw)
            if m.video_cam1 not in readers:
                readers[m.video_cam1] = open_readers(m.video_cam1, {"cam2": m})
            for label, k in (("first", 0), ("last", throw.frames - 1)):
                i1 = throw.start + k
                source = {1: (m.video_cam1, i1), 2: (m.video, m.frame(i1))}
                reader = readers[m.video_cam1]
                images, labels = [], []
                for camera in CAMERAS:
                    path = frame_path(throw.trajectory, camera, k, ext_of[throw.trajectory, camera])
                    img = cv2.imread(str(path))
                    video, index = source[camera]
                    raw = reader[f"cam{camera}"].read(index)
                    diff = float(np.abs(img.astype(np.int16) - raw.astype(np.int16)).mean()) \
                        if img is not None and raw is not None and img.shape == raw.shape else float("inf")
                    worst = max(worst, diff)
                    if diff > 3.0:
                        problems.append(f"{path.name}: differs from frame {index} of {video} (mean deviation {diff:.2f})")
                    images.append(img)
                    labels.append(f"{path.name}  = raw frame {index}")
                out = SYNC_CHECK / f"frames_traj{throw.trajectory:03d}_{label}.png"
                cv2.imwrite(str(out), tile(images, labels))
                print(f"  wrote {rel(out)}")
        print(f"spot check of {len(picks)} throws against the raw videos: largest mean deviation {worst:.3f} "
              "grey levels (0 = identical, PNG; JPG gives small values)")

    total = sum(t.frames for t in throws)
    print(f"{len(throws)} throws, {total} frame ids, {len(CAMERAS) * total} images expected in {rel(FRAMES)}")
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
        return False
    print("ok: same number of images per camera, names follow paths.py, frame_times.csv is complete")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--traj", type=int, nargs="+", help="only these trajectories (default: all)")
    parser.add_argument("--ext", choices=IMAGE_EXTENSIONS, default="png", help="image format (default png)")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality (default 95)")
    parser.add_argument("--estimate", action="store_true", help="only estimate the disk space of the export")
    parser.add_argument("--verify", action="store_true", help="only check the exported frames and frame_times.csv")
    args = parser.parse_args()

    throws = load_throws()
    if args.traj:
        unknown = sorted(set(args.traj) - {t.trajectory for t in throws})
        if unknown:
            raise SystemExit(f"not in {rel(THROWS)}: trajectories {unknown}")
        throws = [t for t in throws if t.trajectory in set(args.traj)]
    if args.estimate:
        estimate(throws, args.quality)
        return
    if not throws:
        raise SystemExit(f"{rel(THROWS)} is empty: enter the ranges first (task2c_mark_throws or task2c_ranges)")
    checked(throws)
    if args.verify:
        raise SystemExit(0 if verify(throws) else 1)

    jobs, rows, fps = plan(throws)
    removed = remove_old_images(throws)
    if removed:
        print(f"removed {removed} images of an earlier export of these throws")
    problems = 0
    with ThreadPoolExecutor() as pool:
        for video, wanted in jobs.items():
            problems += export(video, wanted, fps[video], args.ext, args.quality, pool)
    write_frame_times(rows, {t.trajectory for t in throws})
    print(f"{len(throws)} throws exported to {rel(FRAMES)}, frame times in {rel(FRAME_TIMES)}")
    if problems:
        raise SystemExit("the export has problems, see above")
    print("check the result with: python -m src.task2_data_acquisition.task2c_extract_frames --verify")


if __name__ == "__main__":
    main()

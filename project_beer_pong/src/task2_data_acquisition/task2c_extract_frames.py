"""Export the frames of every marked throw from both cameras with synchronized frame ids.

Purpose : Task 2c/2d. For each throw in data/throws.csv, frame id k (0 = start of the throw)
          is cam1 frame start+k and the cam2 frame recorded at the same moment (mapping from
          results/task2/sync_offsets.csv). Same frame id in both cameras = same moment.
          Videos are decoded sequentially, so every frame index is exact.
Input   : data/throws.csv (task2c_mark_throws), results/task2/sync_offsets.csv, data/videos_raw/
Output  : data/frames/trajNNN/camK/trajNNN_camK_frameFFFF.png
          data/frame_times.csv  (trajectory, frame_id, t_s, frame_cam1, frame_cam2)
          data/videos/camK/trajNNN_camK.mp4  (only with --videos; cut, synchronized clips)
Run     : python -m src.task2_data_acquisition.task2c_extract_frames [--traj 1 2 3] [--ext jpg] [--videos]
Needs   : opencv-python or opencv-python-headless, numpy, scipy (via task2a).
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import cv2

from src.common.paths import DATA, PROJECT_ROOT, frame_path, video_path
from src.task2_data_acquisition.task2a_sync_by_clap import find_sync_map, video_file
from src.task2_data_acquisition.task2c_mark_throws import THROWS_CSV, load_throws

FRAME_TIMES_CSV = DATA / "frame_times.csv"   # small, stays in Git (frames/ does not)
TIME_FIELDS = ["trajectory", "frame_id", "t_s", "frame_cam1", "frame_cam2"]


def frame_count(path) -> int:
    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return count


def plan(throws: list[dict]):
    """Which source frame of which video goes to which (trajectory, camera, frame id)."""
    jobs = defaultdict(lambda: defaultdict(list))   # video -> source frame -> [(traj, cam, k)]
    times, fps_of = [], {}
    for t in throws:
        m = find_sync_map(t["video_cam1"], t["video_cam2"])
        count1, count2 = (frame_count(video_file(v)) for v in (m.video_cam1, m.video_cam2))
        traj, k = t["trajectory"], 0
        skipped = 0
        for i1 in range(t["start_frame_cam1"], t["end_frame_cam1"] + 1):
            i2 = m.cam2_frame(i1)
            if not (0 <= i1 < count1 and 0 <= i2 < count2):
                skipped += 1
                continue
            jobs[m.video_cam1][i1].append((traj, 1, k))
            jobs[m.video_cam2][i2].append((traj, 2, k))
            times.append({"trajectory": traj, "frame_id": k, "t_s": f"{k / m.fps_cam1:.6f}",
                          "frame_cam1": i1, "frame_cam2": i2})
            k += 1
        if skipped:
            print(f"WARNING traj {traj:03d}: {skipped} frames outside one of the videos were left out")
        fps_of[traj] = m.fps_cam1
    return jobs, times, fps_of


def export(video: str, wanted: dict, ext: str, quality: int, writers: dict, fps_of: dict) -> None:
    cap = cv2.VideoCapture(str(video_file(video)))
    last = max(wanted)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == "jpg" else []
    done, reached = 0, -1
    for index in range(last + 1):
        if index % 2000 == 0:
            print(f"  {video}: frame {index}/{last}", end="\r", flush=True)
        if index not in wanted:
            if not cap.grab():
                break
            reached = index
            continue
        ok, img = cap.read()
        if not ok:
            break
        reached = index
        for traj, cam, k in wanted[index]:
            out = frame_path(traj, cam, k, ext)
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), img, params)
            if writers is not None:
                key = (traj, cam)
                if key not in writers:
                    path = video_path(traj, cam)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    writers[key] = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                   fps_of[traj], (img.shape[1], img.shape[0]))
                writers[key].write(img)
            done += 1
    cap.release()
    missing = sum(len(v) for i, v in wanted.items() if i > reached)
    print(f"  {video}: {done} images written" + (f", {missing} MISSING (video ended)" if missing else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--traj", type=int, nargs="+", help="only these trajectories (default: all)")
    parser.add_argument("--ext", choices=["png", "jpg"], default="png", help="image format (default png)")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality (default 95)")
    parser.add_argument("--videos", action="store_true", help="also write cut videos to data/videos/")
    args = parser.parse_args()

    throws = load_throws()
    if not throws:
        raise SystemExit(f"{THROWS_CSV.relative_to(PROJECT_ROOT)} is empty: mark throws first")
    if args.traj:
        throws = [t for t in throws if t["trajectory"] in set(args.traj)]

    jobs, times, fps_of = plan(throws)
    writers = {} if args.videos else None
    for video, wanted in jobs.items():
        export(video, wanted, args.ext, args.quality, writers, fps_of)
    for w in (writers or {}).values():
        w.release()

    # frame_times.csv: replace the rows of the exported trajectories, keep the others
    exported = {t["trajectory"] for t in throws}
    rows = []
    if FRAME_TIMES_CSV.exists():
        with FRAME_TIMES_CSV.open(newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if int(r["trajectory"]) not in exported]
    rows += times
    rows.sort(key=lambda r: (int(r["trajectory"]), int(r["frame_id"])))
    FRAME_TIMES_CSV.parent.mkdir(parents=True, exist_ok=True)
    with FRAME_TIMES_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TIME_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(exported)} throws exported, frame times in {FRAME_TIMES_CSV.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

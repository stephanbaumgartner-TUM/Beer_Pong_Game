"""List the measured properties of all raw videos (duration, frame rate, size, codec, audio).

Purpose : Task 2b. Before anything is synchronized or cut, the script measures what was really
          recorded: "120 fps" can mean 119.88, the cameras can differ, a camera can have split the
          recording into several files, and a phone can record with a variable frame rate.
          The frame rate is checked with the time stamp of every single frame.
Input   : data/videos_raw/cam1/, cam2/ and landing/
Output  : results/task2/video_inventory.csv and a table on the console
Run     : python -m src.task2_data_acquisition.task2b_video_inventory     (from project_beer_pong/)
Needs   : ffprobe on PATH, numpy.
"""
from __future__ import annotations

import csv

import numpy as np

from src.common.paths import CAMERAS, LANDING_CAMERA, PROJECT_ROOT, VIDEO_INVENTORY, camera_name, raw_video_dir
from src.task2_data_acquisition.task2a_sync_by_clap import VIDEO_SUFFIXES, format_time, frame_times, probe

FIELDS = ["camera", "file", "duration_s", "fps", "rate", "frames", "width", "height", "rotation", "codec",
          "pix_fmt", "audio", "audio_codec", "audio_rate", "size_mb", "frame_period_min_ms",
          "frame_period_max_ms", "constant_frame_rate"]


def inventory() -> list[dict]:
    rows = []
    for camera in (*CAMERAS, LANDING_CAMERA):
        folder = raw_video_dir(camera)
        files = sorted(p for p in folder.iterdir()
                       if p.suffix.lower() in VIDEO_SUFFIXES and not p.name.startswith(".")) if folder.is_dir() else []
        for path in files:
            p = probe(path, need_audio=False)
            periods = np.diff(frame_times(path)) * 1000.0
            nominal = 1000.0 / p["fps"]
            constant = bool(len(periods) and np.abs(periods - nominal).max() < 0.05 * nominal)
            rows.append({
                "camera": camera_name(camera), "file": path.name, "duration_s": f"{p['duration']:.3f}",
                "fps": f"{p['fps']:.4f}", "rate": p["rate"], "frames": p["frames"],
                "width": p["width"], "height": p["height"], "rotation": p["rotation"], "codec": p["codec"],
                "pix_fmt": p["pix_fmt"], "audio": "yes" if p["has_audio"] else "no",
                "audio_codec": p["audio_codec"], "audio_rate": p["audio_rate"],
                "size_mb": f"{p['size_bytes'] / 1e6:.0f}",
                "frame_period_min_ms": f"{periods.min():.3f}" if len(periods) else "",
                "frame_period_max_ms": f"{periods.max():.3f}" if len(periods) else "",
                "constant_frame_rate": "yes" if constant else "no"})
    return rows


def main() -> None:
    rows = inventory()
    if not rows:
        raise SystemExit("no videos in data/videos_raw/cam1, cam2 or landing")
    VIDEO_INVENTORY.parent.mkdir(parents=True, exist_ok=True)
    with VIDEO_INVENTORY.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'camera':8s} {'file':28s} {'duration':>10s} {'fps':>9s} {'frames':>7s} {'size':>10s} {'rot':>4s} "
          f"{'codec':6s} {'pixels':12s} {'audio':14s} {'MB':>6s}  frame period (ms)")
    for r in rows:
        audio = f"{r['audio_codec']} {r['audio_rate']} Hz" if r["audio"] == "yes" else "NO AUDIO"
        period = f"{r['frame_period_min_ms']} to {r['frame_period_max_ms']}" + \
                 ("" if r["constant_frame_rate"] == "yes" else "  VARIABLE FRAME RATE")
        print(f"{r['camera']:8s} {r['file']:28s} {format_time(float(r['duration_s'])):>10s} {r['fps']:>9s} "
              f"{r['frames']:>7d} {str(r['width']) + 'x' + str(r['height']):>10s} {r['rotation']:>4d} "
              f"{r['codec']:6s} {r['pix_fmt']:12s} {audio:14s} {r['size_mb']:>6s}  {period}")
    for camera in sorted({r["camera"] for r in rows}):
        count = sum(r["camera"] == camera for r in rows)
        if count > 1:
            print(f"NOTE: {camera} has {count} files. If the camera split one recording into parts, "
                  "join them without re-encoding before the synchronization.")
    print(f"saved to {VIDEO_INVENTORY.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()

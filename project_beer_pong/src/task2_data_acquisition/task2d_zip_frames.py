"""Pack the frames of every trajectory into one zip file, for sharing and for the label tool.

Purpose : Task 2d. The frames stay out of Git. One zip per trajectory can be shared (LRZ Sync+Share)
          and uploaded to the label tool. Unpacked into data/frames/ it gives the folder structure
          of the data set again. Each zip also holds the rows of data/frame_times.csv of its trajectory.
Input   : data/frames/trajNNN/camK/, data/frame_times.csv (written by task2c_extract_frames)
Output  : data/frames_zip/trajNNN_frames.zip with
            trajNNN/cam1/trajNNN_cam1_frameFFFF.png, trajNNN/cam2/..., trajNNN/trajNNN_frame_times.csv
Run     : python -m src.task2_data_acquisition.task2d_zip_frames [--traj 1 2 3]     (from project_beer_pong/)
"""
from __future__ import annotations

import argparse
import csv
import io
import zipfile

from src.common.dataset import load_trajectory, trajectories
from src.common.paths import CAMERAS, FRAME_TIMES, FRAMES, PROJECT_ROOT, frames_zip_path


def pack(trajectory: int) -> tuple[int, int]:
    """Write the zip of one trajectory. Returns (number of images, size in bytes)."""
    pairs = load_trajectory(trajectory)                       # stops if an image is missing
    with FRAME_TIMES.open(newline="") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames
        rows = [row for row in reader if int(row["trajectory"]) == trajectory]
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

    out = frames_zip_path(trajectory)
    out.parent.mkdir(parents=True, exist_ok=True)
    # images are compressed already: store them unchanged, that is fast and loses nothing
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
        for pair in pairs:
            for camera in CAMERAS:
                image = pair.image(camera)
                archive.write(image, image.relative_to(FRAMES).as_posix())
        archive.writestr(f"traj{trajectory:03d}/traj{trajectory:03d}_frame_times.csv", table.getvalue(),
                         zipfile.ZIP_DEFLATED)
    return len(pairs) * len(CAMERAS), out.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--traj", type=int, nargs="+", help="only these trajectories (default: all)")
    args = parser.parse_args()

    total = 0
    for trajectory in args.traj or trajectories():
        images, size = pack(trajectory)
        total += size
        print(f"{frames_zip_path(trajectory).relative_to(PROJECT_ROOT).as_posix()}: {images} images, "
              f"{size / 1e6:.0f} MB")
    print(f"{total / 1e9:.2f} GB in total")


if __name__ == "__main__":
    main()

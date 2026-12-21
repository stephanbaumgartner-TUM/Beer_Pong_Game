"""Load the image data set: the image pairs of a trajectory with frame id and time.

Purpose : one function for every task that uses the frames (labelling, object detection,
          triangulation, prediction). It reads data/frame_times.csv and returns, for one
          trajectory, the image of camera 1 and of camera 2 for every frame id.
          Same frame id in both cameras means same moment.
Input   : data/frame_times.csv, data/frames/ (written by task2c_extract_frames)
Use     : from src.common.dataset import load_trajectory, trajectories
          for pair in load_trajectory(12):
              pair.frame_id, pair.t_s, pair.cam1, pair.cam2      # paths of the two images
Check   : python -m src.common.dataset [12]      (from project_beer_pong/)
"""
from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

from src.common.paths import CAMERAS, FRAME_TIMES, PROJECT_ROOT, frame_path, label_path

IMAGE_EXTENSIONS = ("png", "jpg")


@dataclass(frozen=True)
class FramePair:
    """The two images of one moment of a throw."""
    trajectory: int
    frame_id: int                  # 0 = start of the range (the clap)
    t_s: float                     # time since frame id 0 in seconds (timeline of camera 1)
    cam1: Path                     # image of camera 1
    cam2: Path                     # image of camera 2, recorded at the same moment (within half a frame)
    dt_cam2_ms: float              # how much later (+) or earlier (-) the camera 2 image was recorded
    frame_cam1: int                # frame of the raw video the image was taken from
    frame_cam2: int
    release_frame_id: int | None   # frame id in which the ball has left the hand, None if not marked

    def image(self, camera: int) -> Path:
        """Image of camera 1 or 2."""
        if camera not in CAMERAS:
            raise ValueError(f"camera must be one of {CAMERAS}, got {camera}")
        return self.cam1 if camera == 1 else self.cam2

    def label(self, camera: int) -> Path:
        """Label file that belongs to the image of camera 1 or 2 (task 3a)."""
        return label_path(self.trajectory, camera, self.frame_id)


def _rows() -> list[dict]:
    if not FRAME_TIMES.exists():
        raise FileNotFoundError(f"{FRAME_TIMES.relative_to(PROJECT_ROOT).as_posix()} is missing: "
                                "export the frames first (task2c_extract_frames)")
    with FRAME_TIMES.open(newline="") as fh:
        return list(csv.DictReader(fh))


def trajectories() -> list[int]:
    """Numbers of all trajectories that have exported frames."""
    return sorted({int(row["trajectory"]) for row in _rows()})


def image_extension(trajectory: int) -> str:
    """'png' or 'jpg': the format in which the frames of this trajectory were exported."""
    for ext in IMAGE_EXTENSIONS:
        if frame_path(trajectory, 1, 0, ext).exists():
            return ext
    raise FileNotFoundError(f"no images of trajectory {trajectory} in "
                            f"{frame_path(trajectory, 1, 0).parent.relative_to(PROJECT_ROOT).as_posix()} "
                            "(frames stay local: get the zip of this trajectory or export them)")


def load_trajectory(trajectory: int, must_exist: bool = True) -> list[FramePair]:
    """Image pairs of one trajectory, sorted by frame id.

    With must_exist=False the paths are returned even if the images are not on this computer
    (extension png).
    """
    rows = sorted((row for row in _rows() if int(row["trajectory"]) == trajectory),
                  key=lambda row: int(row["frame_id"]))
    if not rows:
        raise ValueError(f"trajectory {trajectory} is not in {FRAME_TIMES.name}")
    ext = image_extension(trajectory) if must_exist else next(
        (e for e in IMAGE_EXTENSIONS if frame_path(trajectory, 1, 0, e).exists()), "png")
    pairs = []
    for row in rows:
        k = int(row["frame_id"])
        release = (row.get("release_frame_id") or "").strip()
        pairs.append(FramePair(
            trajectory=trajectory, frame_id=k, t_s=float(row["t_s"]),
            cam1=frame_path(trajectory, 1, k, ext), cam2=frame_path(trajectory, 2, k, ext),
            dt_cam2_ms=float(row.get("dt_cam2_ms") or 0.0),
            frame_cam1=int(row["frame_cam1"]), frame_cam2=int(row["frame_cam2"]),
            release_frame_id=int(release) if release else None))
    if must_exist:
        missing = [p for pair in pairs for p in (pair.cam1, pair.cam2) if not p.exists()]
        if missing:
            raise FileNotFoundError(f"trajectory {trajectory}: {len(missing)} images are missing, "
                                    f"e.g. {missing[0].relative_to(PROJECT_ROOT).as_posix()}")
    return pairs


if __name__ == "__main__":
    numbers = [int(a) for a in sys.argv[1:]] or trajectories()
    for number in numbers:
        pairs = load_trajectory(number)
        last = pairs[-1]
        print(f"traj {number:03d}: {len(pairs)} image pairs, {last.t_s:.3f} s, "
              f"release frame id {pairs[0].release_frame_id}, first pair "
              f"{pairs[0].cam1.name} / {pairs[0].cam2.name}")

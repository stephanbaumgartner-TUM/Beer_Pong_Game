"""Cut the raw videos frame-exactly and synchronized: one clip per throw, or one shortened recording.

Purpose : Task 2c. All cuts are computed from data/throws.csv and results/task2/sync_offsets.csv,
          so the synchronization survives the cut: frame k of every cut video shows the same moment
          in all cameras.
          a) One clip per throw and camera. All clips of a throw have the same number of frames and
             frame k of a clip is frame id k of the exported images.
          b) One shortened recording per camera: parts are removed (--remove, e.g. breaks) or only
             some parts are kept (--keep), in all cameras at the same moments.
          Cutting at an exact frame needs a new encoding (a stream copy can only cut at key frames):
          libx264, crf 12 or lower, constant frame rate of cam1, no sound. The raw videos are never
          changed. A table next to the videos maps every frame to the original frame of every camera.
          If a camera has a slightly different or a variable frame rate, one of its frames is
          sometimes used twice or left out; the table shows this in the columns step_<camera>.
Input   : data/throws.csv, results/task2/sync_offsets.csv, data/videos_raw/
Output  : data/videos/cam1/traj012_cam1.mp4, data/videos/cam2/traj012_cam2.mp4,
          data/videos/landing/traj012_landing.mp4, data/videos/traj012_frames.csv
          data/videos/<camera>/<name>_<camera>.mp4, data/videos/<name>_frames.csv   (--keep, --remove)
          Columns of the tables:
            frame            frame of the cut video (for a throw: the frame id), t_s its time in seconds
            segment          1, 2, ...: number of the kept part (always 1 for a throw)
            frame_<camera>   frame of the raw video of this camera that is shown
            step_<camera>    difference to the row before: 1 = next frame, 0 = same frame again,
                             2 = one frame left out (empty in the first row of a part)
            dt_<camera>_ms   how much later (+) or earlier (-) this frame was recorded than the cam1 frame
Run     : python -m src.task2_data_acquisition.task2c_cut_videos [--traj 1 2 3]        (no --traj: all throws)
          python -m src.task2_data_acquisition.task2c_cut_videos --keep 00:10-01:30 02:05-04:40
          python -m src.task2_data_acquisition.task2c_cut_videos --remove 01:30-02:05 [--name session01_short]
          python -m src.task2_data_acquisition.task2c_cut_videos --verify [--traj 1 2 3 | --name session01_short]
          (from project_beer_pong/; times and frames are on the cam1 timeline, a whole number is a frame)
Needs   : ffmpeg and ffprobe on PATH, opencv-python, numpy.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path

import cv2
import numpy as np

from src.common.paths import (LANDING_CAMERA, PROJECT_ROOT, SYNC_CHECK, THROWS, clip_frames_csv,
                              landing_video_path, short_frames_csv, short_video_path, video_path)
from src.task2_data_acquisition.task2a_sync_by_clap import SyncMap, format_time, probe, sync_maps_for, video_file
from src.task2_data_acquisition.task2a_sync_check import FrameReader, open_readers, tile
from src.task2_data_acquisition.task2c_ranges import check_throw, load_throws, parse_position

MAX_CRF = 12                 # quality limit: lower is better, 12 is visually lossless
RAW_FORMATS = {"yuv420p": 1.5, "yuvj420p": 1.5, "yuv420p10le": 3.0}   # bytes per pixel when piped unchanged
MERGE_GAP = 3                # source frames closer together than this are decoded in one run
MAX_DEVIATION = 3.0          # mean grey level difference a cut frame may have to its raw frame
MOVING_LEVEL = 25            # grey level change between neighbouring raw frames that counts as movement
MOVING_PIXELS = 200          # so many moving pixels are needed to tell neighbouring raw frames apart


def rel(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def clip_path(trajectory: int, camera: str) -> Path:
    """Clip of one throw: data/videos/cam1/traj012_cam1.mp4 or data/videos/landing/traj012_landing.mp4"""
    if camera == LANDING_CAMERA:
        return landing_video_path(trajectory)
    return video_path(trajectory, int(camera[3:]))


# --------------------------------------------------------------------------- plan and table
def camera_names(maps: dict[str, SyncMap]) -> list[str]:
    return ["cam1", *maps]


def plan_rows(parts: list[tuple[int, int]], maps: dict[str, SyncMap]) -> list[dict]:
    """Table of a cut that keeps the cam1 frame ranges `parts` (both ends included), one row per frame."""
    fps = next(iter(maps.values())).fps_cam1
    rows = []
    for segment, (first, last) in enumerate(parts, 1):
        previous = None
        for i1 in range(first, last + 1):
            row = {"frame": len(rows), "t_s": f"{len(rows) / fps:.6f}", "segment": segment,
                   "frame_cam1": i1, "step_cam1": "" if previous is None else 1}
            for camera, m in maps.items():
                source = m.frame(i1)
                row[f"frame_{camera}"] = source
                row[f"step_{camera}"] = "" if previous is None else source - previous[f"frame_{camera}"]
                row[f"dt_{camera}_ms"] = f"{m.dt_ms(i1):.3f}"
            rows.append(row)
            previous = row
    return rows


def write_table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_table(path: Path) -> tuple[list[str], dict[str, list[int]]]:
    """(cameras, source frame of every row per camera) of a table written by this script."""
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    cameras = [name[len("frame_"):] for name in rows[0] if name.startswith("frame_")]
    return cameras, {camera: [int(row[f"frame_{camera}"]) for row in rows] for camera in cameras}


def repeats_and_skips(rows: list[dict], camera: str) -> tuple[int, int]:
    steps = [row[f"step_{camera}"] for row in rows if row[f"step_{camera}"] != ""]
    return sum(s == 0 for s in steps), sum(s - 1 for s in steps if s > 1)


# --------------------------------------------------------------------------- ffmpeg
def decode_runs(source: list[int]) -> list[tuple[int, int]]:
    """Ranges of source frames to decode; frames only a few frames apart are joined."""
    runs: list[list[int]] = []
    for index in sorted(set(source)):
        if runs and index - runs[-1][1] <= MERGE_GAP:
            runs[-1][1] = index
        else:
            runs.append([index, index])
    return [(a, b) for a, b in runs]


def cut_camera(raw: Path, outputs: list[tuple[Path, list[int]]], rate: str, crf: int, preset: str) -> None:
    """Write the cut videos of one camera. `outputs`: (file, source frame of every frame), in recording order.

    One ffmpeg process decodes the needed frames of the raw video in order, one more per output
    file encodes them. The frames go through this script unchanged, so each output frame is
    exactly the planned source frame; a frame that is needed twice is written twice.
    """
    info = probe(raw, need_audio=False)
    pix_fmt = info["pix_fmt"] if info["pix_fmt"] in RAW_FORMATS else "yuv420p"
    frame_bytes = int(info["width"] * info["height"] * RAW_FORMATS[pix_fmt])
    runs = decode_runs([s for _, source in outputs for s in source])
    select = "+".join(f"between(n\\,{a}\\,{b})" for a, b in runs)
    if len(select) > 30000:
        raise SystemExit(f"{raw.name}: too many separate parts for one run, cut fewer throws at once (--traj)")
    decoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(raw), "-map", "0:v:0", "-vf", f"select='{select}'",
         "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"],
        stdout=subprocess.PIPE)
    indices = (index for a, b in runs for index in range(a, b + 1))
    current, data = -1, b""

    tags = []          # keep the colour description of the raw video
    for key, option in (("color_space", "-colorspace"), ("color_transfer", "-color_trc"),
                        ("color_primaries", "-color_primaries"), ("color_range", "-color_range")):
        if key in info["color"]:
            tags += [option, info["color"][key]]
    out_fmt = pix_fmt if RAW_FORMATS[pix_fmt] == 1.5 else "yuv420p"      # libx264 output with 8 bit
    try:
        for path, source in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            encoder = subprocess.Popen(
                ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix_fmt,
                 "-s", f"{info['width']}x{info['height']}", "-r", rate, "-i", "-", "-an",
                 "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", out_fmt, "-r", rate,
                 *tags, "-movflags", "+faststart", str(path)],
                stdin=subprocess.PIPE)
            for wanted in source:
                while current < wanted:
                    current = next(indices, None)
                    data = decoder.stdout.read(frame_bytes)
                    if current is None or len(data) != frame_bytes:
                        raise SystemExit(f"{raw.name}: the video ended before frame {wanted}")
                encoder.stdin.write(data)
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise SystemExit(f"ffmpeg could not write {rel(path)}")
            print(f"  wrote {rel(path)}  ({len(source)} frames)")
    finally:
        decoder.stdout.close()
        decoder.kill()
        decoder.wait()


def cut(jobs: list[tuple[Path, list[dict], dict[str, Path]]], video_cam1: str, maps: dict[str, SyncMap],
        crf: int, preset: str) -> None:
    """Cut all jobs of one recording. A job is (table file, rows, output file per camera)."""
    raw = {"cam1": video_file(video_cam1), **{camera: video_file(m.video) for camera, m in maps.items()}}
    rate = probe(raw["cam1"], need_audio=False)["rate"]            # constant frame rate of cam1 as a fraction
    for table, rows, _ in jobs:
        write_table(table, rows)
    for camera in camera_names(maps):
        print(f"{camera}: {raw[camera].name}")
        outputs = [(files[camera], [row[f"frame_{camera}"] for row in rows]) for _, rows, files in jobs]
        cut_camera(raw[camera], outputs, rate, crf, preset)
    for table, rows, _ in jobs:
        notes = [f"{camera}: {r} frames used twice, {s} left out" for camera in maps
                 for r, s in [repeats_and_skips(rows, camera)] if r or s]
        print(f"  wrote {rel(table)}" + (f"  ({'; '.join(notes)})" if notes else ""))


# --------------------------------------------------------------------------- verify
def count_frames(path: Path) -> tuple[int, str]:
    """(number of frames, frame rate) of a cut video, counted from its packets."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets,avg_frame_rate", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout.strip().strip(",")
    rate, count = out.split(",")[:2]
    return int(count), rate


def verify(table: Path, files: dict[str, Path], readers: dict[str, FrameReader], rate: str, samples: int,
           image: Path | None = None) -> list[str]:
    """Check one cut: same frame count in all cameras, and sample frames against the raw videos.

    A sample frame of the cut video is compared with the planned raw frame and with the raw
    frames before and after it. Where something moves, the planned frame must be the most similar
    one on the moving pixels; in a still scene the three raw frames are the same and only the
    deviation from the planned frame is checked.
    """
    problems = []
    cameras, source = read_table(table)
    rows = len(source["cam1"])
    for camera in cameras:
        if not files[camera].exists():
            problems.append(f"{rel(files[camera])} is missing")
            continue
        count, clip_rate = count_frames(files[camera])
        if count != rows:
            problems.append(f"{rel(files[camera])}: {count} frames, the table has {rows}")
        if clip_rate != rate:
            problems.append(f"{rel(files[camera])}: frame rate {clip_rate}, cam1 has {rate}")
    if problems:
        return problems

    picks = sorted(set(np.linspace(0, rows - 1, min(rows, samples)).round().astype(int).tolist()))
    worst, checked, unique, first_images, first_labels = 0.0, 0, 0, [], []
    for camera in cameras:
        clip = FrameReader(files[camera], np.arange(rows) / eval_rate(rate))
        steps = np.diff(source[camera])
        special = [int(k) + 1 for k in np.flatnonzero(steps != 1)[:2]]      # also look at repeated/left out frames
        for k in sorted(set(picks + [s for s in special if s < rows])):
            cut_img = clip.read(k)
            if cut_img is None:
                problems.append(f"{rel(files[camera])}: cannot read frame {k}")
                continue
            wanted = source[camera][k]
            raw = {}
            for neighbour in (wanted - 1, wanted, wanted + 1):
                raw_img = readers[camera].read(neighbour)
                if raw_img is not None and raw_img.shape == cut_img.shape:
                    raw[neighbour] = raw_img
            if wanted not in raw:
                problems.append(f"{rel(files[camera])} frame {k}: raw frame {wanted} cannot be read or has another size")
                continue
            deviation = float(cv2.absdiff(cut_img, raw[wanted]).mean())
            worst, checked = max(worst, deviation), checked + 1
            if deviation > MAX_DEVIATION:
                problems.append(f"{rel(files[camera])} frame {k}: deviation {deviation:.2f} from raw frame {wanted}")
            # pixels that change between the raw frames tell the neighbours apart
            moving = np.zeros(cut_img.shape[:2], bool)
            for neighbour, raw_img in raw.items():
                if neighbour != wanted:
                    moving |= cv2.absdiff(raw_img, raw[wanted]).max(axis=2) > MOVING_LEVEL
            if len(raw) == 3 and moving.sum() >= MOVING_PIXELS:
                diffs = {n: float(cv2.absdiff(cut_img, img)[moving].mean()) for n, img in raw.items()}
                if min(diffs, key=diffs.get) == wanted:
                    unique += 1
                else:
                    problems.append(f"{rel(files[camera])} frame {k}: should be raw frame {wanted}, deviations on "
                                    "the moving pixels " + ", ".join(f"{n}: {d:.2f}" for n, d in diffs.items()))
            if k == picks[0]:
                first_images.append(cut_img)
                first_labels.append(f"{files[camera].name} frame {k} = raw {wanted}")
        clip.close()
    if image is not None and first_images:
        image.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(image), tile(first_images, first_labels))
    print(f"  {table.name}: {rows} frames in each of {len(cameras)} cameras, {checked} sample frames compared "
          f"with the raw videos, largest mean deviation {worst:.2f} grey levels, {unique} of them show movement "
          f"and match only the planned raw frame"
          + ("" if not problems else "  PROBLEMS"))
    return problems


def eval_rate(rate: str) -> float:
    """'120000/1001' -> 119.88"""
    numerator, _, denominator = rate.partition("/")
    return float(numerator) / float(denominator or 1)


# --------------------------------------------------------------------------- command line
def common_range(maps: dict[str, SyncMap]) -> tuple[int, int]:
    """First and last cam1 frame that every camera has recorded."""
    any_map = next(iter(maps.values()))
    first, last = 0, any_map.frames_cam1 - 1
    for m in maps.values():
        first, last = max(first, m.cam1_frame(0)), min(last, m.cam1_frame(m.frames - 1))
    while first < last and any(m.frame(first) < 0 for m in maps.values()):
        first += 1
    while last > first and any(m.frame(last) >= m.frames for m in maps.values()):
        last -= 1
    return first, last


def parse_parts(texts: list[str], fps: float) -> list[tuple[int, int]]:
    """['00:10-01:30', '8700-8904'] -> sorted cam1 frame ranges, overlapping ones joined."""
    parts = []
    for text in texts:
        start, separator, end = text.partition("-")
        try:
            if not separator:
                raise ValueError("expected FROM-TO")
            a, b = parse_position(start, fps), parse_position(end, fps)
        except ValueError as error:
            raise SystemExit(f"cannot read the part {text!r}: {error} (e.g. 00:10-01:30 or 1200-10800)") from None
        if b <= a:
            raise SystemExit(f"part {text!r}: the end must be after the start")
        parts.append((a, b))
    joined: list[list[int]] = []
    for a, b in sorted(parts):
        if joined and a <= joined[-1][1] + 1:
            joined[-1][1] = max(joined[-1][1], b)
        else:
            joined.append([a, b])
    return [(a, b) for a, b in joined]


def kept_parts(keep: list[str] | None, remove: list[str] | None, maps: dict[str, SyncMap]) -> list[tuple[int, int]]:
    """cam1 frame ranges of the shortened recording, limited to what all cameras have recorded."""
    fps = next(iter(maps.values())).fps_cam1
    first, last = common_range(maps)
    print(f"all cameras together cover cam1 frames {first}-{last} "
          f"({format_time(first / fps)} to {format_time(last / fps)})")
    if keep:
        parts = parse_parts(keep, fps)
    else:
        parts, start = [], first
        for a, b in parse_parts(remove, fps):
            if a > start:
                parts.append((start, a - 1))
            start = max(start, b + 1)
        if start <= last:
            parts.append((start, last))
    limited = [(max(a, first), min(b, last)) for a, b in parts if a <= last and b >= first]
    if limited != parts:
        print("NOTE: the parts were limited to the range that all cameras cover")
    if not limited:
        raise SystemExit("nothing is left to keep")
    for a, b in limited:
        print(f"  keep cam1 frames {a}-{b}  ({format_time(a / fps)} to {format_time(b / fps)}, "
              f"{(b - a + 1) / fps:.2f} s)")
    return limited


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--traj", type=int, nargs="+", help="clips of these throws (default: all throws)")
    parser.add_argument("--keep", nargs="+", metavar="FROM-TO", help="shortened recording: keep only these parts")
    parser.add_argument("--remove", nargs="+", metavar="FROM-TO", help="shortened recording: remove these parts")
    parser.add_argument("--name", help="name of the shortened recording (default: <recording>_short)")
    parser.add_argument("--video", help="cam1 recording for --keep/--remove, relative to data/videos_raw/ "
                                        "(only needed with more than one synchronized recording)")
    parser.add_argument("--crf", type=int, default=MAX_CRF, help=f"x264 quality, at most {MAX_CRF} (lower = better)")
    parser.add_argument("--preset", default="medium", help="x264 speed preset (default medium)")
    parser.add_argument("--samples", type=int, default=5, help="frames per video that are compared with the raw video")
    parser.add_argument("--verify", action="store_true", help="only check cut videos that already exist")
    args = parser.parse_args()
    if not 0 <= args.crf <= MAX_CRF:
        parser.error(f"--crf must be between 0 and {MAX_CRF}")
    if args.keep and args.remove:
        parser.error("use either --keep or --remove")
    short = bool(args.keep or args.remove or args.name)
    if short and args.traj:
        parser.error("--traj cuts clips of throws and cannot be combined with --keep, --remove or --name")

    # jobs per recording: (table file, rows, output file per camera, image for the check)
    recordings: dict[str, list] = {}
    if short:
        maps = sync_maps_for(args.video)
        video_cam1 = next(iter(maps.values())).video_cam1
        name = args.name or Path(video_cam1).stem.removesuffix("_cam1") + "_short"
        files = {camera: short_video_path(name, LANDING_CAMERA if camera == LANDING_CAMERA else int(camera[3:]))
                 for camera in camera_names(maps)}
        rows = None if args.verify else plan_rows(kept_parts(args.keep, args.remove, maps), maps)
        if not args.verify and not (args.keep or args.remove):
            parser.error("give the parts with --keep or --remove")
        recordings[video_cam1] = [(short_frames_csv(name), rows, files, SYNC_CHECK / f"cut_{name}.png")]
    else:
        throws = load_throws()
        if not throws:
            raise SystemExit(f"{rel(THROWS)} is empty: enter the ranges first (task2c_mark_throws or task2c_ranges)")
        if args.traj:
            unknown = sorted(set(args.traj) - {t.trajectory for t in throws})
            if unknown:
                raise SystemExit(f"not in {rel(THROWS)}: trajectories {unknown}")
        chosen = [t for t in throws if not args.traj or t.trajectory in set(args.traj)]
        errors = [e for t in chosen for e in check_throw(t, throws, sync_maps_for(t.video_cam1))]
        if errors:
            raise SystemExit("ranges in data/throws.csv are not valid:\n  " + "\n  ".join(dict.fromkeys(errors)))
        picks = set(np.linspace(0, len(chosen) - 1, min(len(chosen), 5)).round().astype(int).tolist())
        for n, throw in enumerate(sorted(chosen, key=lambda t: (t.video_cam1, t.start))):
            maps = sync_maps_for(throw.video_cam1)
            files = {camera: clip_path(throw.trajectory, camera) for camera in camera_names(maps)}
            rows = None if args.verify else plan_rows([(throw.start, throw.end)], maps)
            image = SYNC_CHECK / f"cut_traj{throw.trajectory:03d}.png" if n in picks else None
            recordings.setdefault(throw.video_cam1, []).append((clip_frames_csv(throw.trajectory), rows, files, image))

    problems = []
    for video_cam1, jobs in recordings.items():
        maps = sync_maps_for(video_cam1)
        if not args.verify:
            cut([(table, rows, files) for table, rows, files, _ in jobs], video_cam1, maps, args.crf, args.preset)
        print("check of the cut videos:")
        rate = probe(video_file(video_cam1), need_audio=False)["rate"]
        readers = open_readers(video_cam1, maps)
        for table, _, files, image in jobs:
            if not table.exists():
                problems.append(f"{rel(table)} is missing: cut the videos first")
                continue
            problems += verify(table, files, readers, rate, args.samples, image)
    if problems:
        raise SystemExit("PROBLEMS:\n  " + "\n  ".join(problems))
    print("ok: same number of frames in all cameras, the sample frames match the raw videos")


if __name__ == "__main__":
    main()

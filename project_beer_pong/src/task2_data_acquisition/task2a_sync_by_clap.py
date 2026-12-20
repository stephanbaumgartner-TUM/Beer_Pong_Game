"""Synchronize the two cameras via their audio tracks (clap) and store the frame mapping.

Purpose : Task 2a. Both cameras recorded the clap (and every other sound). The script
          cross-correlates the onset envelopes of both audio tracks, estimates the time
          offset and the clock drift between the cameras and stores, per video pair, the
          linear mapping  t_cam2 = a_s + b * t_cam1  (seconds on the two video timelines).
          Frame i of cam1 then matches frame round((a_s + b * i / fps_cam1) * fps_cam2) of cam2.
Input   : data/videos_raw/cam1/*, data/videos_raw/cam2/* (paired by sorted file name),
          or one pair given explicitly with --cam1 and --cam2.
Output  : results/task2/sync_offsets.csv (one row per video pair) and a report on the console.
Run     : python -m src.task2_data_acquisition.task2a_sync_by_clap          (from project_beer_pong/)
          python -m src.task2_data_acquisition.task2a_sync_by_clap --cam1 A.MP4 --cam2 B.MP4
Needs   : ffmpeg and ffprobe on PATH, numpy, scipy.
Check   : open the pair in task2c_mark_throws and press "c": both views must show the clap.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from dataclasses import asdict, dataclass, fields
from fractions import Fraction
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

from src.common.paths import PROJECT_ROOT, VIDEOS_RAW, results_dir

SYNC_CSV = results_dir(2) / "sync_offsets.csv"
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".avi"}

AUDIO_SR = 8000      # decoding rate of the audio; enough for the attack of a clap
ENV_SR = 1000        # rate of the onset envelope -> 1 ms resolution (0.12 frames at 120 fps)
CLAP_WINDOW_S = 60   # the clap is searched in the first seconds of cam1 that both cameras cover
WIN_S = 10           # windows in which the offset is measured along the recording
ANCHOR_SEARCH_S = 0.3  # search range around the coarse offset at the clap
TRACK_SEARCH_S = 0.05  # search range around the previous window's offset (follows the drift)
MIN_QUALITY = 6.0    # peak-to-sidelobe ratio a window needs to count (wrong matches give 2 to 3)


# --------------------------------------------------------------------------- ffmpeg helpers
def probe(path: Path) -> dict:
    """Frame rate, frame count and start times of the first video and audio stream."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,avg_frame_rate,r_frame_rate,start_time,nb_frames,duration,width,height",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    streams = json.loads(out)["streams"]
    video = next((s for s in streams if s["codec_type"] == "video"), None)
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    if video is None or audio is None:
        raise SystemExit(f"{path.name}: needs a video and an audio track")
    rate = video.get("avg_frame_rate", "0/0")
    if rate in ("0/0", "0"):
        rate = video["r_frame_rate"]
    return {
        "fps": float(Fraction(rate)),
        "frames": int(video.get("nb_frames") or 0),
        "width": int(video["width"]),
        "height": int(video["height"]),
        "video_start": float(video.get("start_time") or 0.0),
        "audio_start": float(audio.get("start_time") or 0.0),
    }


def onset_envelope(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Audio -> (loudness, onset strength), both at ENV_SR.

    The high-pass removes hum and wind; loudness is the RMS in 1 ms blocks, smoothed
    over 3 ms; onset strength keeps only its rises over 2 ms, so sharp attacks
    (clap, ball bounce) give peaks and steady noise gives almost nothing.
    """
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1",
         "-ar", str(AUDIO_SR), "-f", "f32le", "-"],
        capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).astype(np.float64)
    sos = signal.butter(4, 1000, "highpass", fs=AUDIO_SR, output="sos")
    y = signal.sosfiltfilt(sos, x) ** 2
    step = AUDIO_SR // ENV_SR
    n = len(y) // step
    loud = np.sqrt(y[: n * step].reshape(n, step).mean(axis=1))
    loud = np.convolve(loud, np.ones(3) / 3, mode="same")
    onset = np.zeros_like(loud)
    onset[2:] = loud[2:] - loud[:-2]
    onset[onset < 0] = 0.0
    return loud, onset / (onset.std() + 1e-12)


# --------------------------------------------------------------------------- correlation
def _peak(scores: np.ndarray, exclude: int) -> tuple[float, float]:
    """Sub-sample position of the maximum (parabola) and its peak-to-sidelobe ratio.

    The ratio compares the peak with all scores more than `exclude` samples away from it.
    """
    k = int(np.argmax(scores))
    pos = float(k)
    if 0 < k < len(scores) - 1:
        y0, y1, y2 = scores[k - 1], scores[k], scores[k + 1]
        denom = y0 - 2 * y1 + y2
        if denom != 0:
            pos += 0.5 * (y0 - y2) / denom
    side = np.ones(len(scores), bool)
    side[max(0, k - exclude): k + exclude + 1] = False
    if side.sum() < 10:
        return pos, 0.0
    rest = scores[side]
    return pos, float((scores[k] - rest.mean()) / (rest.std() + 1e-12))


def global_lag(e1: np.ndarray, e2: np.ndarray) -> tuple[float, float]:
    """Coarse lag L in envelope samples with e1[n] ~ e2[n - L], over the full recordings."""
    c = signal.correlate(e1 - e1.mean(), e2 - e2.mean(), mode="full", method="fft")
    lags = signal.correlation_lags(len(e1), len(e2), mode="full")
    pos, quality = _peak(c, exclude=200)
    return float(np.interp(pos, np.arange(len(lags)), lags)), quality


def local_lag(e1: np.ndarray, e2: np.ndarray, start: int, stop: int, lag0: int, margin: int):
    """(lag, quality) inside the cam1 window [start, stop), searched in lag0 +- margin.

    None if the window leaves one of the recordings or has no clear peak.
    """
    lo, hi = start - lag0 - margin, stop - lag0 + margin
    if start < 0 or stop > len(e1) or lo < 0 or hi > len(e2):
        return None
    seg1 = e1[start:stop]
    if seg1.max() <= 0:
        return None
    windows = sliding_window_view(e2[lo:hi], stop - start)   # row r <-> lag = lag0 + margin - r
    pos, quality = _peak(windows @ seg1, exclude=10)
    if quality < MIN_QUALITY:
        return None
    return lag0 + margin - pos, quality


# --------------------------------------------------------------------------- mapping
@dataclass
class SyncMap:
    video_cam1: str          # relative to data/videos_raw/ (or absolute)
    video_cam2: str
    fps_cam1: float
    fps_cam2: float
    a_s: float               # t_cam2 = a_s + b * t_cam1, video timelines in seconds
    b: float
    clap_frame_cam1: float
    clap_frame_cam2: float
    offset_frames: float     # clap_frame_cam2 - clap_frame_cam1
    drift_ms_per_min: float  # how much cam2 runs ahead of cam1 per minute
    windows_used: int
    quality: float           # median peak-to-sidelobe ratio of the windows (> 10 clear, < 6 rejected)

    def cam2_time(self, t1: float) -> float:
        return self.a_s + self.b * t1

    def cam2_frame(self, i1: int) -> int:
        """Index of the cam2 frame recorded at the same moment as cam1 frame i1."""
        return int(round(self.cam2_time(i1 / self.fps_cam1) * self.fps_cam2))

    def cam1_frame(self, i2: int) -> int:
        return int(round((i2 / self.fps_cam2 - self.a_s) / self.b * self.fps_cam1))


def video_file(name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else VIDEOS_RAW / path


def _store_name(path: Path) -> str:
    path = path.resolve()
    try:
        return path.relative_to(VIDEOS_RAW.resolve()).as_posix()
    except ValueError:
        return str(path)


def track_lag(e1: np.ndarray, e2: np.ndarray, anchor: int, lag_anchor: float) -> np.ndarray:
    """Measure the lag in WIN_S windows, walking from the clap to both ends of the recording.

    Each window searches near the lag of its neighbour, so a slow drift is followed.
    Returns rows (window centre in cam1 samples, lag in samples, quality).
    """
    win, margin = WIN_S * ENV_SR, int(TRACK_SEARCH_S * ENV_SR)
    points = []
    for direction in (1, -1):
        lag = lag_anchor
        start = anchor if direction == 1 else anchor - win
        misses = 0
        while 0 <= start and start + win <= len(e1) and misses < 30:      # gives up after 5 min without usable sound
            found = local_lag(e1, e2, start, start + win, int(round(lag)), margin)
            if found is None:
                misses += 1
            else:
                lag, misses = found[0], 0
                points.append((start + win / 2, lag, found[1]))
            start += direction * win
    return np.array(sorted(points)).reshape(-1, 3)


def synchronize(cam1: Path, cam2: Path) -> SyncMap:
    p1, p2 = probe(cam1), probe(cam2)
    loud1, e1 = onset_envelope(cam1)
    _, e2 = onset_envelope(cam2)

    lag_coarse, _ = global_lag(e1, e2)

    # clap = loudest moment of cam1 in the first CLAP_WINDOW_S seconds both cameras cover
    first = max(0, int(round(lag_coarse)))
    clap_n1 = first + int(np.argmax(loud1[first: first + CLAP_WINDOW_S * ENV_SR]))

    # anchor: offset at the clap with a wider search, then follow it along the recording
    win = WIN_S * ENV_SR
    anchor = max(first, clap_n1 - win // 2)
    at_clap = local_lag(e1, e2, anchor, anchor + win, int(round(lag_coarse)),
                        int(ANCHOR_SEARCH_S * ENV_SR))
    lag_anchor = at_clap[0] if at_clap else lag_coarse
    points = track_lag(e1, e2, anchor, lag_anchor)

    if len(points) >= 2 and np.ptp(points[:, 0]) >= 30 * ENV_SR:
        slope, intercept = np.polyfit(points[:, 0], points[:, 1], 1)
        keep = np.abs(points[:, 1] - (intercept + slope * points[:, 0])) <= 2.0   # ms
        if 2 <= keep.sum() < len(points):
            slope, intercept = np.polyfit(points[keep, 0], points[keep, 1], 1)
        windows_used = int(keep.sum())
    else:
        # recording too short to see a drift: constant offset
        slope = 0.0
        intercept = float(np.median(points[:, 1])) if len(points) else lag_anchor
        windows_used = len(points)
    quality = float(np.median(points[:, 2])) if len(points) else 0.0

    # lag(n1) = intercept + slope * n1 (samples); audio: t2a = t1a - lag / ENV_SR
    # video time = audio time + audio_start - video_start (per camera)
    c0, c1 = intercept / ENV_SR, slope
    b = 1.0 - c1
    a_s = b * (p1["video_start"] - p1["audio_start"]) - c0 + p2["audio_start"] - p2["video_start"]

    t_clap1 = clap_n1 / ENV_SR + p1["audio_start"] - p1["video_start"]
    clap_f1 = t_clap1 * p1["fps"]
    clap_f2 = (a_s + b * t_clap1) * p2["fps"]
    return SyncMap(
        video_cam1=_store_name(cam1), video_cam2=_store_name(cam2),
        fps_cam1=p1["fps"], fps_cam2=p2["fps"], a_s=a_s, b=b,
        clap_frame_cam1=clap_f1, clap_frame_cam2=clap_f2, offset_frames=clap_f2 - clap_f1,
        drift_ms_per_min=-c1 * 60_000, windows_used=windows_used, quality=quality)


# --------------------------------------------------------------------------- csv
def load_sync_maps() -> list[SyncMap]:
    if not SYNC_CSV.exists():
        raise SystemExit(f"{SYNC_CSV.relative_to(PROJECT_ROOT)} missing: run task2a_sync_by_clap first")
    types = {f.name: f.type for f in fields(SyncMap)}
    with SYNC_CSV.open(newline="") as fh:
        return [SyncMap(**{k: (v if types[k] == "str" else
                               int(v) if types[k] == "int" else float(v)) for k, v in row.items()})
                for row in csv.DictReader(fh)]


def find_sync_map(video_cam1: str, video_cam2: str | None = None) -> SyncMap:
    for m in load_sync_maps():
        if m.video_cam1 == video_cam1 and (video_cam2 is None or m.video_cam2 == video_cam2):
            return m
    raise SystemExit(f"no sync entry for {video_cam1}: run task2a_sync_by_clap for this pair")


def save_sync_maps(new: list[SyncMap]) -> None:
    old = load_sync_maps() if SYNC_CSV.exists() else []
    replaced = {m.video_cam1 for m in new}
    rows = [m for m in old if m.video_cam1 not in replaced] + new
    rows.sort(key=lambda m: m.video_cam1)
    SYNC_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SYNC_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[f.name for f in fields(SyncMap)])
        writer.writeheader()
        for m in rows:
            writer.writerow({k: (f"{v:.9g}" if isinstance(v, float) else v) for k, v in asdict(m).items()})


def video_pairs() -> list[tuple[Path, Path]]:
    lists = [sorted(p for p in (VIDEOS_RAW / f"cam{c}").iterdir()
                    if p.suffix.lower() in VIDEO_SUFFIXES and not p.name.startswith("."))
             for c in (1, 2)]
    if len(lists[0]) != len(lists[1]):
        raise SystemExit(f"cam1 has {len(lists[0])} videos, cam2 has {len(lists[1])}: "
                         "pair them explicitly with --cam1 and --cam2")
    return list(zip(*lists))


def report(m: SyncMap) -> None:
    print(f"{m.video_cam1}  <->  {m.video_cam2}")
    print(f"  fps            {m.fps_cam1:.3f} / {m.fps_cam2:.3f}")
    print(f"  clap           cam1 frame {m.clap_frame_cam1:.1f}, cam2 frame {m.clap_frame_cam2:.1f}"
          f"  -> offset {m.offset_frames:+.2f} frames")
    print(f"  drift          {m.drift_ms_per_min:+.2f} ms/min ({m.windows_used} windows)")
    print(f"  peak quality   {m.quality:.1f}")
    if m.quality < 8 or m.windows_used == 0:
        print("  WARNING: weak correlation peak, check the clap visually (key c in the viewer)")
    if abs(m.fps_cam1 - m.fps_cam2) > 1e-3:
        print("  NOTE: different frame rates, the mapping takes care of it")
    one_frame_ms = 1000 / m.fps_cam1
    if abs(m.drift_ms_per_min) > 0.5 * one_frame_ms:
        print("  NOTE: drift exceeds half a frame per minute, the mapping corrects it")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cam1", type=Path, help="one cam1 video (default: all in data/videos_raw/)")
    parser.add_argument("--cam2", type=Path, help="the matching cam2 video")
    args = parser.parse_args()

    if (args.cam1 is None) != (args.cam2 is None):
        parser.error("give both --cam1 and --cam2, or neither")
    pairs = [(args.cam1, args.cam2)] if args.cam1 else video_pairs()
    if not pairs:
        raise SystemExit("no videos in data/videos_raw/cam1 and cam2")

    results = []
    for cam1, cam2 in pairs:
        m = synchronize(cam1, cam2)
        report(m)
        results.append(m)
    save_sync_maps(results)
    print(f"saved {len(results)} pair(s) to {SYNC_CSV.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

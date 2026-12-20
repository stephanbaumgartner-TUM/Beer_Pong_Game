"""Synchronize all cameras via their audio tracks (clap) and store the frame mappings.

Purpose : Task 2a. All cameras recorded the claps (and every other sound). The script
          cross-correlates the onset envelopes of the audio tracks, estimates the time
          offset and the clock drift of every camera against cam1 and stores, per camera,
          the linear mapping  t_cam = a_s + b * t_cam1  (seconds on the video timelines).
          Frame i of cam1 then matches frame round((a_s + b * i / fps_cam1) * fps_cam) of
          that camera. The cam1 timeline is the reference of the whole project.
          The script also lists all sharp sounds heard by cam1 and marks which of them
          are claps (the mark tool jumps from clap to clap; ball impacts are not claps).
Input   : data/videos_raw/cam1/*, cam2/*, landing/* (matched by sorted file name),
          or one recording given explicitly with --cam1, --cam2 and --landing.
Output  : results/task2/sync_offsets.csv  (one row per camera and recording),
          results/task2/sound_events.csv  (claps and other sharp sounds, cam1 timeline)
          and a report on the console.
Run     : python -m src.task2_data_acquisition.task2a_sync_by_clap          (from project_beer_pong/)
          python -m src.task2_data_acquisition.task2a_sync_by_clap --cam1 A.MP4 --cam2 B.MP4 --landing C.MP4
          python -m src.task2_data_acquisition.task2a_sync_by_clap --clap-level-db 10 --shift-ms cam2=-2.5
Needs   : ffmpeg and ffprobe on PATH, numpy, scipy.
Check   : python -m src.task2_data_acquisition.task2a_sync_check   (writes images of all cameras
          at the clap and at two ball impacts), or key c in task2c_mark_throws.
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

from src.common.paths import LANDING_CAMERA, PROJECT_ROOT, SOUND_EVENTS, SYNC_OFFSETS, VIDEOS_RAW, raw_video_dir

SYNC_CSV = SYNC_OFFSETS
EVENTS_CSV = SOUND_EVENTS
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".avi"}
OTHER_CAMERAS = ("cam2", LANDING_CAMERA)   # every camera in this list is mapped onto cam1

AUDIO_SR = 8000      # decoding rate of the audio; enough for the attack of a clap
ENV_SR = 1000        # rate of the onset envelope -> 1 ms resolution (0.12 frames at 120 fps)
CLAP_WINDOW_S = 60   # fallback: the clap is searched in the first seconds of cam1 that both cameras cover
WIN_S = 10           # windows in which the offset is measured along the recording
ANCHOR_SEARCH_S = 0.3  # search range around the coarse offset at the clap
TRACK_SEARCH_S = 0.05  # search range around the previous window's offset (follows the drift)
MIN_QUALITY = 6.0    # peak-to-sidelobe ratio a window needs to count (wrong matches give 2 to 3)

# --- sound events (claps and other sharp sounds) heard by cam1
FEATURE_SR = 16000        # decoding rate for the spectrum of an event
EVENT_MIN_SIGMA = 8.0     # onset strength (in standard deviations) a sound needs to be listed
EVENT_MIN_GAP_S = 0.06    # sounds closer together than this count as one event
EVENT_MIN_LEVEL_DB = -40  # quieter events (relative to the loudest one) are not listed
CLAP_SEARCH_DB = 25.0     # the loudness gap between claps and other sounds is searched in the top 25 dB
CLAP_MIN_GAP_DB = 6.0     # smaller gaps do not separate claps from other sounds reliably
CLAP_FALLBACK_DB = 12.0   # without a clear gap: clap = at most this far below the loudest event
CLAP_MIN_DISTANCE_S = 0.5  # two claps are at least this far apart


# --------------------------------------------------------------------------- ffmpeg helpers
def probe(path: Path, need_audio: bool = True) -> dict:
    """Frame rate, frame count, size and start times of the first video and audio stream."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,avg_frame_rate,r_frame_rate,start_time,nb_frames,duration,"
         "width,height,sample_rate,color_space,color_transfer,color_primaries:format=duration,size",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    streams = info["streams"]
    video = next((s for s in streams if s["codec_type"] == "video"), None)
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    if video is None:
        raise SystemExit(f"{path.name}: no video stream")
    if audio is None and need_audio:
        raise SystemExit(f"{path.name}: no audio track, the synchronization by sound needs one")
    rate = video.get("avg_frame_rate", "0/0")
    if rate in ("0/0", "0"):
        rate = video["r_frame_rate"]
    frames = int(video.get("nb_frames") or 0)
    if frames == 0:     # some containers do not store the frame count: count the packets
        counted = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
             "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True).stdout.strip().strip(",")
        frames = int(counted or 0)
    return {
        "fps": float(Fraction(rate)),
        "rate": rate,                                   # frame rate as a fraction, e.g. 120000/1001
        "nominal_rate": video.get("r_frame_rate", rate),
        "frames": frames,
        "width": int(video["width"]),
        "height": int(video["height"]),
        "codec": video.get("codec_name", ""),
        "duration": float(video.get("duration") or info.get("format", {}).get("duration") or 0.0),
        "size_bytes": int(info.get("format", {}).get("size") or 0),
        "video_start": float(video.get("start_time") or 0.0),
        "has_audio": audio is not None,
        "audio_codec": audio.get("codec_name", "") if audio else "",
        "audio_rate": int(audio.get("sample_rate") or 0) if audio else 0,
        "audio_start": float(audio.get("start_time") or 0.0) if audio else 0.0,
        "color": {key: video[key] for key in ("color_space", "color_transfer", "color_primaries")
                  if video.get(key) not in (None, "unknown")},
    }


def decode_audio(path: Path, rate: int) -> np.ndarray:
    """First audio track as mono float32 samples at `rate` Hz."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1",
         "-ar", str(rate), "-f", "f32le", "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def onset_envelope(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Audio -> (loudness, onset strength), both at ENV_SR.

    The high-pass removes hum and wind; loudness is the RMS in 1 ms blocks, smoothed
    over 3 ms; onset strength keeps only its rises over 2 ms, so sharp attacks
    (clap, ball bounce) give peaks and steady noise gives almost nothing.
    """
    x = decode_audio(path, AUDIO_SR).astype(np.float64)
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


# --------------------------------------------------------------------------- mapping
@dataclass
class SyncMap:
    """Time mapping of one camera onto cam1:  t_camera = a_s + b * t_cam1  (video timelines, seconds)."""
    camera: str              # "cam2" or "landing": the camera that is mapped onto cam1
    video_cam1: str          # relative to data/videos_raw/ (or absolute)
    video: str               # recording of `camera`
    fps_cam1: float
    fps: float               # frame rate of `camera`
    frames_cam1: int         # number of frames of the cam1 recording
    frames: int              # number of frames of the recording of `camera`
    a_s: float               # t_camera = a_s + b * t_cam1 (includes shift_ms)
    b: float
    shift_ms: float          # manual correction that was added to the offset found by sound
    clap_frame_cam1: float   # reference clap, cam1 frame
    clap_frame: float        # the same clap in `camera`
    offset_frames: float     # clap_frame - clap_frame_cam1
    drift_ms_per_min: float  # how much `camera` runs ahead of cam1 per minute
    windows_used: int
    quality: float           # median peak-to-sidelobe ratio of the windows (> 10 clear, < 6 rejected)
    residual_ms: float       # scatter of the window offsets around the fitted line (standard deviation)

    def time(self, t1: float) -> float:
        """Time on the timeline of `camera` that belongs to cam1 time t1."""
        return self.a_s + self.b * t1

    def frame_exact(self, i1: float) -> float:
        """Position on the frame axis of `camera` at the moment of cam1 frame i1 (not rounded)."""
        return self.time(i1 / self.fps_cam1) * self.fps

    def frame(self, i1: int) -> int:
        """Index of the frame of `camera` recorded closest to the moment of cam1 frame i1."""
        return int(round(self.frame_exact(i1)))

    def cam1_frame(self, i: int) -> int:
        """Inverse mapping: cam1 frame closest to frame i of `camera`."""
        return int(round((i / self.fps - self.a_s) / self.b * self.fps_cam1))

    def dt_ms(self, i1: int) -> float:
        """Time by which the chosen frame of `camera` was recorded after cam1 frame i1 (ms).

        Between -0.5 and +0.5 frame periods of `camera`: the cameras are not triggered together.
        """
        return (self.frame(i1) - self.frame_exact(i1)) / self.fps / self.b * 1000.0


@dataclass
class SoundEvent:
    """One sharp sound heard by cam1."""
    video_cam1: str
    t_s: float           # cam1 video time at which the sound starts
    frame_cam1: int      # cam1 frame in which the sound starts
    level_db: float      # loudness relative to the loudest event of the recording (0 = loudest)
    centroid_hz: float   # centre of the spectrum of the first 30 ms (0.5 to 8 kHz)
    kind: str            # "clap" or "other" (ball impact, bounce, voice, ...)


def video_file(name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else VIDEOS_RAW / path


def _store_name(path: Path) -> str:
    path = path.resolve()
    try:
        return path.relative_to(VIDEOS_RAW.resolve()).as_posix()
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------- sound events
def _mark_claps(levels_db: np.ndarray, times_s: np.ndarray, clap_level_db: float | None) -> tuple[np.ndarray, dict]:
    """Decide which events are claps: by loudness, claps are much louder than ball impacts.

    Without a given threshold the largest gap in the sorted loudness values (top CLAP_SEARCH_DB)
    separates claps from the rest. Returns (is_clap, info for the report).
    """
    order = np.sort(levels_db)[::-1]
    info = {"threshold_db": None, "separation_db": None, "auto": clap_level_db is None}
    if clap_level_db is not None:
        threshold = -abs(clap_level_db)
    elif len(order) < 2:
        threshold = -CLAP_FALLBACK_DB
    else:
        gaps = order[:-1] - order[1:]
        candidates = np.flatnonzero(order[:-1] >= -CLAP_SEARCH_DB)
        best = candidates[int(np.argmax(gaps[candidates]))]
        if gaps[best] >= CLAP_MIN_GAP_DB:
            threshold = float((order[best] + order[best + 1]) / 2)
            info["separation_db"] = float(gaps[best])
        else:
            threshold = -CLAP_FALLBACK_DB
    info["threshold_db"] = threshold
    is_clap = levels_db >= threshold
    # two claps are never closer than CLAP_MIN_DISTANCE_S: keep the louder one
    for i in np.argsort(-levels_db):
        if is_clap[i]:
            near = np.abs(times_s - times_s[i]) < CLAP_MIN_DISTANCE_S
            near[i] = False
            is_clap[near & (levels_db <= levels_db[i])] = False
    return is_clap, info


def sound_events(cam1: Path, p1: dict, loud: np.ndarray, onset: np.ndarray,
                 clap_level_db: float | None = None) -> tuple[list[SoundEvent], dict]:
    """All sharp sounds of the cam1 audio track with their loudness, spectrum and kind."""
    peaks, _ = signal.find_peaks(onset, height=EVENT_MIN_SIGMA, distance=int(EVENT_MIN_GAP_S * ENV_SR))
    if len(peaks) == 0:
        return [], {"threshold_db": None, "separation_db": None, "auto": clap_level_db is None}
    level = np.array([loud[max(0, k - 1): k + 15].max() for k in peaks])
    level_db = 20 * np.log10(level / level.max() + 1e-12)
    keep = level_db >= EVENT_MIN_LEVEL_DB
    peaks, level_db = peaks[keep], level_db[keep]
    starts = peaks - 1                                   # the steepest rise is one sample after the start
    t_video = starts / ENV_SR + p1["audio_start"] - p1["video_start"]

    # spectrum of the first 30 ms of every event
    audio = decode_audio(cam1, FEATURE_SR)
    n_fft = 512
    freqs = np.fft.rfftfreq(n_fft, 1 / FEATURE_SR)
    band = (freqs >= 500) & (freqs <= 8000)
    centroid = np.zeros(len(starts))
    for j, n in enumerate(starts):
        a = int(round((n / ENV_SR - 0.002) * FEATURE_SR))
        seg = audio[max(0, a): max(0, a) + n_fft]
        if len(seg) < n_fft:
            continue
        power = np.abs(np.fft.rfft(seg * np.hanning(n_fft))) ** 2
        centroid[j] = float((freqs[band] * power[band]).sum() / (power[band].sum() + 1e-20))

    is_clap, info = _mark_claps(level_db, t_video, clap_level_db)
    name = _store_name(cam1)
    events = [SoundEvent(video_cam1=name, t_s=float(t), frame_cam1=max(0, int(np.floor(t * p1["fps"]))),
                         level_db=float(db), centroid_hz=float(c), kind="clap" if clap else "other")
              for t, db, c, clap in zip(t_video, level_db, centroid, is_clap)]
    return events, info


# --------------------------------------------------------------------------- synchronization
def fit_mapping(camera: str, cam1: Path, other: Path, p1: dict, loud1: np.ndarray, e1: np.ndarray,
                events: list[SoundEvent], shift_ms: float = 0.0) -> SyncMap:
    """Offset and drift of one camera against cam1 from the two audio tracks."""
    p2 = probe(other)
    _, e2 = onset_envelope(other)

    lag_coarse, _ = global_lag(e1, e2)

    # reference clap: the first detected clap that both cameras cover; without a detected clap
    # the loudest moment of cam1 in the first CLAP_WINDOW_S seconds both cameras cover
    first = max(0, int(round(lag_coarse)))
    last = min(len(e1), int(round(lag_coarse)) + len(e2))
    to_sample = lambda t: int(round((t - p1["audio_start"] + p1["video_start"]) * ENV_SR))
    claps = [to_sample(ev.t_s) for ev in events if ev.kind == "clap" and first <= to_sample(ev.t_s) < last]
    if claps:
        clap_n1 = claps[0]
    else:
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
        residual = points[keep, 1] - (intercept + slope * points[keep, 0]) if keep.sum() >= 2 else np.zeros(1)
    else:
        # recording too short to see a drift: constant offset
        slope = 0.0
        intercept = float(np.median(points[:, 1])) if len(points) else lag_anchor
        windows_used = len(points)
        residual = points[:, 1] - intercept if len(points) else np.zeros(1)
    quality = float(np.median(points[:, 2])) if len(points) else 0.0

    # lag(n1) = intercept + slope * n1 (samples); audio: t2a = t1a - lag / ENV_SR
    # video time = audio time + audio_start - video_start (per camera)
    c0, c1 = intercept / ENV_SR, slope
    b = 1.0 - c1
    a_s = b * (p1["video_start"] - p1["audio_start"]) - c0 + p2["audio_start"] - p2["video_start"]
    a_s += shift_ms / 1000.0

    t_clap1 = clap_n1 / ENV_SR + p1["audio_start"] - p1["video_start"]
    clap_f1 = t_clap1 * p1["fps"]
    clap_f2 = (a_s + b * t_clap1) * p2["fps"]
    return SyncMap(
        camera=camera, video_cam1=_store_name(cam1), video=_store_name(other),
        fps_cam1=p1["fps"], fps=p2["fps"], frames_cam1=p1["frames"], frames=p2["frames"],
        a_s=a_s, b=b, shift_ms=shift_ms,
        clap_frame_cam1=clap_f1, clap_frame=clap_f2, offset_frames=clap_f2 - clap_f1,
        drift_ms_per_min=-c1 * 60_000, windows_used=windows_used, quality=quality,
        residual_ms=float(np.std(residual)))


def synchronize(videos: dict[str, Path], shifts: dict[str, float] | None = None,
                clap_level_db: float | None = None) -> tuple[list[SyncMap], list[SoundEvent], dict]:
    """Map every camera of one recording onto cam1 and list the sound events of cam1.

    `videos` maps "cam1", "cam2" and optionally "landing" to the video files.
    """
    shifts = shifts or {}
    cam1 = videos["cam1"]
    p1 = probe(cam1)
    loud1, e1 = onset_envelope(cam1)
    events, info = sound_events(cam1, p1, loud1, e1, clap_level_db)
    maps = [fit_mapping(camera, cam1, videos[camera], p1, loud1, e1, events, shifts.get(camera, 0.0))
            for camera in OTHER_CAMERAS if camera in videos]
    return maps, events, info


# --------------------------------------------------------------------------- csv
def _read_rows(path: Path, cls) -> list:
    types = {f.name: f.type for f in fields(cls)}
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        missing = set(types) - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"{path.relative_to(PROJECT_ROOT)} has an old format (missing {sorted(missing)}): "
                             "run task2a_sync_by_clap again")
        return [cls(**{k: (row[k] if types[k] == "str" else
                           int(float(row[k])) if types[k] == "int" else float(row[k])) for k in types})
                for row in reader]


def _write_rows(path: Path, cls, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[f.name for f in fields(cls)])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.9g}" if isinstance(v, float) else v) for k, v in asdict(row).items()})


def load_sync_maps() -> list[SyncMap]:
    if not SYNC_CSV.exists():
        raise SystemExit(f"{SYNC_CSV.relative_to(PROJECT_ROOT)} missing: run task2a_sync_by_clap first")
    return _read_rows(SYNC_CSV, SyncMap)


def cam1_videos() -> list[str]:
    """All cam1 recordings that have a synchronization entry."""
    return sorted({m.video_cam1 for m in load_sync_maps()})


def sync_maps_for(video_cam1: str | None = None) -> dict[str, SyncMap]:
    """Mappings of one cam1 recording, keyed by camera name ("cam2", "landing").

    Without a name the only synchronized cam1 recording is used.
    """
    maps = load_sync_maps()
    if video_cam1 is None:
        names = sorted({m.video_cam1 for m in maps})
        if len(names) != 1:
            raise SystemExit(f"{len(names)} cam1 recordings are synchronized ({', '.join(names)}): "
                             "name one with --video")
        video_cam1 = names[0]
    found = {m.camera: m for m in maps if m.video_cam1 == video_cam1}
    if not found:
        raise SystemExit(f"no sync entry for {video_cam1}: run task2a_sync_by_clap for this recording")
    return found


def save_sync_maps(new: list[SyncMap]) -> None:
    old = load_sync_maps() if SYNC_CSV.exists() else []
    replaced = {(m.video_cam1, m.camera) for m in new}
    rows = [m for m in old if (m.video_cam1, m.camera) not in replaced] + new
    rows.sort(key=lambda m: (m.video_cam1, OTHER_CAMERAS.index(m.camera) if m.camera in OTHER_CAMERAS else 99))
    _write_rows(SYNC_CSV, SyncMap, rows)


def load_sound_events(video_cam1: str | None = None) -> list[SoundEvent]:
    """Sound events of one cam1 recording (all recordings without a name); empty if not computed yet."""
    if not EVENTS_CSV.exists():
        return []
    events = _read_rows(EVENTS_CSV, SoundEvent)
    return [e for e in events if video_cam1 is None or e.video_cam1 == video_cam1]


def save_sound_events(video_cam1: str, new: list[SoundEvent]) -> None:
    rows = [e for e in load_sound_events() if e.video_cam1 != video_cam1] + new
    rows.sort(key=lambda e: (e.video_cam1, e.t_s))
    _write_rows(EVENTS_CSV, SoundEvent, rows)


# --------------------------------------------------------------------------- input and report
def recordings() -> list[dict[str, Path]]:
    """Recordings in data/videos_raw/: the n-th file of every camera folder belongs together."""
    lists = {}
    for camera in ("cam1", *OTHER_CAMERAS):
        folder = raw_video_dir(LANDING_CAMERA if camera == LANDING_CAMERA else int(camera[3:]))
        lists[camera] = sorted(p for p in folder.iterdir()
                               if p.suffix.lower() in VIDEO_SUFFIXES and not p.name.startswith(".")) \
            if folder.is_dir() else []
    if not lists["cam1"]:
        return []
    for camera in OTHER_CAMERAS:
        optional = camera == LANDING_CAMERA and not lists[camera]
        if len(lists[camera]) != len(lists["cam1"]) and not optional:
            raise SystemExit(f"cam1 has {len(lists['cam1'])} videos, {camera} has {len(lists[camera])}: "
                             "give one recording explicitly with --cam1, --cam2 and --landing")
    return [{camera: files[n] for camera, files in lists.items() if files} for n in range(len(lists["cam1"]))]


def format_time(seconds: float) -> str:
    """72.5 -> '01:12.500'"""
    sign = "-" if seconds < 0 else ""
    minutes, rest = divmod(abs(seconds), 60)
    return f"{sign}{int(minutes):02d}:{rest:06.3f}"


def report(maps: list[SyncMap], events: list[SoundEvent], info: dict) -> None:
    for m in maps:
        print(f"{m.video_cam1}  <->  {m.video}   [{m.camera}]")
        print(f"  fps            {m.fps_cam1:.3f} (cam1) / {m.fps:.3f} ({m.camera})")
        print(f"  clap           cam1 frame {m.clap_frame_cam1:.1f}, {m.camera} frame {m.clap_frame:.1f}"
              f"  -> offset {m.offset_frames:+.2f} frames")
        print(f"  drift          {m.drift_ms_per_min:+.2f} ms/min ({m.windows_used} windows, "
              f"scatter {m.residual_ms:.2f} ms = {m.residual_ms / 1000 * m.fps_cam1:.2f} cam1 frames)")
        print(f"  peak quality   {m.quality:.1f}")
        if m.shift_ms:
            print(f"  manual shift   {m.shift_ms:+.2f} ms (included in the mapping)")
        if m.quality < 8 or m.windows_used == 0:
            print("  WARNING: weak correlation peak, check the result with task2a_sync_check")
        if abs(m.fps_cam1 - m.fps) > 1e-3:
            print("  NOTE: different frame rates, the mapping takes care of it")
        one_frame_ms = 1000 / m.fps_cam1
        if abs(m.drift_ms_per_min) > 0.5 * one_frame_ms:
            print("  NOTE: drift exceeds half a frame per minute, the mapping corrects it")
    claps = [e for e in events if e.kind == "clap"]
    print(f"sound events of cam1: {len(events)} sharp sounds, {len(claps)} of them claps")
    if info.get("threshold_db") is not None:
        how = "automatic" if info["auto"] else "given with --clap-level-db"
        print(f"  clap = at most {-info['threshold_db']:.1f} dB below the loudest sound ({how})")
    if info.get("auto") and info.get("separation_db") is None and events:
        print("  WARNING: claps and other sounds are not clearly separated by loudness; check the list in "
              f"{EVENTS_CSV.relative_to(PROJECT_ROOT)} and set --clap-level-db")
    elif info.get("separation_db") is not None:
        print(f"  loudness gap between claps and the next sound: {info['separation_db']:.1f} dB")
    for n, e in enumerate(claps[:60], 1):
        print(f"  clap {n:2d}   {format_time(e.t_s)}   cam1 frame {e.frame_cam1:7d}   {e.level_db:6.1f} dB"
              f"   {e.centroid_hz:5.0f} Hz")
    if len(claps) > 60:
        print(f"  ... {len(claps) - 60} more in {EVENTS_CSV.relative_to(PROJECT_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cam1", type=Path, help="one cam1 video (default: all in data/videos_raw/)")
    parser.add_argument("--cam2", type=Path, help="the matching cam2 video")
    parser.add_argument("--landing", type=Path, help="the matching video of the landing camera (optional)")
    parser.add_argument("--clap-level-db", type=float,
                        help="a sound counts as clap if it is at most this many dB below the loudest sound "
                             "(default: found automatically from the loudness gap)")
    parser.add_argument("--shift-ms", nargs="+", default=[], metavar="CAMERA=MS",
                        help="manual correction of a camera, e.g. cam2=-2.5 (positive: its frames are taken later). "
                             "Use it if task2a_sync_check shows a constant error, e.g. from the travel time of sound")
    args = parser.parse_args()

    if (args.cam1 is None) != (args.cam2 is None) or (args.landing is not None and args.cam1 is None):
        parser.error("give --cam1 and --cam2 (and optionally --landing), or none of them")
    shifts = {}
    for item in args.shift_ms:
        camera, _, value = item.partition("=")
        if camera not in OTHER_CAMERAS or not value:
            parser.error(f"--shift-ms expects CAMERA=MS with CAMERA in {OTHER_CAMERAS}, got {item!r}")
        shifts[camera] = float(value)

    if args.cam1:
        groups = [{"cam1": args.cam1, "cam2": args.cam2, **({LANDING_CAMERA: args.landing} if args.landing else {})}]
    else:
        groups = recordings()
    if not groups:
        raise SystemExit("no videos in data/videos_raw/cam1")

    for videos in groups:
        if LANDING_CAMERA not in videos:
            print("NOTE: no video of the landing camera found, only cam2 is synchronized")
        elif not probe(videos[LANDING_CAMERA], need_audio=False)["has_audio"]:
            print(f"WARNING: {videos[LANDING_CAMERA].name} has no audio track and cannot be synchronized by sound")
            del videos[LANDING_CAMERA]
        maps, events, info = synchronize(videos, shifts, args.clap_level_db)
        report(maps, events, info)
        save_sync_maps(maps)
        save_sound_events(_store_name(videos["cam1"]), events)
    print(f"saved to {SYNC_CSV.relative_to(PROJECT_ROOT)} and {EVENTS_CSV.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

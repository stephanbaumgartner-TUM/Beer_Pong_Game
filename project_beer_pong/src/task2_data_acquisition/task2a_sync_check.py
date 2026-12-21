"""Check the synchronization with the images: ball bounces in all cameras, and images to look at.

Purpose : Task 2a. The synchronization is computed from the sound (task2a_sync_by_clap). A camera does
          not store its sound and its image at exactly the same time, and every camera is late by a
          different amount, so the sound alone leaves a constant error of several frames. This script
          measures it with an event that every camera sees: the bounce of the ball on the target sheet.
            1. For every impact sound it tracks the orange ball in every camera and finds the moment
               of the bounce (the kink of the ball path) with a fraction of a frame.
            2. It reports, per camera, the difference to the mapping (the constant error), its trend
               along the recording (sound and image of a camera drifting apart) and the scatter that
               remains (the accuracy), and how late the cam1 sound is against the cam1 image.
            3. With --apply it stores the corrections in sync_offsets.csv / sound_events.csv. A trend
               is only corrected if it is clear (more than 3 times its uncertainty).
            4. It writes images to look at, for the reference clap and for an early and a late bounce:
               one image with all cameras next to each other at the moment of the event, and one strip
               with the frames before and after it, one row per camera, cut out around the ball (clap:
               around the strongest movement). With a correct synchronization the ball touches the
               sheet in the middle column of every row.
Input   : results/task2/sync_offsets.csv, results/task2/sound_events.csv (task2a_sync_by_clap),
          data/videos_raw/
Output  : results/task2/sync_check/sync_<event>.png and sync_<event>_strip.png,
          results/task2/sync_bounces.csv (one row per measured bounce),
          with --apply: results/task2/sync_offsets.csv and sound_events.csv (corrections)
Run     : python -m src.task2_data_acquisition.task2a_sync_check --apply     (first run after the sound sync)
          python -m src.task2_data_acquisition.task2a_sync_check             (measure again, write the images)
          python -m src.task2_data_acquisition.task2a_sync_check --frames 8700 20100 [--span 4]
          (from project_beer_pong/; --frames: cam1 frames to show, without measuring)
Needs   : opencv-python, numpy.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.common.paths import PROJECT_ROOT, SYNC_BOUNCES, SYNC_CHECK
from src.task2_data_acquisition.task2a_sync_by_clap import (SoundEvent, SyncMap, apply_corrections, format_time,
                                                            load_sound_events, sync_maps_for, video_clock,
                                                            video_file)

IMPACT_AFTER_CLAP_S = (0.9, 2.5)   # an impact sound follows a clap after this time (the spoken number comes earlier)

# --- the ball in the image: orange and moving
BALL_HSV_LOW = (5, 140, 150)       # orange in HSV (OpenCV: hue 0..179)
BALL_HSV_HIGH = (25, 255, 255)
BALL_AREA = (12, 4000)             # size of the ball in pixels
BALL_MAX_STEP = 80                 # the ball moves at most this many pixels from one frame to the next
STATIC_SHARE = 0.4                 # a pixel that is orange in more than this share of the frames is background

# --- the bounce: kink of the ball path
BOUNCE_SIDE = 9                    # frames before and after the bounce that are fitted
BOUNCE_MIN_SIDE = 6                # the ball must be found in at least this many of them on each side
BOUNCE_MIN_KINK = 3.0              # smallest change of the ball velocity at a bounce (pixels per frame)
BOUNCE_MAX_RMS = 2.0               # largest scatter of the ball positions around the fitted path (pixels)
CAM1_SEARCH = (-50, 12)            # cam1 frames around the impact sound in which the bounce is searched
OTHER_SEARCH = 32                  # frames around the mapped moment in which the other cameras are searched
OUTLIER_MS = 25.0                  # a bounce further away from the median than this is not used
TREND_SIGMA = 3.0                  # a trend counts if it is larger than this many times its uncertainty
TREND_MIN_BOUNCES = 6              # ... and was measured with at least this many bounces


# --------------------------------------------------------------------------- frames and images
class FrameReader:
    """Frames of a raw video by exact index, also for a video with a variable frame rate.

    OpenCV finds a frame by its number only if the frame rate is constant. The reader therefore
    identifies every decoded frame by its time stamp and corrects its position after a jump.
    `clock` is the time stamp of every frame in seconds, counted from the first frame.
    """

    def __init__(self, path: Path, clock: np.ndarray):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        self.clock_ms = np.asarray(clock, float) * 1000.0
        self.count = len(self.clock_ms)
        self.current: int | None = None      # index of the frame that was decoded last

    def _decoded_index(self) -> int:
        """Index of the frame that was just decoded, from its time stamp."""
        stamp = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        k = min(int(np.searchsorted(self.clock_ms, stamp)), self.count - 1)
        if k > 0 and stamp - self.clock_ms[k - 1] < self.clock_ms[k] - stamp:
            k -= 1
        return k

    def _advance(self) -> bool:
        if not self.cap.grab():
            self.current = None
            return False
        self.current = self._decoded_index()
        return True

    def _jump(self, index: int) -> bool:
        """Position the video on a frame at or before `index`."""
        back = 0
        while True:
            target = max(0, index - back)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            if not self._advance():
                return False
            if self.current <= index:
                return True
            if target == 0:
                return False
            back = 2 * back + 8             # landed too late (variable frame rate): start earlier

    def read(self, index: int) -> np.ndarray | None:
        """Frame `index` in full size (BGR), None outside the video."""
        if not 0 <= index < self.count:
            return None
        if self.current is None or not 0 <= index - self.current <= 300:
            if not self._jump(index):
                return None
        while self.current < index:
            if not self._advance():
                return None
        if self.current != index:
            return None
        ok, img = self.cap.retrieve()
        return img if ok else None

    def close(self) -> None:
        self.cap.release()


def open_readers(video_cam1: str, maps: dict[str, SyncMap]) -> dict[str, FrameReader]:
    """Readers for cam1 and for every synchronized camera of one recording, keyed by camera name."""
    any_map = next(iter(maps.values()))
    readers = {"cam1": FrameReader(video_file(video_cam1), np.arange(any_map.frames_cam1) / any_map.fps_cam1)}
    for camera, m in maps.items():
        clock = np.arange(m.frames) / m.fps if m.constant_fps else video_clock(m.video)[0]
        readers[camera] = FrameReader(video_file(m.video), clock)
    return readers


def read_frames(reader: FrameReader, indices: list[int]) -> dict[int, np.ndarray]:
    """Frames by index (full size, BGR). Frames outside the video are left out."""
    frames = {}
    for index in sorted(set(indices)):
        img = reader.read(index)
        if img is not None:
            frames[index] = img
    return frames


def label(img: np.ndarray, text: str, scale: float = 0.6) -> np.ndarray:
    """Text on a dark box in the top left corner."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (4, 4), (w + 12, h + base + 12), (0, 0, 0), -1)
    cv2.putText(img, text, (8, h + 8), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def tile(images: list[np.ndarray | None], labels: list[str], height: int = 720) -> np.ndarray:
    """Images next to each other, scaled to the same height, each with a label (None: black field)."""
    cells = []
    for img, text in zip(images, labels):
        if img is None:
            cell = np.zeros((height, height * 9 // 16, 3), np.uint8)
        else:
            width = int(round(height * img.shape[1] / img.shape[0]))
            cell = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        cells.append(label(cell, text))
    return np.hstack(cells)


def motion_window(frames: list[np.ndarray], size: int) -> tuple[int, int]:
    """Top left corner of the size x size window with the strongest change between the frames."""
    grey = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    change = np.zeros_like(grey[0])
    for a, b in zip(grey, grey[1:]):
        change += np.abs(b - a)
    change = cv2.GaussianBlur(change, (0, 0), 3)
    summed = cv2.boxFilter(change, -1, (size, size), normalize=False, borderType=cv2.BORDER_CONSTANT)
    y, x = np.unravel_index(int(np.argmax(summed)), summed.shape)       # centre of the best window
    h, w = change.shape
    return int(np.clip(x - size // 2, 0, max(0, w - size))), int(np.clip(y - size // 2, 0, max(0, h - size)))


# --------------------------------------------------------------------------- ball bounces
@dataclass
class Bounce:
    """One ball bounce that was found in the images."""
    sound_frame: int                                   # cam1 frame in which the impact is heard
    t_sound: float                                     # the same as cam1 video time (seconds)
    t_cam1: float | None = None                        # cam1 video time of the bounce
    times: dict[str, float] = field(default_factory=dict)       # time of the bounce on the timeline of each camera
    points: dict[str, tuple[float, float]] = field(default_factory=dict)   # ball position at the bounce (pixels)


def ball_tracks(reader: FrameReader, indices: list[int],
                keep: dict[int, np.ndarray] | None = None) -> list[list[tuple[int, float, float]]]:
    """Paths of orange things that move through the frames `indices`: lists of (frame, x, y).

    Orange pixels that stay orange (tape, wooden floor) are removed; what remains in a frame are
    blobs, and blobs of neighbouring frames that are close together form a path.
    keep: if given, the frames that were read are stored in it (frame -> image).
    """
    masks, kept = [], []
    for index in indices:
        img = reader.read(index)
        if img is not None:
            if keep is not None:
                keep[index] = img
            masks.append(cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), BALL_HSV_LOW, BALL_HSV_HIGH))
            kept.append(index)
    if len(masks) < 2 * BOUNCE_MIN_SIDE:
        return []
    count = np.zeros(masks[0].shape, np.uint16)
    for mask in masks:
        count += mask > 0
    moving = ((count <= STATIC_SHARE * len(masks)) * 255).astype(np.uint8)

    tracks: list[list[tuple[int, float, float]]] = []
    kernel = np.ones((3, 3), np.uint8)
    for index, mask in zip(kept, masks):
        blob = cv2.morphologyEx(cv2.bitwise_and(mask, moving), cv2.MORPH_OPEN, kernel)
        n, _, stats, centres = cv2.connectedComponentsWithStats(blob, connectivity=8)
        area = stats[1:, cv2.CC_STAT_AREA]
        w, h = stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]
        round_enough = (area >= BALL_AREA[0]) & (area <= BALL_AREA[1]) & (w <= 2.5 * h) & (h <= 2.5 * w) & \
                       (area > 0.5 * w * h)
        points = [tuple(centres[k + 1]) for k in np.flatnonzero(round_enough)]
        used: set[int] = set()
        for track in tracks:                                 # continue the paths that ended just before
            last, x0, y0 = track[-1]
            if index - last > 3:
                continue
            near = [(np.hypot(x - x0, y - y0), k) for k, (x, y) in enumerate(points) if k not in used]
            near = [c for c in near if c[0] <= BALL_MAX_STEP * (index - last)]
            if near:
                k = min(near)[1]
                used.add(k)
                track.append((index, float(points[k][0]), float(points[k][1])))
        tracks += [[(index, float(x), float(y))] for k, (x, y) in enumerate(points) if k not in used]
    return [t for t in tracks if len(t) >= 2 * BOUNCE_MIN_SIDE]


def fit_bounce(times: np.ndarray, xy: np.ndarray, period: float):
    """Moment of the strongest kink of a path: (time, x, y, kink in pixels per frame, scatter in pixels).

    times: seconds; xy: positions (n, 2); period: frame period in seconds. None without a clear kink.
    The path is described by two parabolas that meet at the bounce; the meeting time with the
    smallest error is the bounce. This finds the moment between two frames.
    """
    n = len(times)
    side = BOUNCE_MIN_SIDE
    best_k, best_kink = None, 0.0
    for k in range(side, n - side + 1):                     # coarse: velocity before and after sample k
        before, after = slice(k - side, k), slice(k, k + side)
        if times[k - 1] - times[k - side] > BOUNCE_SIDE * period or times[k + side - 1] - times[k] > BOUNCE_SIDE * period:
            continue                                        # the ball was lost in between
        v0 = np.polyfit(times[before], xy[before], 1)[0]
        v1 = np.polyfit(times[after], xy[after], 1)[0]
        kink = float(np.hypot(*(v1 - v0))) * period
        if kink > best_kink:
            best_k, best_kink = k, kink
    if best_k is None or best_kink < BOUNCE_MIN_KINK:
        return None

    centre = (times[best_k - 1] + times[best_k]) / 2
    use = np.abs(times - centre) <= (BOUNCE_SIDE + 0.5) * period
    t, p = times[use], xy[use]
    lo, hi = times[max(0, best_k - 2)], times[min(n - 1, best_k + 1)]
    best = None
    for tb in np.arange(lo, hi, period / 50):               # fine: where do the two parabolas meet best
        d = t - tb
        left, right = d < 0, d >= 0
        if left.sum() < side - 1 or right.sum() < side - 1:
            continue
        design = np.column_stack([np.ones(len(d)), d * left, d * d * left, d * right, d * d * right])
        coef, *_ = np.linalg.lstsq(design, p, rcond=None)
        error = float(((design @ coef - p) ** 2).sum())
        if best is None or error < best[0]:
            best = (error, tb, coef)
    if best is None:
        return None
    error, tb, coef = best
    kink = float(np.hypot(*(coef[3] - coef[1]))) * period
    rms = float(np.sqrt(error / max(1, 2 * len(t) - 10)))
    if kink < BOUNCE_MIN_KINK or rms > BOUNCE_MAX_RMS:
        return None
    return float(tb), float(coef[0][0]), float(coef[0][1]), kink, rms


def find_bounce(reader: FrameReader, indices: list[int], time_of):
    """The clearest ball bounce in the frames `indices`: (time, x, y) or None. time_of: frame index -> seconds."""
    found = None
    for track in ball_tracks(reader, indices):
        times = np.array([time_of(i) for i, _, _ in track])
        xy = np.array([(x, y) for _, x, y in track])
        period = float(np.median(np.diff(times)))
        fit = fit_bounce(times, xy, period)
        if fit is not None and (found is None or fit[3] > found[3]):
            found = fit
    return None if found is None else found[:3]


def impact_sounds(events: list[SoundEvent]) -> list[SoundEvent]:
    """The loudest sound that is not a clap, shortly after every clap: most likely the ball on the sheet."""
    claps = [e for e in events if e.kind == "clap"]
    others = [e for e in events if e.kind != "clap"]
    impacts = []
    for n, clap in enumerate(claps):
        until = claps[n + 1].t_sound_s if n + 1 < len(claps) else float("inf")
        after = [e for e in others
                 if IMPACT_AFTER_CLAP_S[0] <= e.t_sound_s - clap.t_sound_s <= IMPACT_AFTER_CLAP_S[1]
                 and e.t_sound_s < until]
        if after:
            impacts.append(max(after, key=lambda e: e.level_db))
    return impacts


def measure_bounces(events: list[SoundEvent], maps: dict[str, SyncMap],
                    readers: dict[str, FrameReader]) -> list[Bounce]:
    """Find the ball bounce in every camera for every impact sound."""
    any_map = next(iter(maps.values()))
    fps = any_map.fps_cam1
    bounces = []
    for event in impact_sounds(events):
        sound_frame = int(round(event.t_sound_s * fps))
        bounce = Bounce(sound_frame=sound_frame, t_sound=event.t_sound_s)
        bounces.append(bounce)
        indices = list(range(sound_frame + CAM1_SEARCH[0], sound_frame + CAM1_SEARCH[1] + 1))
        found = find_bounce(readers["cam1"], indices, lambda i: i / fps)
        text = f"  sound at cam1 frame {sound_frame:6d}: "
        if found is None:
            print(text + "no bounce found in cam1")
            continue
        bounce.t_cam1, bounce.points["cam1"] = found[0], found[1:]
        text += f"bounce at cam1 frame {found[0] * fps:9.2f}"
        for camera, m in maps.items():
            centre = m.frame(found[0] * fps)
            indices = list(range(centre - OTHER_SEARCH, centre + OTHER_SEARCH + 1))
            other = find_bounce(readers[camera], indices, m.frame_time)
            if other is None:
                text += f" | {camera}: not found"
            else:
                bounce.times[camera], bounce.points[camera] = other[0], other[1:]
                text += f" | {camera}: {(other[0] - m.time(found[0])) * 1000:+7.1f} ms"
        print(text)
    return bounces


def evaluate(bounces: list[Bounce], maps: dict[str, SyncMap]) -> tuple[dict[str, dict | None], dict | None]:
    """Statistics of the bounces: per camera the difference to the mapping, and the delay of the cam1 sound.

    Per camera: mean_ms and std_ms of the differences, their trend (ms per minute) with its uncertainty,
    the correction (shift_ms at t_cam1 = 0, drift_ms_per_min; the drift only if the trend is clear),
    rest_ms (scatter that remains after the correction), n (bounces used) and found.
    """
    def stats(values: np.ndarray, minutes: np.ndarray) -> dict | None:
        if len(values) == 0:
            return None
        keep = np.abs(values - np.median(values)) <= OUTLIER_MS
        v, t = values[keep], minutes[keep]
        result = {"mean_ms": float(v.mean()), "std_ms": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                  "n": int(keep.sum()), "found": len(values), "trend_ms_per_min": 0.0, "trend_error": 0.0,
                  "shift_ms": float(v.mean()), "drift_ms_per_min": 0.0}
        result["rest_ms"] = result["std_ms"]
        if len(v) >= TREND_MIN_BOUNCES and np.ptp(t) > 0.5:
            (slope, start), cov = np.polyfit(t, v, 1, cov=True)
            error = float(np.sqrt(cov[0, 0]))
            result["trend_ms_per_min"], result["trend_error"] = float(slope), error
            if abs(slope) > TREND_SIGMA * error:
                result["shift_ms"], result["drift_ms_per_min"] = float(start), float(slope)
                result["rest_ms"] = float(np.std(v - (start + slope * t), ddof=2))
        return result

    seen = [b for b in bounces if b.t_cam1 is not None]
    delay = stats(np.array([(b.t_sound - b.t_cam1) * 1000 for b in seen]), np.array([b.t_cam1 / 60 for b in seen]))
    cameras = {}
    for camera, m in maps.items():
        both = [b for b in seen if camera in b.times]
        cameras[camera] = stats(np.array([(b.times[camera] - m.time(b.t_cam1)) * 1000 for b in both]),
                                np.array([b.t_cam1 / 60 for b in both]))
    return cameras, delay


def report(cameras: dict[str, dict | None], delay: dict | None, maps: dict[str, SyncMap], total: int) -> None:
    fps = next(iter(maps.values())).fps_cam1
    frame_ms = 1000 / fps
    for camera, s in cameras.items():
        if s is None:
            print(f"  {camera}: no bounce found in both cameras")
            continue
        print(f"  {camera}: the image is {s['mean_ms']:+.1f} ms = {s['mean_ms'] / frame_ms:+.2f} frames away from "
              f"the mapping (mean of {s['n']} bounces, {s['found']} found for {total} impact sounds); "
              f"trend {s['trend_ms_per_min']:+.2f} +- {s['trend_error']:.2f} ms/min")
        if s["drift_ms_per_min"]:
            print(f"      the trend is clear: sound and image of a camera drift apart. Correction "
                  f"{s['shift_ms']:+.1f} ms at the start and {s['drift_ms_per_min']:+.2f} ms/min")
        print(f"      scatter after the correction: {s['rest_ms']:.1f} ms = {s['rest_ms'] / frame_ms:.2f} frames")
    if delay is not None:
        print(f"  cam1: the sound is {delay['mean_ms']:.1f} ms = {delay['mean_ms'] / frame_ms:.1f} frames late "
              f"against the image (scatter {delay['std_ms']:.1f} ms, {delay['n']} bounces; includes about "
              "3 ms per metre between ball and camera)")


def save_bounces(bounces: list[Bounce], maps: dict[str, SyncMap]) -> None:
    """One row per measured bounce: where it is in every camera and how far that is from the mapping."""
    fps = next(iter(maps.values())).fps_cam1
    names = ["sound_frame_cam1", "bounce_frame_cam1", "sound_delay_ms"]
    for camera in maps:
        names += [f"bounce_frame_{camera}", f"error_{camera}_ms"]
    SYNC_BOUNCES.parent.mkdir(parents=True, exist_ok=True)
    with SYNC_BOUNCES.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(names)
        for b in bounces:
            if b.t_cam1 is None:
                continue
            row = [b.sound_frame, f"{b.t_cam1 * fps:.2f}", f"{(b.t_sound - b.t_cam1) * 1000:.1f}"]
            for camera, m in maps.items():
                if camera in b.times:
                    t = b.times[camera]
                    position = t * m.fps if m.constant_fps else \
                        float(np.interp(t, video_clock(m.video)[0], np.arange(m.frames)))
                    row += [f"{position:.2f}", f"{(t - m.time(b.t_cam1)) * 1000:.1f}"]
                else:
                    row += ["", ""]
            writer.writerow(row)


# --------------------------------------------------------------------------- images
def fallback_impacts(events: list[SoundEvent], maps: dict[str, SyncMap]) -> list[tuple[str, int, dict]]:
    """Early and late impact sound as (name, cam1 frame, {}), used when no bounce was found in the images."""
    impacts = impact_sounds(events)
    picks = []
    if impacts:
        picks.append(("impact_early", impacts[0].frame_cam1, {}))
    if len(impacts) > 1:
        picks.append(("impact_late", impacts[-1].frame_cam1, {}))
    return picks


def check_event(name: str, frame1: int, readers: dict[str, FrameReader], maps: dict[str, SyncMap],
                span: int, window: int, points: dict[str, tuple[float, float]] | None = None) -> None:
    """Write the image of all cameras at cam1 frame `frame1` and the strip of the frames around it.

    points: where to cut the strip per camera (x, y); without it the place with the strongest movement.
    """
    points = points or {}
    fps = next(iter(maps.values())).fps_cam1
    offsets = list(range(-span, span + 1))
    to_frames = {"cam1": lambda i: i}
    to_frames.update({camera: m.frame for camera, m in maps.items()})

    rows, centre_images, centre_labels = [], [], []
    for camera, to_frame in to_frames.items():
        indices = [to_frame(frame1 + d) for d in offsets]
        frames = read_frames(readers[camera], indices)
        centre = frames.get(to_frame(frame1))
        centre_images.append(centre)
        centre_labels.append(f"{camera}  frame {to_frame(frame1)}")
        available = [frames[i] for i in indices if i in frames]
        if len(available) < 2:
            continue
        height, width = available[0].shape[:2]
        size = min(window, height, width)
        if camera in points:
            x = int(np.clip(points[camera][0] - size / 2, 0, width - size))
            y = int(np.clip(points[camera][1] - size / 2, 0, height - size))
        else:
            x, y = motion_window(available, size)
        cells = []
        for d, index in zip(offsets, indices):
            img = frames.get(index)
            cell = np.zeros((size, size, 3), np.uint8) if img is None else img[y:y + size, x:x + size].copy()
            if d == 0:
                cv2.rectangle(cell, (0, 0), (size - 1, size - 1), (0, 255, 255), 2)
            cells.append(label(cell, f"{camera} {index} ({d:+d})", 0.5))
        rows.append(np.hstack(cells))

    SYNC_CHECK.mkdir(parents=True, exist_ok=True)
    title = f"{name}: cam1 frame {frame1}, t = {format_time(frame1 / fps)}"
    overview = tile(centre_images, centre_labels)
    out = SYNC_CHECK / f"sync_{name}.png"
    cv2.imwrite(str(out), overview)
    print(f"{title}\n  wrote {out.relative_to(PROJECT_ROOT).as_posix()}")
    if rows:
        width = max(r.shape[1] for r in rows)
        rows = [cv2.copyMakeBorder(r, 0, 4, 0, width - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
        out = SYNC_CHECK / f"sync_{name}_strip.png"
        cv2.imwrite(str(out), np.vstack(rows))
        print(f"  wrote {out.relative_to(PROJECT_ROOT).as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--video", help="cam1 recording, relative to data/videos_raw/ "
                                        "(only needed with more than one synchronized recording)")
    parser.add_argument("--apply", action="store_true",
                        help="store the measured corrections (shift per camera, delay of the cam1 sound)")
    parser.add_argument("--frames", type=int, nargs="+",
                        help="only write the images at these cam1 frames (no measurement)")
    parser.add_argument("--span", type=int, default=4, help="frames before and after the event in the strip")
    parser.add_argument("--window", type=int, default=300, help="side length of the cut-out in the strip (pixels)")
    args = parser.parse_args()
    if args.apply and args.frames:
        parser.error("--apply measures all bounces and cannot be combined with --frames")

    maps = sync_maps_for(args.video)
    video_cam1 = next(iter(maps.values())).video_cam1
    readers = open_readers(video_cam1, maps)
    if args.frames:
        picks = [(f"frame{frame:06d}", frame, {}) for frame in args.frames]
    else:
        events = load_sound_events(video_cam1)
        fps = next(iter(maps.values())).fps_cam1
        print("ball bounces (difference between the image and the mapping):")
        bounces = measure_bounces(events, maps, readers)
        cameras, delay = evaluate(bounces, maps)
        report(cameras, delay, maps, len(bounces))
        if args.apply:
            shifts = {camera: (s["shift_ms"], s["drift_ms_per_min"]) for camera, s in cameras.items()
                      if s is not None}
            apply_corrections(video_cam1, shifts, None if delay is None else delay["mean_ms"])
            maps = sync_maps_for(video_cam1)
            events = load_sound_events(video_cam1)
            print("corrections stored; after the correction:")
            cameras, delay = evaluate(bounces, maps)
            report(cameras, None, maps, len(bounces))
        elif any(s is not None and (abs(s["mean_ms"]) > 0.5 * 1000 / fps or s["drift_ms_per_min"])
                 for s in cameras.values()):
            print("  NOTE: the mapping is more than half a frame away from the images: run again with --apply")
        save_bounces(bounces, maps)
        print(f"  wrote {SYNC_BOUNCES.relative_to(PROJECT_ROOT).as_posix()}")

        picks = [("clap", int(round(next(iter(maps.values())).clap_frame_cam1)), {})]
        complete = [b for b in bounces if b.t_cam1 is not None and all(
            camera in b.times and abs((b.times[camera] - m.time(b.t_cam1)) * 1000 - cameras[camera]["mean_ms"])
            <= OUTLIER_MS for camera, m in maps.items())]
        if complete:
            picks.append(("impact_early", int(round(complete[0].t_cam1 * fps)), complete[0].points))
            if len(complete) > 1:
                picks.append(("impact_late", int(round(complete[-1].t_cam1 * fps)), complete[-1].points))
        else:
            picks += fallback_impacts(events, maps)
    for name, frame1, points in picks:
        check_event(name, frame1, readers, maps, args.span, args.window, points)
    print("in every strip the event should be in the marked middle column of all rows (+-1 frame)")


if __name__ == "__main__":
    main()

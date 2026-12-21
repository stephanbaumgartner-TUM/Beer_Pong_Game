"""The app for task 2: step 1 marks the range of every throw, step 2 saves the frames and the landing points.

Purpose : Task 2c (step 1) and 2b/2d (step 2, see task2c_finish). One window, the two steps are
          shown at its top, one after the other. Step 2 opens when step 1 is finished: every clap
          has a throw, or you click Next (key f) a second time to go on without the remaining
          claps. You can go back to step 1 at any time.
          Step 1 shows cam1 frame i next to the frames of cam2 and of the landing camera that
          were recorded at the same moment (mapping from results/task2/sync_offsets.csv), together
          with the frame number and the time of cam1. Below the images the sound track of cam1 is
          drawn on the same time axis (moved by the measured delay of the cam1 sound against the
          cam1 image), so the impact of the ball shows as a sharp rise at the frame in which it
          happens. You jump from clap to clap, the clap is proposed as start of the throw, you
          mark the end (and optionally the release) and save.
          Each throw is checked and written to data/throws.csv right away, so nothing is lost if
          the window is closed.
          Step 2 (key f or Tab) saves the frames, measures the landing points, checks everything
          and asks you to confirm every landing point.
          Standard range: start = clap (frame id 0), end = first frame in which the ball touches
          the target sheet or the table, release (optional) = first frame in which the ball has
          left the hand.
Input   : results/task2/sync_offsets.csv and sound_events.csv (run task2a_sync_by_clap first),
          data/videos_raw/
Output  : data/throws.csv (trajectory, video_cam1, start_frame_cam1, release_frame_cam1, end_frame_cam1)
Run     : python -m src.task2_data_acquisition.task2c_mark_throws [--traj 7] [--height 720] [--ext jpg]
          python -m src.task2_data_acquisition.task2c_mark_throws --list
          (from project_beer_pong/, in your own terminal: the script opens a window)
Needs   : opencv-python (the full build; opencv-python-headless cannot open windows), numpy, scipy.

Keys    : c / x   next / previous clap (the clap becomes the proposed start)
          . / ,   next / previous sharp sound of any kind (e.g. the impact of the ball)
          d / a   +1 / -1 frame       w / s  +0.1 s / -0.1 s      e / q  +1 s / -1 s
          space   play / pause        g      go to a frame or time (typed in the console)
          1       start = this frame  2      end = this frame     3      release = this frame
          r       clear the marks     n or Enter  save the throw and go to the next clap
          u       undo the last save  + / -  next / previous trajectory number
          z       zoom of the sound track (4 s, 1 s or 0.3 s wide)
          f / Tab go on to step 2: frames and landing points (its keys: see task2c_finish)
                  the same: click the button Next at the top right, it is there once a throw is saved
          Esc     quit
Mouse   : click into the sound track: go to the first frame at or after that moment
          click or drag in the overview bar: go to that part of the recording
Note    : the trajectory numbers must match data/landing_positions.csv.
          The same ranges can be entered without the window: task2c_ranges (add, import).
"""
from __future__ import annotations

import argparse
import sys
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from functools import lru_cache

import cv2
import numpy as np
from scipy import signal

from src.common.paths import PROJECT_ROOT, THROWS
from src.task2_data_acquisition.task2a_sync_by_clap import (SyncMap, cam1_videos, decode_audio, format_time,
                                                            load_sound_events, probe, sync_maps_for, video_file)
from src.task2_data_acquisition import task2b_landing_position as landing_position
from src.task2_data_acquisition.task2a_sync_check import FrameReader, open_readers
from src.task2_data_acquisition.task2c_ranges import (Throw, add_throws, describe, load_throws,
                                                      parse_position, remove_throw)

WINDOW = "Beer Pong - throws and landing points"
STEP_TITLES = ("Mark the throws", "Frames and landing points")
NEXT_BUTTON, BACK_BUTTON = "Next: frames and landing points  >", "<  Back: mark the throws"

# --- look of the window (colours are blue, green, red) ------------------------
BG = (24, 20, 18)             # background of the window
PANEL = (38, 32, 29)          # background of the sound track and of the status line
TRACK = (56, 48, 44)          # overview bar
EDGE = (70, 61, 56)           # thin lines
TEXT = (240, 240, 240)
SOFT = (205, 200, 196)        # descriptions
MUTED = (150, 143, 138)       # titles and axis labels
C_START = (128, 222, 74)      # green
C_RELEASE = (36, 191, 251)    # amber
C_END = (113, 113, 248)       # red
C_CLAP = (250, 139, 167)      # violet
C_WAVE = (235, 200, 150)      # light blue
C_SAVED = (166, 184, 20)      # teal: throws that are saved already
C_NOTE = (60, 170, 250)       # orange
C_ERROR = (110, 110, 255)
RANGE_TINT = (49, 55, 34)     # background of the range that is being marked
CAP_FILL, CAP_EDGE = (66, 58, 53), (104, 94, 88)

PAD = 16
STEPS_H = 46                  # the bar with the two steps at the top of the window
HEADER_H, SOUND_H, OVERVIEW_H, STATUS_H = 56, 180, 46, 32
CAP_H = 22                    # height of a key cap in the legend
LEGEND_LINE_H = 86
GROUP_GAP = 40

SOUND_SR = 16000              # decoding rate of the sound that is drawn
SOUND_HIGHPASS_HZ = 1000      # as in the clap detection: removes hum, wind and most of the voices
SOUND_SPANS_S = (4.0, 1.0, 0.3)   # widths of the sound track, changed with the key z
TICK_STEPS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)   # frames between two ticks of the time axis

LEGEND = (
    ("STEP", ((("A", "D"), "1 frame"), (("S", "W"), "0.1 s"),
              (("Q", "E"), "1 s"), (("Space",), "play / pause"))),
    ("JUMP", ((("X", "C"), "previous / next clap"), ((",", "."), "previous / next sound"),
              (("G",), "go to a frame or time"))),
    ("MARK", ((("1",), "start"), (("2",), "end: ball touches"),
              (("3",), "release (optional)"), (("R",), "clear the marks"))),
    ("SAVE", ((("N", "Enter"), "save, go to the next clap"), (("U",), "undo the last save"),
              (("-", "+"), "throw number"), (("F", "Tab"), "all marked: go on to step 2"))),
    ("VIEW", ((("Z",), "zoom the sound track"), (("Esc",), "quit"),
              (("Click",), "sound track or overview: go there"))),
)


# --------------------------------------------------------------------------- drawing helpers
@lru_cache(maxsize=1)
def _font():
    """Outline font that OpenCV 5 brings along; None with older versions (then the line font is used)."""
    if not hasattr(cv2, "FontFace"):
        return None
    face = cv2.FontFace()
    return face if face.set("sans") else None


@lru_cache(maxsize=4096)
def text_width(text: str, size: int, weight: int = 400) -> int:
    if _font() is None:
        return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size / 30, 2 if weight >= 600 else 1)[0][0]
    return cv2.getTextSize((0, 0), text, (0, 0), _font(), size, weight)[2]


def put(img: np.ndarray, text: str, x: int, y: int, size: int = 14, color=TEXT, weight: int = 400,
        align: str = "left") -> int:
    """Draw text with its baseline at y; x is its left end, centre or right end. Returns the x position after it."""
    width = text_width(text, size, weight)
    x = int(x - {"left": 0, "center": width / 2, "right": width}[align])
    if _font() is None:
        cv2.putText(img, text, (x, int(y)), cv2.FONT_HERSHEY_SIMPLEX, size / 30, color,
                    2 if weight >= 600 else 1, cv2.LINE_AA)
    else:
        cv2.putText(img, text, (x, int(y)), color, _font(), size, weight)
    return x + width


def rounded(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color, radius: int = 5) -> None:
    """Filled rectangle with round corners."""
    r = max(0, min(radius, (x1 - x0) // 2, (y1 - y0) // 2))
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
    cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


def cap_width(key: str) -> int:
    return max(CAP_H + 2, text_width(key, 13, 600) + 14)


def key_cap(img: np.ndarray, key: str, x: int, y: int) -> int:
    """Key cap with its upper edge at y; returns the x position after it."""
    width = cap_width(key)
    rounded(img, x, y, x + width, y + CAP_H, CAP_EDGE, 5)
    rounded(img, x + 1, y + 1, x + width - 1, y + CAP_H - 2, CAP_FILL, 4)   # the thicker lower edge gives it depth
    put(img, key, x + width // 2, y + CAP_H - 7, 13, TEXT, 600, "center")
    return x + width


def flag(img: np.ndarray, text: str, x: int, y: int, color) -> None:
    """Small label next to a vertical marker at x; left of it if there is no room on the right."""
    width = text_width(text, 12, 600) + 12
    x0 = x + 3 if x + 3 + width < img.shape[1] else x - 3 - width
    rounded(img, x0, y, x0 + width, y + 17, color, 4)
    put(img, text, x0 + 6, y + 13, 12, BG, 600)


def legend_image(width: int, legend=None) -> np.ndarray:
    """All keys in groups; the groups continue on a new line if the window is too narrow for one."""
    blocks = []
    for title, entries in (LEGEND if legend is None else legend):
        columns = [entries[k:k + 2] for k in range(0, len(entries), 2)]        # two entries below each other
        widths = [max(sum(cap_width(key) + 4 for key in keys) + 6 + text_width(text, 14) for keys, text in column)
                  for column in columns]
        blocks.append((title, columns, widths, sum(widths) + 24 * (len(columns) - 1)))
    lines, x = [[]], PAD
    for block in blocks:
        if lines[-1] and x + block[3] > width - PAD:
            lines.append([])
            x = PAD
        lines[-1].append((x, block))
        x += block[3] + GROUP_GAP
    img = np.full((len(lines) * LEGEND_LINE_H + 6, width, 3), BG, np.uint8)
    for number, line in enumerate(lines):
        y = 12 + number * LEGEND_LINE_H
        for x, (title, columns, widths, _) in line:
            if x > PAD:
                cv2.line(img, (x - GROUP_GAP // 2, y), (x - GROUP_GAP // 2, y + LEGEND_LINE_H - 18), EDGE, 1)
            put(img, title, x, y + 10, 11, MUTED, 700)
            for column, column_width in zip(columns, widths):
                for row, (keys, text) in enumerate(column):
                    top, cx = y + 21 + row * 28, x
                    for key in keys:
                        cx = key_cap(img, key, cx, top) + 4
                    put(img, text, cx + 6, top + CAP_H - 6, 14, SOFT)
                x += column_width + 24
    return img


@lru_cache(maxsize=1)
def step_spans() -> tuple[tuple[int, int], tuple[int, int]]:
    """Left and right end of the two steps in the bar at the top (for drawing and for clicks)."""
    spans, x = [], PAD
    for title in STEP_TITLES:
        width = 36 + text_width(title, 15, 700) + 14
        spans.append((x, x + width))
        x += width + 44
    return tuple(spans)


def button_span(width: int, label: str) -> tuple[int, int]:
    """Left and right end of the button at the right end of the bar with the steps."""
    return width - PAD - text_width(label, 14, 700) - 36, width - PAD


def steps_bar(width: int, current: int, first_done: bool, second_open: bool, note: str = "", button: str = "",
              primary: bool = False) -> np.ndarray:
    """The two steps of the app: which one is shown (1 or 2), whether step 1 is done and step 2 can be opened.

    button: label of a button at the right end (see button_span); primary: it is the thing to do next.
    """
    band = np.full((STEPS_H, width, 3), PANEL, np.uint8)
    base = STEPS_H // 2 + 5
    for number, (title, (x0, x1)) in enumerate(zip(STEP_TITLES, step_spans()), 1):
        active, locked = number == current, number == 2 and not second_open
        done = number == 1 and first_done
        color = C_START if done else TEXT if active else MUTED if locked else SOFT
        centre = (x0 + 13, STEPS_H // 2)
        if done:
            cv2.circle(band, centre, 12, color, -1, cv2.LINE_AA)
            cv2.polylines(band, [np.array([(centre[0] - 6, centre[1]), (centre[0] - 2, centre[1] + 4),
                                           (centre[0] + 6, centre[1] - 4)], np.int32)], False, PANEL, 2, cv2.LINE_AA)
        elif active:
            cv2.circle(band, centre, 12, color, -1, cv2.LINE_AA)
            put(band, str(number), centre[0], base, 14, PANEL, 700, "center")
        else:
            cv2.circle(band, centre, 12, color, 1, cv2.LINE_AA)
            put(band, str(number), centre[0], base, 14, color, 600, "center")
        put(band, title, x0 + 36, base, 15, TEXT if active else MUTED if locked else SOFT, 700 if active else 400)
        if active:
            cv2.rectangle(band, (x0, STEPS_H - 3), (x1, STEPS_H - 1), TEXT, -1)
        if number == 1:                 # arrow to the next step
            x = x1 + 22
            cv2.polylines(band, [np.array([(x - 4, STEPS_H // 2 - 6), (x + 3, STEPS_H // 2), (x - 4, STEPS_H // 2 + 6)],
                                          np.int32)], False, MUTED, 1, cv2.LINE_AA)
        elif locked:
            put(band, "opens when step 1 is finished", x1 + 6, base, 13, MUTED)
    right = width - PAD
    if button:
        x0, x1 = button_span(width, button)
        rounded(band, x0, 7, x1, STEPS_H - 8, C_START if primary else TRACK, 8)
        put(band, button, (x0 + x1) // 2, base, 14, BG if primary else TEXT, 700, "center")
        right = x0 - 20
    if note and right - text_width(note, 13) > step_spans()[1][1] + 220:      # only if there is room for it
        put(band, note, right, base, 13, MUTED, align="right")
    cv2.line(band, (0, STEPS_H - 1), (width, STEPS_H - 1), EDGE, 1)
    return band


def screen_size() -> tuple[int, int] | None:
    """Space for a window on the main screen in pixels (without the task bar), None if it cannot be found."""
    try:
        if sys.platform == "win32":
            import ctypes
            user32 = ctypes.windll.user32
            return int(user32.GetSystemMetrics(16)) - 16, int(user32.GetSystemMetrics(17)) - 16
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        size = root.winfo_screenwidth() - 40, root.winfo_screenheight() - 120
        root.destroy()
        return size
    except Exception:
        return None


def fit_height(aspects: list[float]) -> int:
    """Largest height of the camera images with which the whole window fits on the screen."""
    screen = screen_size()
    if screen is None:
        return 540
    height = screen[0] / sum(aspects)
    for _ in range(3):                  # a narrower window can need one more line for the legend
        width = sum(int(round(height * aspect)) for aspect in aspects)
        other = STEPS_H + HEADER_H + SOUND_H + OVERVIEW_H + STATUS_H + legend_image(width).shape[0]
        height = min(height, screen[1] - other)
    return int(np.clip(height, 360, 1080)) // 2 * 2


# --------------------------------------------------------------------------- sound
class SoundTrack:
    """Sound of cam1 on the time axis of the cam1 images, prepared for drawing."""

    def __init__(self, video_cam1: str, delay_ms: float):
        path = video_file(video_cam1)
        info = probe(path)
        x = decode_audio(path, SOUND_SR).astype(np.float64)
        x = signal.sosfiltfilt(signal.butter(4, SOUND_HIGHPASS_HZ, "highpass", fs=SOUND_SR, output="sos"), x)
        peak = float(np.percentile(np.abs(x), 99.995)) or 1.0
        x = np.clip(x / peak, -1.0, 1.0)
        x = np.sign(x) * np.sqrt(np.abs(x))        # square root: a quiet impact stays visible next to a clap
        self.pad = int(max(SOUND_SPANS_S) * SOUND_SR)          # silence before and after the recording
        self.samples = np.concatenate([np.zeros(self.pad), x, np.zeros(self.pad)]).astype(np.float32)
        # video time of the first sample; the sound is `delay_ms` late against the image
        self.t0 = info["audio_start"] - info["video_start"] - delay_ms / 1000.0

    def columns(self, t_left: float, t_right: float, width: int) -> tuple[np.ndarray, np.ndarray]:
        """Lowest and highest sample (-1 to 1) of each of `width` pixel columns between two image times."""
        edges = (np.linspace(t_left, t_right, width + 1) - self.t0) * SOUND_SR + self.pad
        edges = np.clip(np.floor(edges).astype(np.int64), 0, len(self.samples) - 1)
        low = np.minimum.reduceat(self.samples, edges[:-1])
        high = np.maximum.reduceat(self.samples, edges[:-1])
        # let neighbouring columns touch, so that the curve has no gaps
        return (np.minimum(low, np.concatenate([high[:1], high[:-1]])),
                np.maximum(high, np.concatenate([low[:1], low[:-1]])))


# --------------------------------------------------------------------------- video access
class Reader:
    """Scaled frames of one camera with a small cache. The frame numbers are exact (see FrameReader)."""

    def __init__(self, source: FrameReader, height: int, cache: int = 240):
        self.source = source
        w, h = source.cap.get(cv2.CAP_PROP_FRAME_WIDTH), source.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        self.size = (int(round(height * w / h)), height)
        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.cache_size = cache

    def _load(self, i: int) -> np.ndarray | None:
        img = self.source.read(i)
        if img is None:
            return None
        small = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        self.cache[i] = small
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return small

    def get(self, i: int) -> np.ndarray | None:
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        current = self.source.current
        if current is not None and 0 < current - i <= 3:
            # a step backwards is decoded from the key frame before it: load the frames before it as well,
            # so that the next steps backwards are fast
            for j in range(max(0, i - 30), i):
                if j not in self.cache:
                    self._load(j)
        return self._load(i)


def _text(img, text, org, size=15, color=TEXT):
    """Text on a dark box, readable on any background."""
    x, y = org
    cv2.rectangle(img, (x - 6, y - size - 2), (x + text_width(text, size, 500) + 6, y + 6), (0, 0, 0), -1)
    put(img, text, x, y, size, color, 500)


# --------------------------------------------------------------------------- viewer
def run(video_cam1: str, maps: dict[str, SyncMap], traj: int, height: int | None,
        start_step: int = 1, step2_options: dict | None = None) -> None:
    """The app. start_step 2: show step 2 first. step2_options: only, ext, quality for task2c_finish.page."""
    any_map = next(iter(maps.values()))
    fps, count1 = any_map.fps_cam1, any_map.frames_cam1
    sources = open_readers(video_cam1, maps)
    if height is None:
        height = fit_height([source.cap.get(cv2.CAP_PROP_FRAME_WIDTH) / source.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                             for source in sources.values()])
    readers = {camera: Reader(source, height) for camera, source in sources.items()}
    width = sum(reader.size[0] for reader in readers.values())
    step_small, step_big = max(1, round(fps / 10)), max(1, round(fps))

    events = sorted(load_sound_events(video_cam1), key=lambda e: e.t_s)
    event_times = [e.t_s for e in events]
    claps = sorted({e.frame_cam1 for e in events if e.kind == "clap"})
    sounds = sorted({e.frame_cam1 for e in events})
    if not claps:
        print("NOTE: no claps in results/task2/sound_events.csv, the keys c and x do nothing "
              "(run task2a_sync_by_clap, see its option --clap-level-db)")
    delay_ms = any_map.audio_delay_cam1_ms
    sound = SoundTrack(video_cam1, delay_ms)
    legend = legend_image(width)

    # where the parts of the window are (rows of the image)
    y_sound = HEADER_H + height
    y_overview = y_sound + SOUND_H
    over_x0, over_x1 = PAD + 52, width - PAD - 52            # ends of the overview bar

    state = {"i": 0, "start": None, "end": None, "release": None, "traj": traj, "play": False,
             "saved": [], "msg": "", "throws": load_throws(), "zoom": 0, "drag": False,
             "positions": landing_position.load_positions(),   # landing points that are confirmed
             "go_on": False,            # F was pressed although some claps have no throw: once more goes on
             "released": False,         # step 2 was opened with claps left over: step 1 counts as finished
             "to_step2": False}         # step 2 was clicked in the bar at the top

    def recorded() -> list[Throw]:
        return [t for t in state["throws"] if t.video_cam1 == video_cam1]

    def open_claps() -> list[int]:
        """Claps that do not belong to a saved throw (a throw may start up to half a second after its clap)."""
        throws = recorded()
        return [c for c in claps if not any(t.start - step_big // 2 <= c <= t.end for t in throws)]

    def to_clap(frame: int) -> None:
        """Go to a clap and propose it as start; marks that lie before it are dropped."""
        state["i"] = state["start"] = frame
        if state["end"] is not None and state["end"] <= frame:
            state["end"] = None
        if state["release"] is not None and state["release"] < frame:
            state["release"] = None

    def jump(positions: list[int], direction: int) -> int | None:
        """Next (direction 1) or previous (-1) entry of a sorted list of frames, seen from the current frame."""
        k = bisect_right(positions, state["i"]) if direction == 1 else bisect_left(positions, state["i"]) - 1
        return positions[k] if 0 <= k < len(positions) else None

    # start at the first clap after the last throw that is already marked
    done = max((t.end for t in recorded()), default=-1)
    first = next((c for c in claps if c > done), None)
    if first is not None:
        to_clap(first)
    elif done >= 0:
        state["i"] = min(done + 1, count1 - 1)

    def marks():
        return (("start", state["start"], C_START), ("release", state["release"], C_RELEASE),
                ("end", state["end"], C_END))

    # ----------------------------------------------------------------------- parts of the window
    def panel(camera: str, index: int, label: str) -> np.ndarray:
        reader = readers[camera]
        img = reader.get(index)
        if img is None:
            img = np.zeros((reader.size[1], reader.size[0], 3), np.uint8)
            _text(img, "outside video", (12, 56), 14, C_NOTE)
        else:
            img = img.copy()
        _text(img, label, (12, 26))
        return img

    def header() -> np.ndarray:
        """Number of the throw, its marks and the position in the recording."""
        band = np.full((HEADER_H, width, 3), BG, np.uint8)
        i, start, end = state["i"], state["start"], state["end"]
        base = HEADER_H // 2 + 7
        name = f"THROW {state['traj']:03d}"
        x = PAD + text_width(name, 19, 700) + 28
        rounded(band, PAD, 11, x, HEADER_H - 12, TEXT, 8)
        put(band, name, PAD + 14, base, 19, BG, 700)
        x += 26
        for label, value, color in marks():
            cv2.circle(band, (x + 5, base - 5), 5, color, -1, cv2.LINE_AA)
            x = put(band, label, x + 17, base, 14, MUTED)
            x = put(band, "-" if value is None else str(value), x + 8, base, 17,
                    MUTED if value is None else TEXT, 600) + 26
        if start is not None:
            last = end if end is not None else max(i, start)
            x = put(band, f"frame id {i - start}", x + 6, base, 14, SOFT)
            if last > start:
                x = put(band, f"length {last - start + 1} frames = {(last - start + 1) / fps:.2f} s",
                        x + 22, base, 14, SOFT)

        items = [(f"frame {i}", 17, TEXT, 600), (format_time(i / fps), 15, SOFT, 400)]
        if claps:
            k = bisect_right(claps, i)
            where = f"at clap {k} of {len(claps)}" if k and claps[k - 1] == i else \
                f"between clap {k} and {k + 1} of {len(claps)}" if 0 < k < len(claps) else \
                f"before clap 1 of {len(claps)}" if k == 0 else f"after clap {k} of {len(claps)}"
            items = [(where, 14, MUTED, 400), (f"{len(recorded())} saved", 14, MUTED, 400)] + items
        right = width - PAD
        for text, size, color, weight in reversed(items):
            right -= text_width(text, size, weight)
            if right < x + 30:              # no room left in a narrow window
                break
            put(band, text, right, base, size, color, weight)
            right -= 22
        cv2.line(band, (0, HEADER_H - 1), (width, HEADER_H - 1), EDGE, 1)
        return band

    def sound_band() -> np.ndarray:
        """Sound of cam1 around the current frame; the current frame is always in the middle."""
        band = np.full((SOUND_H, width, 3), PANEL, np.uint8)
        i, start, end = state["i"], state["start"], state["end"]
        span = SOUND_SPANS_S[state["zoom"]]
        t_left = i / fps - span / 2
        top, axis = 46, SOUND_H - 26                 # the curve is drawn between these rows

        def x_of(t: float) -> int:
            return int(round((t - t_left) * width / span))

        if start is not None:                        # range that is being marked
            last = end if end is not None else max(i, start)
            x0, x1 = max(0, x_of(start / fps)), min(width, x_of(last / fps))
            if x1 > x0:
                band[26:axis, x0:x1] = RANGE_TINT

        # time axis in cam1 frames
        per_frame = width / (span * fps)
        minor = next(s for s in TICK_STEPS if s * per_frame >= 7)
        major = next(s for s in TICK_STEPS if s * per_frame >= 70)
        cv2.line(band, (0, axis), (width, axis), EDGE, 1)
        first_tick = max(0, int(np.ceil(t_left * fps / minor)) * minor)
        for k in range(first_tick, min(count1 - 1, int((t_left + span) * fps)) + 1, minor):
            x = x_of(k / fps)
            if minor * per_frame >= 20:              # zoomed in: one thin line per frame
                cv2.line(band, (x, top - 6), (x, axis), TRACK, 1)
            if k % major == 0:
                cv2.line(band, (x, axis), (x, axis + 6), MUTED, 1)
                put(band, str(k), x, SOUND_H - 6, 12, MUTED, align="center")
            else:
                cv2.line(band, (x, axis), (x, axis + 3), EDGE, 1)
        for throw in recorded():                     # throws that are saved already
            x0, x1 = max(0, x_of(throw.start / fps)), min(width - 1, x_of(throw.end / fps))
            if x1 >= x0:
                cv2.rectangle(band, (x0, axis - 3), (x1, axis), C_SAVED, -1)

        low, high = sound.columns(t_left, t_left + span, width)
        middle, reach = (top + axis) // 2, (axis - top) // 2 - 3
        rows = np.arange(SOUND_H)[:, None]
        band[(rows >= np.round(middle - high * reach)) & (rows <= np.round(middle - low * reach))] = C_WAVE

        # sounds that were found: claps with their number, the others as a small tick
        for k in range(bisect_left(event_times, t_left), bisect_right(event_times, t_left + span)):
            x = x_of(events[k].t_s)
            if events[k].kind == "clap":
                cv2.line(band, (x, 26), (x, axis), C_CLAP, 1)
                number = bisect_right(claps, events[k].frame_cam1)
                put(band, f"clap {number}", x - 6, 39, 12, C_CLAP, 600, "right")
            else:
                cv2.fillConvexPoly(band, np.array([[x - 4, top - 12], [x + 4, top - 12], [x, top - 5]]), MUTED,
                                   cv2.LINE_AA)
        for label, value, color in marks():
            if value is not None and 0 <= x_of(value / fps) < width:
                x = x_of(value / fps)
                cv2.line(band, (x, 26), (x, axis), color, 2)
                flag(band, label, x, 26, color)

        x = x_of(i / fps)                            # current frame
        cv2.line(band, (x, 26), (x, axis + 8), TEXT, 1)
        cv2.fillConvexPoly(band, np.array([[x - 6, 24], [x + 6, 24], [x, 32]]), TEXT, cv2.LINE_AA)

        x = put(band, "SOUND", PAD, 17, 11, MUTED, 700)
        if delay_ms:
            put(band, f"cam1, moved by {delay_ms:.0f} ms onto the image: a sharp rise marks the frame of an impact",
                x + 12, 17, 12, MUTED)
        else:
            put(band, "cam1, delay against the image not measured: run task2a_sync_check --apply",
                x + 12, 17, 12, C_NOTE)
        put(band, f"{span:g} s wide", width - PAD, 17, 12, MUTED, align="right")
        return band

    def overview_band() -> np.ndarray:
        """The whole recording: saved throws, claps and the current position."""
        band = np.full((OVERVIEW_H, width, 3), BG, np.uint8)
        y0, y1 = 17, 31

        def x_of(frame: float) -> int:
            return int(round(over_x0 + frame / max(1, count1 - 1) * (over_x1 - over_x0)))

        put(band, "00:00", over_x0 - 10, y1 - 2, 12, MUTED, align="right")
        put(band, format_time(count1 / fps)[:5], over_x1 + 10, y1 - 2, 12, MUTED)
        rounded(band, over_x0, y0, over_x1, y1, TRACK, 4)
        for throw in recorded():
            cv2.rectangle(band, (x_of(throw.start), y0), (max(x_of(throw.end), x_of(throw.start) + 1), y1),
                          C_SAVED, -1)
        for clap in claps:
            cv2.line(band, (x_of(clap), y0 - 6), (x_of(clap), y0 - 3), C_CLAP, 1)
        for _, value, color in marks():
            if value is not None:
                cv2.line(band, (x_of(value), y0 - 2), (x_of(value), y1 + 2), color, 2)
        x = x_of(state["i"])
        cv2.line(band, (x, y0 - 8), (x, y1 + 8), TEXT, 2)
        return band

    def status_band() -> np.ndarray:
        """A message, or what to do next."""
        band = np.full((STATUS_H, width, 3), PANEL, np.uint8)
        i, start, end = state["i"], state["start"], state["end"]
        inside = [t.trajectory for t in recorded() if t.start <= i <= t.end]
        if state["msg"]:
            text, color = state["msg"], C_ERROR
        elif inside:
            point = state["positions"].get(inside[0])
            text, color = f"this frame belongs to throw {', '.join(f'{t:03d}' for t in inside)}, " \
                          "which is saved already" + ("" if point is None else
                                                      f" (landing point x {point[0]:+.1f} cm, y {point[1]:+.1f} cm)"), \
                          C_NOTE
        elif claps and state["throws"] and not open_claps() and end is None:
            text, color = "Every clap has a throw. Click Next at the top right (or press F) to go on to step 2: " \
                          "frames and landing points.", C_START
        elif start is None:
            text, color = "Press C to go to the next clap: it is proposed as the start of the throw.", SOFT
        elif end is None:
            text, color = "Go to the first frame in which the ball touches the sheet or the table " \
                          "(the key . jumps to the next sound), then press 2.", SOFT
        else:
            text, color = f"Press N or Enter to save throw {state['traj']:03d} " \
                          f"(frame id 0 to {end - start}).", C_START
        cv2.circle(band, (PAD + 5, STATUS_H // 2), 4, color, -1, cv2.LINE_AA)
        put(band, text, PAD + 18, STATUS_H // 2 + 5, 14, color)
        return band

    def finished() -> bool:
        """Step 1 is finished: every clap has a throw, or step 2 was opened although claps are left."""
        return bool(state["throws"]) and (state["released"] or not open_claps())

    def bar() -> np.ndarray:
        left = len(open_claps())
        note = f"{len(claps) - left} of {len(claps)} claps have a throw" if claps else f"{len(recorded())} throws saved"
        done = finished()
        # the button to go on is there as soon as a throw is saved; it is green when step 1 is finished
        return steps_bar(width, 1, done, done, note, NEXT_BUTTON if state["throws"] else "",
                         done and state["end"] is None)

    def compose() -> np.ndarray:
        i = state["i"]
        panels = [panel("cam1", i, f"cam1  frame {i}  t = {format_time(i / fps)}")]
        panels += [panel(camera, m.frame(i), f"{camera}  frame {m.frame(i)}") for camera, m in maps.items()]
        return np.vstack([bar(), header(), np.hstack(panels), sound_band(), overview_band(), status_band(), legend])

    # ----------------------------------------------------------------------- actions
    def save():
        start, end = state["start"], state["end"]
        if start is None or end is None:
            state["msg"] = "set the start (1 or a clap with c) and the end (2) first"
            return
        throw = Throw(trajectory=state["traj"], video_cam1=video_cam1, start=start, end=end,
                      release=state["release"])
        before = next((t for t in state["throws"] if t.trajectory == throw.trajectory), None)
        replaced = before is not None
        try:
            state["throws"] = add_throws([throw], replace=True)
        except ValueError as error:
            print("not saved:\n  " + str(error).replace("\n", "\n  "))
            state["msg"] = "not saved: " + str(error).split("\n")[0]
            return
        print(("replaced " if replaced else "saved ") + describe(throw, maps))
        if replaced and before.end != end:                  # the landing point was measured at the old end
            landing_position.store(throw.trajectory, None, "open")
            state["positions"] = landing_position.load_positions()
        state["saved"].append(throw.trajectory)
        state["traj"] += 1
        state["start"] = state["end"] = state["release"] = None
        following = next((c for c in claps if c > end), None)
        if following is not None:
            to_clap(following)

    def undo():
        if not state["saved"]:
            state["msg"] = "nothing to undo in this session"
            return
        number = state["saved"].pop()
        remove_throw(number)
        landing_position.store(number, None, "open")       # a landing point of this throw goes with it
        state["throws"], state["positions"] = load_throws(), landing_position.load_positions()
        state["traj"] = number
        print(f"removed traj {number:03d}")

    def second_step(asked: bool = True) -> bool:
        """Show step 2 in this window if step 1 is finished. Returns False if the app is to be closed."""
        left = open_claps()
        if state["end"] is not None:
            state["msg"] = "this throw is not saved yet: save it (N) or clear the marks (R), then click Next again"
        elif not state["throws"]:
            state["msg"] = "step 2 opens when the throws are marked: no throw is saved yet"
        elif asked and left and not state["go_on"] and not state["released"]:
            state["go_on"] = True
            state["msg"] = f"{len(left)} of {len(claps)} claps have no throw yet (the next one is clap " \
                           f"{bisect_right(claps, left[0])} at frame {left[0]}). Click Next (or press F) again " \
                           "to finish step 1 and go on anyway."
        else:
            state["play"], state["released"] = False, True
            from src.task2_data_acquisition import task2c_finish   # here: task2c_finish uses the drawing code above
            target = task2c_finish.page(WINDOW, (width, STEPS_H + y_overview + OVERVIEW_H + STATUS_H + legend.shape[0]),
                                        **(step2_options or {}))
            state["throws"], state["positions"] = load_throws(), landing_position.load_positions()
            cv2.setMouseCallback(WINDOW, on_mouse)
            return target != "quit"
        return True

    def on_mouse(event, x, y, flags, _):
        y -= STEPS_H                    # the rows below are counted from the lower edge of the bar with the steps
        if event == cv2.EVENT_LBUTTONDOWN and y < 0:            # step 2 or the button Next in the bar
            state["to_step2"] = step_spans()[1][0] <= x < step_spans()[1][1] \
                or bool(state["throws"]) and button_span(width, NEXT_BUTTON)[0] <= x
            return
        if event == cv2.EVENT_LBUTTONUP:
            state["drag"] = False
        elif event == cv2.EVENT_LBUTTONDOWN and y_sound <= y < y_sound + SOUND_H:
            # first frame at or after the clicked moment: for an impact this is the first frame that can show it
            t = state["i"] / fps + (x - width / 2) * SOUND_SPANS_S[state["zoom"]] / width
            state["i"] = int(np.clip(np.ceil(t * fps - 1e-6), 0, count1 - 1))
            state["play"] = False
        elif event == cv2.EVENT_LBUTTONDOWN and y_overview <= y < y_overview + OVERVIEW_H:
            state["drag"] = True
        if state["drag"] and event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE):
            share = (x - over_x0) / (over_x1 - over_x0)
            state["i"] = int(np.clip(round(share * (count1 - 1)), 0, count1 - 1))
            state["play"] = False

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    view = compose()
    cv2.imshow(WINDOW, view)
    cv2.resizeWindow(WINDOW, view.shape[1], view.shape[0])     # one image pixel = one screen pixel
    screen = screen_size()
    cv2.moveWindow(WINDOW, max(0, (screen[0] - view.shape[1]) // 2) if screen else 0, 0)
    cv2.setMouseCallback(WINDOW, on_mouse)

    moves = {ord("d"): 1, ord("a"): -1, ord("w"): step_small, ord("s"): -step_small,
             ord("e"): step_big, ord("q"): -step_big}
    shown = None
    if start_step == 2 and not second_step(asked=False):
        cv2.destroyAllWindows()
        return
    while True:
        current = (state["i"], state["start"], state["end"], state["release"], state["traj"], state["msg"],
                   len(state["throws"]), state["zoom"])
        if current != shown:            # redraw only on change (mouse, keys, playback)
            cv2.imshow(WINDOW, compose())
            shown = current
        key = cv2.waitKey(1 if state["play"] else 30) & 0xFF
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if state["play"]:
            state["i"] = min(state["i"] + 1, count1 - 1)
        if state["to_step2"]:           # click on Next or on step 2 in the bar: the same as the key F
            state["to_step2"], key = False, ord("f")
        if key == 255:                  # no key pressed
            continue
        if ord("A") <= key <= ord("Z"):  # caps lock or shift
            key += 32
        state["msg"] = ""
        if key not in (ord("f"), 9):
            state["go_on"] = False
        if key in moves:
            state["i"] = int(np.clip(state["i"] + moves[key], 0, count1 - 1))
        elif key == ord(" "):
            state["play"] = not state["play"]
        elif key in (ord("c"), ord("x")):
            target = jump(claps, 1 if key == ord("c") else -1)
            if target is None:
                state["msg"] = "no further clap in this direction"
            else:
                to_clap(target)
        elif key in (ord("."), ord(",")):
            target = jump(sounds, 1 if key == ord(".") else -1)
            if target is None:
                state["msg"] = "no further sound in this direction"
            else:
                state["i"] = target
        elif key == ord("1"):
            state["start"] = state["i"]
        elif key == ord("2"):
            state["end"] = state["i"]
        elif key == ord("3"):
            state["release"] = state["i"]
        elif key == ord("r"):
            state["start"] = state["end"] = state["release"] = None
        elif key in (ord("n"), 13, 10):
            save()
        elif key == ord("u"):
            undo()
        elif key == ord("+"):
            state["traj"] += 1
        elif key == ord("-"):
            state["traj"] = max(1, state["traj"] - 1)
        elif key == ord("z"):
            state["zoom"] = (state["zoom"] + 1) % len(SOUND_SPANS_S)
        elif key in (ord("f"), 9):      # f or Tab
            if not second_step():
                break
            shown = None
        elif key == ord("g"):
            state["play"] = False
            state["msg"] = "type the frame or the time in the terminal window, then press Enter there"
            cv2.imshow(WINDOW, compose())
            cv2.waitKey(1)
            state["msg"] = ""
            try:
                typed = input("go to cam1 frame (e.g. 8700) or time (e.g. 01:12.500): ")
                state["i"] = int(np.clip(parse_position(typed, fps), 0, count1 - 1))
            except (ValueError, EOFError):
                state["msg"] = "could not read the frame or time"
            shown = None
    cv2.destroyAllWindows()


def main(start_step: int = 1) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--list", action="store_true", help="list the synchronized recordings")
    parser.add_argument("--video", help="cam1 recording, relative to data/videos_raw/ "
                                        "(only needed with more than one synchronized recording)")
    parser.add_argument("--traj", type=int, help="number of the next throw (default: highest in throws.csv + 1)")
    parser.add_argument("--height", type=int, help="display height of the cameras in pixels "
                                                   "(default: as large as the screen allows)")
    parser.add_argument("--ext", choices=("png", "jpg"), default="png",
                        help="step 2: image format of the frames (default png: lossless)")
    parser.add_argument("--quality", type=int, default=95, help="step 2: JPEG quality (default 95)")
    parser.add_argument("--only", type=int, nargs="+", metavar="TRAJ",
                        help="step 2: only these trajectories (default: all)")
    args = parser.parse_args()

    throws = load_throws()
    if args.list:
        for video in cam1_videos():
            maps = sync_maps_for(video)
            done = [t.trajectory for t in throws if t.video_cam1 == video]
            cameras = ", ".join(f"{camera} {m.offset_frames:+.2f} frames" for camera, m in maps.items())
            print(f"{video}   offset at the clap: {cameras}   throws marked: {len(done)}")
        return
    maps = sync_maps_for(args.video)
    video_cam1 = next(iter(maps.values())).video_cam1
    traj = args.traj or max([t.trajectory for t in throws], default=0) + 1
    print(f"{THROWS.relative_to(PROJECT_ROOT)}: next throw gets trajectory {traj:03d}")
    print(__doc__[__doc__.index("Keys    :"):__doc__.index("Note    :")].rstrip())
    run(video_cam1, maps, traj, args.height, start_step,
        {"only": args.only, "ext": args.ext, "quality": args.quality})


if __name__ == "__main__":
    main()

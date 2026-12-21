"""Step 2 of the app for task 2: save the frames, measure the landing points, check, confirm.

Purpose : Tasks 2b, 2c and 2d after the throws are in data/throws.csv. This is the second page of
          the window of task2c_mark_throws (key f or Tab there, when step 1 is finished). The page
          shows a checklist on the left and all throws with their state on the right:
          1. Frames  : the frames of every throw that is not on the disk yet are exported from the
                       raw videos (cam1 and cam2, same frame id = same moment; task2c_extract_frames).
                       The disk space is shown before anything is written.
          2. Landing : the landing point of every throw is measured in the landing camera
                       (task2b_landing_position).
          3. Checks  : image counts and names, data/frame_times.csv, some images against the raw
                       videos, data/throws.csv against data/landing_positions.csv.
          4. Confirm : every landing point is shown. Only a point that you accept is written to
                       data/landing_positions.csv; you can also set the ball centre by hand or
                       reject the point. Each decision is stored at once.
          Only what is still missing is done: throws whose frames are complete are not exported
          again, landing points that are decided are not asked again (unless the end of the throw
          was changed in step 1).
Input   : data/throws.csv, results/task2/sync_offsets.csv and sound_events.csv, data/videos_raw/
Output  : data/frames/trajNNN/camK/trajNNN_camK_frameFFFF.png, data/frame_times.csv,
          data/landing_positions.csv (trajectory, x_cm, y_cm),
          results/task2/landing_measurements.csv, data/landing_check/trajNNN/trajNNN_landing_point.png
Run     : python -m src.task2_data_acquisition.task2c_finish [--only 3 4] [--ext jpg] [--quality 95]
          (from project_beer_pong/, in your own terminal: this opens the app of task2c_mark_throws
           with step 2 in front; the options are those of task2c_mark_throws)
Needs   : opencv-python (the full build), numpy, scipy, ffprobe on PATH.

Keys    : Enter   do everything that is missing / accept the landing point that is shown
          l       the same without saving the frames (landing points only)
          v       look at all landing points again
          x       reject the landing point      a / d   previous / next frame
          r       back to the measured point    b / n   previous / next throw (no decision)
          Tab     back to step 1                Esc     back to the checklist, there: quit
Mouse   : click on Start, Accept or Reject: the same as the key that is written next to it
          click into the large image: the ball centre is there (in the frame that is shown)
          click into the small image: show this part of the image large
          click on a throw in the table (while the landing points are shown): go to this throw
          click on Back at the top right (or on step 1): back to step 1
"""
from __future__ import annotations

import contextlib
import io
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np

from src.common.paths import (FRAME_TIMES, FRAMES, LANDING_CAMERA, LANDING_MEASUREMENTS, LANDING_POSITIONS,
                              PROJECT_ROOT, THROWS, landing_point_image)
from src.task2_data_acquisition import task2b_landing_position as landing_position
from src.task2_data_acquisition import task2c_extract_frames as extract
from src.task2_data_acquisition.task2a_sync_by_clap import load_sound_events, sync_maps_for
from src.task2_data_acquisition.task2c_mark_throws import (BACK_BUTTON, BG, C_END, C_ERROR, C_NOTE, C_RELEASE,
                                                           C_START, EDGE, MUTED, PAD, PANEL, SOFT, STEPS_H, TEXT,
                                                           TRACK, button_span, legend_image, put, rounded,
                                                           step_spans, steps_bar, text_width)
from src.task2_data_acquisition.task2c_ranges import Throw, check_against_landing, load_throws

VIEW_HALF_PX = 90             # the large image shows 180 x 180 pixels of the landing camera
HEADER_H, CAPTION_H, INFO_H = 60, 26, 106
PARTS = ("Save the frames of all throws", "Measure the landing points", "Check everything",
         "Confirm every landing point")
STATUS_COLOR = {"to measure": MUTED, "open": C_NOTE, "confirmed": C_START, "rejected": C_END, "failed": C_ERROR}
STATUS_TEXT = {"to measure": "to measure", "open": "to confirm", "confirmed": "confirmed", "rejected": "rejected",
               "failed": "not measurable"}
UNDECIDED = ("to measure", "open", "failed")

LEGEND_IDLE = (
    ("DO", ((("Enter",), "do everything that is missing"), (("L",), "the same without saving the frames"))),
    ("LOOK", ((("V",), "look at all landing points again"),)),
    ("STEP", ((("Tab",), "back to step 1"), (("Esc",), "quit"))),
)
LEGEND_WORKING = (
    ("RUNNING", ((("Esc",), "stop; what is not finished is done again at the next start"),)),
)
LEGEND_REVIEW = (
    ("DECIDE", ((("Enter",), "accept this landing point"), (("X",), "reject it"))),
    ("LOOK", ((("A", "D"), "previous / next frame"), (("R",), "back to the measured point"))),
    ("BY HAND", ((("Click",), "large image: the ball centre is there"),
                 (("Click",), "small image: show this part large"))),
    ("THROW", ((("B", "N"), "previous / next throw"), (("Click",), "table: go to this throw"))),
    ("STEP", ((("Esc",), "back to the checklist"), (("Tab",), "back to step 1"))),
)

# result of the last check of the frames, kept while the app runs: {key of the throws: (fine, lines)}
_checked: dict[tuple, tuple[bool, list[str]]] = {}


class Cancelled(Exception):
    """Esc was pressed while something was running or while the landing points were shown."""


class Leave(Exception):
    """The page is left: target "mark" (back to step 1) or "quit" (the window was closed)."""

    def __init__(self, target: str):
        super().__init__(target)
        self.target = target


def rel(path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def many(count: int, word: str) -> str:
    """Number and word: "1 throw", "3 throws"."""
    return f"{count} {word}" + ("" if count == 1 else "s")


# --------------------------------------------------------------------------- state
@dataclass
class Step:
    title: str
    state: str = "waiting"           # waiting, running, done, problem
    lines: list[str] = field(default_factory=list)
    progress: float | None = None


@dataclass
class Point:
    """The landing point of one throw as far as it is known."""
    throw: Throw
    status: str                      # to measure, open, confirmed, rejected, failed (image not readable, no sheet)
    x_cm: float | None = None
    y_cm: float | None = None
    method: str = ""
    notes: list[str] = field(default_factory=list)
    click: tuple[int, float, float] | None = None       # ball centre set by hand: (frame, u, v) of the landing camera

    @property
    def text(self) -> str:
        if self.x_cm is None:
            return "no value"
        return f"x {self.x_cm:+.1f} cm   y {self.y_cm:+.1f} cm"


class Measurer:
    """Measures landing points; keeps the video readers and the sound events of the recordings."""

    def __init__(self) -> None:
        self.readers, self.events = {}, {}

    def measure(self, throw: Throw):
        maps = sync_maps_for(throw.video_cam1)
        if LANDING_CAMERA not in maps:
            return None
        m = maps[LANDING_CAMERA]
        if m.video not in self.readers:
            self.readers[m.video] = landing_position.landing_reader(m)
            self.events[m.video] = load_sound_events(throw.video_cam1)
        return landing_position.measure(self.readers[m.video], m, throw.end, self.events[m.video])


def known_point(throw: Throw, measurements: dict, positions: dict) -> Point:
    """What is stored about the landing point of a throw; status "to measure" if it has to be measured (again)."""
    row = measurements.get(throw.trajectory)
    position = positions.get(throw.trajectory)
    if row is None:
        if position is None:
            return Point(throw, "to measure")
        return Point(throw, "confirmed", position[0], position[1], "entered by hand",
                     [f"value of {LANDING_POSITIONS.name} that was not measured here"])
    if int(row["end_frame_cam1"]) != throw.end:
        return Point(throw, "to measure")                   # the end of the throw was marked anew
    value = (round(float(row["x_cm"]), 1), round(float(row["y_cm"]), 1)) if row["x_cm"] else (None, None)
    click = None
    if row["method"] == "click" and row["u_px"]:
        click = (int(round(float(row["frame_landing"]))), float(row["u_px"]), float(row["v_px"]))
    if row["status"] == "confirmed" and position is not None:
        return Point(throw, "confirmed", position[0], position[1], row["method"], click=click)
    status = "rejected" if row["status"] == "rejected" else "open"
    return Point(throw, status, value[0], value[1], row["method"], click=click)


def point_of(throw: Throw, landing, status: str = "open") -> Point:
    if landing is None:
        return Point(throw, "failed", notes=[landing_position.describe(None)])
    if not landing.found:
        return Point(throw, status, method="none", notes=landing.notes())
    click = (int(round(landing.frame)), landing.u, landing.v) if landing.method == "click" else None
    return Point(throw, status, round(landing.x_cm, 1), round(landing.y_cm, 1), landing.method, landing.notes(),
                 click)


def incomplete(throws: list[Throw]) -> list[Throw]:
    """Throws whose frames or frame_times.csv rows are not complete on the disk."""
    times = extract.load_frame_times()
    return [t for t in throws if extract.throw_problems(t, times)[0]]


def survey(only: list[int] | None) -> tuple[list[Throw], list[Throw], list[Point]]:
    """What there is: (throws, throws whose frames are not complete on the disk, landing points)."""
    throws = load_throws()
    if only:
        throws = [t for t in throws if t.trajectory in set(only)]
    measurements, positions = landing_position.load_measurements(), landing_position.load_positions()
    return throws, incomplete(throws), [known_point(t, measurements, positions) for t in throws]


# --------------------------------------------------------------------------- drawing
def pill(img: np.ndarray, text: str, x: int, y: int, color, size: int = 13) -> int:
    """Label on a coloured background with its upper edge at y; returns the x position after it."""
    width = text_width(text, size, 700) + 20
    rounded(img, x, y, x + width, y + size + 13, color, 7)
    put(img, text, x + 10, y + size + 5, size, BG, 700)
    return x + width


def clipped(text: str, size: int, width: int) -> str:
    """The text, shortened so that it is not wider than `width` pixels."""
    if text_width(text, size) <= width:
        return text
    while len(text) > 4 and text_width(text + " ...", size) > width:
        text = text[:-4]
    return text + " ..."


def wrapped(text: str, size: int, width: int) -> list[str]:
    """The text in lines that are not wider than `width` pixels, broken at the spaces."""
    lines, line = [], ""
    for word in text.split(" "):
        longer = f"{line} {word}" if line else word
        if line and text_width(longer, size) > width:
            lines.append(line)
            line = word
        else:
            line = longer
    return lines + [line]


def bar(img: np.ndarray, x0: int, y: int, x1: int, share: float, color) -> None:
    rounded(img, x0, y, x1, y + 8, TRACK, 4)
    if share > 0:
        rounded(img, x0, y, x0 + max(8, int(round((x1 - x0) * min(share, 1.0)))), y + 8, color, 4)


@lru_cache(maxsize=16)
def legend_band(width: int, legend: tuple) -> np.ndarray:
    return legend_image(width, legend)


@lru_cache(maxsize=4)
def frame_rate(video_cam1: str) -> float:
    return next(iter(sync_maps_for(video_cam1).values())).fps_cam1


def throws_table(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, points: list[Point], saved: set[int],
                 current: int | None = None) -> list[tuple[int, int, int]]:
    """All throws with the state of their frames and of their landing point.

    saved: trajectories whose frames are on the disk completely. current: index of the row to highlight.
    Returns the rows that were drawn as (upper edge, lower edge, index), for clicks.
    """
    columns = [("THROW", 76), ("CAM1 FRAMES", 150), ("LENGTH", 84), ("FRAMES", 110), ("LANDING POINT", 200),
               ("STATE", 126)]
    for name in ("CAM1 FRAMES", "LENGTH"):                  # a narrow window shows fewer columns
        if sum(width for _, width in columns) > x1 - x0:
            columns = [c for c in columns if c[0] != name]
    stretch = float(np.clip((x1 - x0) / sum(width for _, width in columns), 1.0, 1.5))
    starts = [x0 + int(stretch * sum(width for _, width in columns[:k])) for k in range(len(columns))]
    x = put(img, "THROWS", x0, y0 + 10, 11, MUTED, 700)
    put(img, f"{len(points)} marked   |   {len(saved & {p.throw.trajectory for p in points})} with frames   |   "
             f"{sum(p.status == 'confirmed' for p in points)} landing points confirmed", x + 14, y0 + 10, 12, MUTED)
    for (name, _), x in zip(columns, starts):
        put(img, name, x, y0 + 40, 11, MUTED, 700)
    cv2.line(img, (x0, y0 + 48), (x1, y0 + 48), EDGE, 1)
    top = y0 + 54
    row_h = int(np.clip((y1 - top) / max(1, len(points)), 17, 26))
    visible = max(1, (y1 - top) // row_h)
    first = 0
    if len(points) > visible:                               # not all rows fit: show those around the current one
        visible = max(1, visible - 1)
        first = int(np.clip((current or 0) - visible // 2, 0, len(points) - visible))
    size = 13 if row_h >= 20 else 12
    hits = []
    for n, point in enumerate(points[first:first + visible]):
        index, y = first + n, top + n * row_h
        base = y + row_h // 2 + 5
        if index == current:
            rounded(img, x0 - 8, y, x1, y + row_h - 1, TRACK, 4)
        throw = point.throw
        color = STATUS_COLOR[point.status]
        for (name, _), x in zip(columns, starts):
            if name == "THROW":
                put(img, f"{throw.trajectory:03d}", x, base, size, TEXT, 600)
            elif name == "CAM1 FRAMES":
                put(img, f"{throw.start} - {throw.end}", x, base, size, SOFT)
            elif name == "LENGTH":
                put(img, f"{throw.frames / frame_rate(throw.video_cam1):.2f} s", x, base, size, SOFT)
            elif name == "FRAMES":
                on_disk = throw.trajectory in saved
                cv2.circle(img, (x + 5, base - 5), 4, C_START if on_disk else MUTED, -1 if on_disk else 1, cv2.LINE_AA)
                put(img, f"2 x {throw.frames}" if on_disk else "not saved", x + 16, base, size,
                    SOFT if on_disk else MUTED)
            elif name == "LANDING POINT":
                put(img, "-" if point.x_cm is None else f"x {point.x_cm:+5.1f}   y {point.y_cm:+5.1f} cm", x, base,
                    size, TEXT if point.status == "confirmed" else SOFT if point.x_cm is not None else MUTED)
            else:
                cv2.circle(img, (x + 5, base - 5), 4, color, -1, cv2.LINE_AA)
                put(img, STATUS_TEXT[point.status] + (" !" if point.notes and point.status == "open" else ""),
                    x + 16, base, size, color)
        hits.append((y, y + row_h, index))
    if len(points) > visible:
        put(img, f"rows {first + 1} to {first + visible} of {len(points)}", x0, top + visible * row_h + 15, 12, MUTED)
    return hits


class View:
    """Step 2 in the window of the app: its size, the keys and the mouse."""

    def __init__(self, window: str, size: tuple[int, int]) -> None:
        self.window, (self.width, total) = window, size
        self.height = total - STEPS_H                       # the page below the bar with the two steps
        self.note = ""                                      # text at the right end of that bar
        legend = legend_band(self.width, LEGEND_REVIEW)
        room = self.height - HEADER_H - CAPTION_H - INFO_H - legend.shape[0]
        zoom = int(np.clip(room // (2 * VIEW_HALF_PX), 2, 6))
        while zoom > 2 and 2 * VIEW_HALF_PX * zoom * (1 + 9 / 16) + 3 * PAD > self.width:
            zoom -= 1
        self.zoom = zoom
        self.large = 2 * VIEW_HALF_PX * zoom                # side of the large image
        self.small = int(round(self.large * 9 / 16))        # room for the whole landing camera image
        self.images = self.small + self.large + 3 * PAD     # width of the part with the two images
        self.split = int(np.clip(self.width * 0.42, 480, 900))   # width of the checklist
        self.click = None                                   # last click on the page: (x, y)
        self.to_step1 = False                               # step 1 was clicked in the bar at the top
        self.hits = []                                      # rows of the table: (upper edge, lower edge, index)
        self.buttons = {}                                   # buttons on the page: key that they stand for -> box
        cv2.setMouseCallback(window, self._mouse)

    def _mouse(self, event, x, y, flags, _) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if y < STEPS_H:                                     # step 1 or the button Back in the bar
            self.to_step1 = step_spans()[0][0] <= x < step_spans()[0][1] \
                or button_span(self.width, BACK_BUTTON)[0] <= x
        else:
            self.click = (x, y - STEPS_H)

    def show(self, page: np.ndarray) -> None:
        cv2.imshow(self.window, np.vstack([steps_bar(self.width, 2, True, True, self.note, BACK_BUTTON), page]))

    def key(self, wait_ms: int = 30, working: bool = False) -> int:
        """Key that was pressed (lower case), 255 for none. Tab and a click on step 1 leave the page."""
        key = cv2.waitKey(wait_ms) & 0xFF
        if cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
            raise Leave("quit")
        if working:                                         # not while something is running
            self.to_step1 = False
        elif key == 9 or self.to_step1:
            raise Leave("mark")
        return key + 32 if ord("A") <= key <= ord("Z") else key

    def working(self, page: np.ndarray) -> None:
        """Show something that is running; Esc stops it."""
        self.show(page)
        if self.key(1, working=True) == 27:
            raise Cancelled()

    def button(self, img: np.ndarray, label: str, key: int, x0: int, y: int, primary: bool = True) -> int:
        """Draw a button that starts at x0 and stands for a key; returns its right end."""
        x1 = x0 + text_width(label, 14, 700) + 32
        rounded(img, x0, y, x1, y + 30, C_START if primary else TRACK, 7)
        put(img, label, (x0 + x1) // 2, y + 20, 14, BG if primary else TEXT, 700, "center")
        self.buttons[key] = (x0, y, x1, y + 30)
        return x1

    def clicked_button(self) -> int | None:
        """The key of the button that was clicked, None if the last click was somewhere else (it is kept then)."""
        if self.click is None:
            return None
        x, y = self.click
        key = next((k for k, (x0, y0, x1, y1) in self.buttons.items() if x0 <= x < x1 and y0 <= y < y1), None)
        if key is not None:
            self.click = None
        return key


def checklist_image(view: View, steps: list[Step], points: list[Point], saved: set[int], status: str,
                    status_color, legend, start: str = "") -> np.ndarray:
    """The page of step 2: the checklist on the left, all throws on the right, below one line that says what to do.

    start: label of a button at the end of that line that stands for the key Enter.
    """
    img = np.full((view.height, view.width, 3), BG, np.uint8)
    view.buttons = {}
    put(img, "CHECKLIST", PAD, 30, 11, MUTED, 700)
    y = 78
    colors = {"waiting": MUTED, "running": C_RELEASE, "done": C_START, "problem": C_ERROR}
    for number, step in enumerate(steps, 1):
        color = colors[step.state]
        centre = (PAD + 15, y - 7)
        if step.state == "waiting":
            cv2.circle(img, centre, 14, color, 2, cv2.LINE_AA)
            put(img, str(number), centre[0], y - 1, 14, color, 700, "center")
        else:
            cv2.circle(img, centre, 14, color, -1, cv2.LINE_AA)
            if step.state == "done":                        # a tick
                cv2.polylines(img, [np.array([(centre[0] - 7, centre[1]), (centre[0] - 2, centre[1] + 5),
                                              (centre[0] + 7, centre[1] - 5)], np.int32)], False, BG, 3, cv2.LINE_AA)
            else:
                put(img, "!" if step.state == "problem" else str(number), centre[0], y - 1, 14, BG, 700, "center")
        x = PAD + 46
        put(img, step.title, x, y, 18, TEXT, 600)
        y += 10
        rows = [(part, line.startswith(("PROBLEM", "ERROR", "NOTE")))
                for line in step.lines for part in wrapped(line, 14, view.split - x - PAD)]
        for part, problem in rows[:9]:
            y += 22
            put(img, part, x, y, 14, C_NOTE if problem else SOFT)
        if len(rows) > 9:
            y += 22
            put(img, "... more in the terminal window", x, y, 14, MUTED)
        if step.progress is not None:
            y += 14
            bar(img, x, y, view.split - PAD - 60, step.progress, color)
            put(img, f"{100 * step.progress:.0f} %", view.split - PAD, y + 9, 13, SOFT, align="right")
        y += 40
    bottom = legend_band(view.width, legend)
    y0 = view.height - bottom.shape[0] - 40
    cv2.line(img, (view.split, 16), (view.split, y0 - 12), EDGE, 1)
    view.hits = []
    throws_table(img, view.split + 2 * PAD, 20, view.width - PAD, y0 - 12, points, saved)
    rounded(img, PAD, y0 - 5, view.width - PAD, y0 + 35, PANEL, 6)
    x = view.button(img, start, 13, PAD + 5, y0) + 4 if start else PAD
    cv2.circle(img, (x + 16, y0 + 16), 4, status_color, -1, cv2.LINE_AA)
    put(img, clipped(status, 14, view.width - PAD - x - 40), x + 30, y0 + 21, 14, status_color)
    img[view.height - bottom.shape[0]:] = bottom
    return img


# --------------------------------------------------------------------------- frames and checks
@lru_cache(maxsize=4)
def image_bytes(quality: int) -> dict:
    """Mean size of one image by (camera, format); measured once on a few frames of the recording."""
    return extract.image_sizes(load_throws(), quality, report=False)[0]


def frames_plan(todo: list[Throw], ext: str, quality: int) -> list[str]:
    """What saving the frames of these throws needs: lines for the window."""
    per_image = image_bytes(quality)
    count = sum(t.frames for t in todo)
    size = {e: count * (per_image[1, e] + per_image[2, e]) for e in extract.IMAGE_EXTENSIONS}
    FRAMES.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(FRAMES).free
    other = "jpg" if ext == "png" else "png"
    kind = {"png": "PNG, lossless", "jpg": f"JPG, quality {quality}"}
    lines = [f"{many(len(todo), 'throw')} to save: {2 * count} images, about {size[ext] / 1e9:.1f} GB ({kind[ext]}), "
             f"{free / 1e9:.0f} GB free on the disk",
             f"as {kind[other].split(',')[0]} it would be about {size[other] / 1e9:.1f} GB "
             f"(start the app with --ext {other} for that)"]
    if size[ext] > 0.95 * free:
        lines.append("PROBLEM: not enough room on the disk")
    return lines


def save_frames(todo: list[Throw], ext: str, quality: int, progress) -> int:
    """Export the frames of these throws. progress(share, text) is called now and then. Returns the problems."""
    extract.checked(todo)
    jobs, rows, fps = extract.plan(todo)
    removed = extract.remove_old_images(todo)
    if removed:
        print(f"removed {removed} images of an earlier export of these throws")
    total = sum(max(wanted) + 1 for wanted in jobs.values())        # frames that have to be decoded
    before, problems = 0, 0
    with ThreadPoolExecutor() as pool:
        for video, wanted in jobs.items():
            problems += extract.export(
                video, wanted, fps[video], ext, quality, pool,
                lambda index, last, video=video, before=before:
                progress((before + index) / total, f"{video}: frame {index} of {last}"))
            before += max(wanted) + 1
    extract.write_frame_times(rows, {t.trajectory for t in todo})
    return problems


def quiet(function, *args):
    """Run a function that prints its report; return (result, printed lines). The report also goes to the terminal."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        result = function(*args)
    text = buffer.getvalue()
    print(text, end="")
    return result, [line.strip() for line in text.replace("\r", "\n").split("\n") if line.strip()]


def frame_check(throws: list[Throw]) -> tuple[bool, list[str]]:
    """The exported frames against names, counts, frame_times.csv and the raw videos: (fine, lines for the window)."""
    ok, printed = quiet(extract.verify, throws)
    if ok:
        return True, [line for line in printed if line.startswith(("spot check", "ok:"))]
    start = printed.index("PROBLEMS:") + 1 if "PROBLEMS:" in printed else 0
    return False, [f"PROBLEM frames: {line}" for line in printed[start:]]


def table_lines() -> tuple[bool, list[str]]:
    """data/throws.csv against data/landing_positions.csv."""
    problems = check_against_landing()
    if problems:
        return False, [f"PROBLEM {p}" for p in problems]
    return True, [f"{THROWS.name} and {LANDING_POSITIONS.name}: same throws, no gaps, no duplicates"]


def checklist(throws: list[Throw], todo: list[Throw], points: list[Point], checked, ext: str, quality: int,
              whole: bool, export_failed: bool = False) -> list[Step]:
    """The four parts of step 2 with what is done and what is missing.

    checked: result of the last check of these frames, (fine, lines) or None.
    whole: all throws of throws.csv are shown (then the two tables are compared as well).
    export_failed: the last export in this session was not complete.
    """
    count = len(throws)
    frames = Step(PARTS[0], "problem" if todo and export_failed else "waiting" if todo else "done",
                  [f"{count - len(todo)} of {count} throws are on the disk completely"
                   + ("" if todo else f", frame times in {rel(FRAME_TIMES)}")])
    if todo:
        frames.lines += frames_plan(todo, ext, quality)
        if export_failed:
            frames.lines.append("PROBLEM: the last export was not complete, see the terminal window")

    missing = sum(p.status == "to measure" for p in points)
    without = [p.throw.trajectory for p in points if p.status in ("open", "failed") and p.x_cm is None]
    measure = Step(PARTS[1], "waiting" if missing else "problem" if without else "done",
                   [f"{count - missing} of {count} throws measured"
                    + (f", {missing} to measure (about 1.5 s each)" if missing
                       else f", details in {rel(LANDING_MEASUREMENTS)}")])
    if without:
        measure.lines.append("NOTE no landing point found for throw " + ", ".join(f"{t:03d}" for t in without[:12])
                             + ": set it by hand when the landing points are shown")

    if todo:
        check = Step(PARTS[2], lines=["image counts and names, frame_times.csv, some images against the raw videos: "
                                      "when the frames of all throws are saved"])
    elif checked is None:
        check = Step(PARTS[2], lines=["image counts and names, frame_times.csv, some images against the raw videos: "
                                      "not checked since the app was started"])
    else:
        check = Step(PARTS[2], "done" if checked[0] else "problem", list(checked[1]))

    counts = {s: sum(p.status == s for p in points) for s in STATUS_COLOR}
    undecided = sum(counts[s] for s in UNDECIDED)
    confirm = Step(PARTS[3], lines=[f"{counts['confirmed']} of {count} landing points confirmed and written to "
                                    f"{rel(LANDING_POSITIONS)}"])
    if undecided:
        confirm.lines.append(f"{many(undecided, 'landing point')} not decided yet: each one is shown, only what "
                             "you accept is written")
        noted = [p for p in points if p.status == "open" and p.notes]
        if noted:
            confirm.lines.append("NOTE look closely at throw " + ", ".join(
                f"{p.throw.trajectory:03d}" for p in noted[:12]) + (" ..." if len(noted) > 12 else ""))
    if counts["rejected"]:
        confirm.lines.append("NOTE rejected, so without a landing point: throw " + ", ".join(
            f"{p.throw.trajectory:03d}" for p in points if p.status == "rejected"))
    fine = True
    if not undecided and whole:
        fine, lines = table_lines()
        confirm.lines += lines
    confirm.state = "waiting" if undecided else "done" if fine and not counts["rejected"] else "problem"
    return [frames, measure, check, confirm]


# --------------------------------------------------------------------------- one landing point
def overview_scale(view: View, landing) -> float:
    """Image pixels of the landing camera per window pixel of the small image."""
    height, width = next(iter(landing.frames.values())).shape[:2]
    return max(width / view.small, height / view.large)


def review_image(view: View, points: list[Point], saved: set[int], index: int, landing, frame: int | None,
                 centre, message: str, loading: bool = False) -> np.ndarray:
    """One landing point: the whole image, the surroundings of the point enlarged, the numbers; beside it all throws."""
    img = np.full((view.height, view.width, 3), BG, np.uint8)
    view.buttons = {}
    point = points[index]
    table = view.width - view.images >= 300                 # room for the table of the throws
    right = view.images if table else view.width
    x = pill(img, f"THROW {point.throw.trajectory:03d}", PAD, 16, TEXT, 15)
    x = put(img, f"landing point {index + 1} of {len(points)}", x + 16, 38, 14, MUTED)
    pill(img, STATUS_TEXT[point.status].upper(), x + 16, 17, STATUS_COLOR[point.status])
    shown = landing is not None and landing.found
    value = f"x {landing.x_cm:+.1f} cm    y {landing.y_cm:+.1f} cm" if shown else "" if loading else "no landing point"
    put(img, value, right - PAD, 42, 24, TEXT if shown else C_NOTE, 700, "right")

    top = HEADER_H + CAPTION_H
    x_view = 2 * PAD + view.small
    room = right - 2 * PAD
    if loading:
        put(img, "reading the landing camera ...", PAD, top + 40, 16, SOFT)
    elif landing is None:
        put(img, clipped("The landing camera image cannot be read or the chessboard is not found for this throw.",
                         16, room), PAD, top + 40, 16, C_ERROR)
        put(img, "Check the end of the throw in step 1 (Tab), or reject the point (X).", PAD, top + 68, 14, SOFT)
    else:
        contact = f"contact at frame {landing.frame:.2f}" if landing.found else "no contact found"
        put(img, clipped(f"landing camera   frame {frame}   ({contact})", 13, view.small), PAD, top - 8, 13, MUTED)
        x = put(img, f"enlarged {view.zoom} x      ", x_view, top - 8, 13, MUTED)
        for color, text in ((C_START, "ball at the contact"), (C_RELEASE, "ball centres before"),
                            (landing_position.BLUE, "and after the contact")):
            if x + 15 + text_width(text, 13) <= x_view + view.large:
                cv2.circle(img, (x + 5, top - 13), 4, color, -1, cv2.LINE_AA)
                x = put(img, text + "     ", x + 15, top - 8, 13, MUTED)
        scale = overview_scale(view, landing)
        whole = landing_position.draw_overview(landing, frame, int(landing.frames[frame].shape[0] / scale))
        whole = whole[:view.large, :view.small]
        img[top:top + whole.shape[0], PAD:PAD + whole.shape[1]] = whole
        img[top:top + view.large, x_view:x_view + view.large] = landing_position.draw_view(
            landing, frame, VIEW_HALF_PX, view.zoom, centre)
        x0, y0 = landing_position.view_corner(landing, VIEW_HALF_PX, centre)      # frame of the large image
        cv2.rectangle(img, (PAD + int(x0 / scale), top + int(y0 / scale)),
                      (PAD + int((x0 + 2 * VIEW_HALF_PX) / scale), top + int((y0 + 2 * VIEW_HALF_PX) / scale)),
                      TEXT, 1, cv2.LINE_AA)

    y = top + view.large + 24
    if not loading:                                         # the two decisions as buttons, below the large image
        x = view.button(img, "Accept  (Enter)", 13, x_view, y + 40, primary=landing is not None and landing.found)
        view.button(img, "Reject  (X)", ord("x"), x + 10, y + 40, primary=False)
    if message:
        put(img, clipped(message, 14, room), PAD, y, 14, C_ERROR)
    elif loading:
        pass
    elif landing is not None and landing.found:
        sound = "no impact sound" if landing.sound_frame_cam1 is None \
            else f"impact sound at cam1 frame {landing.sound_frame_cam1:.2f}"
        how = {"kink": "moment of the contact from the kink of the ball path",
               "sound": "moment of the contact from the impact sound", "click": "set by hand"}[landing.method]
        put(img, clipped(f"{how}:  cam1 frame {landing.frame_cam1:.2f}   |   {sound}   |   marked end "
                         f"{landing.end_frame_cam1}   |   ball centre moved {landing.height_correction_cm:.2f} cm "
                         "for its height", 14, room), PAD, y, 14, SOFT)
    notes = [] if loading else landing.notes() if landing is not None else point.notes
    if notes:
        put(img, clipped("Look closely:  " + ";  ".join(notes), 14, room), PAD, y + 24, 14, C_NOTE)
    elif landing is not None and not loading:
        put(img, clipped("Nothing special. Accept the point with Enter if the cross sits in the middle of the ball "
                         "at the first contact.", 14, room), PAD, y + 24, 14, C_START)
    legend = legend_band(view.width, LEGEND_REVIEW)
    view.hits = []
    if table:
        cv2.line(img, (view.images, 16), (view.images, view.height - legend.shape[0] - 12), EDGE, 1)
        view.hits = throws_table(img, view.images + 2 * PAD, 20, view.width - PAD,
                                 view.height - legend.shape[0] - 12, points, saved, index)
    img[view.height - legend.shape[0]:] = legend
    return img


def review(view: View, points: list[Point], saved: set[int], measurer: Measurer, look: bool = False) -> None:
    """Show the landing points one after the other and store every decision. Esc ends it (Cancelled).

    look: start at the first throw and go through all of them, not only through those that are not decided.
    """
    waiting = [n for n, p in enumerate(points) if p.status in UNDECIDED]
    index = 0 if look or not waiting else waiting[0]
    loaded, measured, shown, frame, centre, message, drawn = None, None, None, None, None, "", None

    def following(after: int) -> int | None:
        """The next throw after `after` that is not decided yet; with `look` simply the next throw."""
        order = list(range(after + 1, len(points))) + list(range(0, after))
        target = next((n for n in order if points[n].status in UNDECIDED), None)
        return after + 1 if target is None and look and after + 1 < len(points) else target

    while True:
        point = points[index]
        if loaded != index:                                 # measure this throw (again): the images are needed
            view.show(review_image(view, points, saved, index, None, None, None, "", loading=True))
            view.key(1, working=True)
            measured = measurer.measure(point.throw)
            if point.status == "to measure":                # not measured before: store it as open
                landing_position.store(point.throw.trajectory, measured, "open")
                points[index] = point = point_of(point.throw, measured)
            shown, centre, message, loaded = measured, None, "", index
            if measured is not None and point.click is not None and point.click[0] in measured.frames:
                shown = landing_position.clicked(measured, *point.click)      # the centre that was set by hand
            frame = shown.nearest_frame if shown is not None else None
            view.click, drawn = None, None
        state = (index, frame, id(shown), centre, message, point.status)
        if state != drawn:                                  # draw only if something changed
            view.show(review_image(view, points, saved, index, shown, frame, centre, message))
            drawn = state
        key = view.key()
        if key == 27:
            raise Cancelled()
        key = view.clicked_button() or key
        if view.click is not None:
            x, y = view.click
            view.click = None
            top, x_view = HEADER_H + CAPTION_H, 2 * PAD + view.small
            row = next((n for y0, y1, n in view.hits if y0 <= y < y1 and x > view.images), None)
            if row is not None:                             # table: go to this throw
                index = row
            elif shown is not None and top <= y < top + view.large and x_view <= x < x_view + view.large:
                x0, y0 = landing_position.view_corner(shown, VIEW_HALF_PX, centre)       # large image: ball centre
                if centre is None:
                    centre = (shown.u, shown.v)             # keep the part of the image that is shown
                shown = landing_position.clicked(shown, frame, x0 + (x - x_view) / view.zoom - 0.5,
                                                 y0 + (y - top) / view.zoom - 0.5)
                message = ""
            elif shown is not None and top <= y < top + view.large and PAD <= x < PAD + view.small:
                scale = overview_scale(view, shown)         # small image: look there
                centre = ((x - PAD) * scale, (y - top) * scale)
        if key == 255:
            continue
        message = ""
        if key in (ord("a"), ord("d")) and shown is not None:
            frames = sorted(shown.frames)
            frame = frames[int(np.clip(frames.index(frame) + (1 if key == ord("d") else -1), 0, len(frames) - 1))]
        elif key == ord("r"):
            shown, centre = measured, None
            frame = measured.nearest_frame if measured is not None else None
        elif key in (ord("n"), ord("b")):
            index = (index + (1 if key == ord("n") else -1)) % len(points)
        elif key in (13, 10, ord("x")):
            accept = key != ord("x")
            if accept and (shown is None or not shown.found):
                message = "there is no landing point to accept: click on the centre of the ball, or reject with X"
                continue
            status = "confirmed" if accept else "rejected"
            if shown is not None:
                landing_position.store(point.throw.trajectory, shown, status)
                landing_position.save_check_image(shown, landing_point_image(point.throw.trajectory),
                                                  f"traj {point.throw.trajectory:03d}  {status}")
                points[index] = point_of(point.throw, shown, status)
            else:
                landing_position.store(point.throw.trajectory, None, "open")
                points[index] = Point(point.throw, "rejected", notes=point.notes)
            print(f"traj {point.throw.trajectory:03d}: {status}  {points[index].text}")
            target = following(index)
            if target is None:
                return
            index = target


# --------------------------------------------------------------------------- the page
def page(window: str, size: tuple[int, int], only: list[int] | None = None, ext: str = "png",
         quality: int = 95) -> str:
    """Show step 2 in the window of the app until it is left. Returns "mark" (back to step 1) or "quit".

    window, size: name of the open window and (width, height) of its image.
    only: show only these trajectories. ext, quality: image format of the frames.
    """
    view = View(window, size)
    measurer = Measurer()
    unmeasurable: dict[int, Point] = {}     # throws without usable landing camera images (no table row says so)
    export_failed, report = False, False
    steps, points, saved = [Step(title) for title in PARTS], [], set()
    try:
        while True:
            view.show(checklist_image(view, steps, points, saved, "looking at what is on the disk ...", SOFT,
                                      LEGEND_WORKING))
            view.key(1, working=True)
            throws, todo, points = survey(only)
            for n, point in enumerate(points):
                kept = unmeasurable.get(point.throw.trajectory)
                if point.status == "to measure" and kept is not None and kept.throw.end == point.throw.end:
                    points[n] = kept
            saved = {t.trajectory for t in throws} - {t.trajectory for t in todo}
            signature = tuple((t.trajectory, t.video_cam1, t.start, t.end) for t in throws)
            if throws:
                steps = checklist(throws, todo, points, None if todo else _checked.get(signature), ext, quality,
                                  not only, export_failed)
            else:
                steps = [Step(title) for title in PARTS]
            undecided = sum(p.status in UNDECIDED for p in points)
            view.note = f"{many(len(throws), 'throw')}   |   {len(saved)} with frames   |   " \
                        f"{sum(p.status == 'confirmed' for p in points)} landing points confirmed"
            if report:
                print("\n".join(f"{step.title}: {step.state}\n  " + "\n  ".join(step.lines) for step in steps))
            report = False

            def draw(status: str, color=SOFT, legend=LEGEND_WORKING) -> np.ndarray:
                return checklist_image(view, steps, points, saved, status, color, legend)

            # ---- say what there is to do and wait for a key
            start = ""
            if not throws:
                text, color = f"{rel(THROWS)} has no throws: mark them in step 1 (Back at the top right).", C_NOTE
            elif todo or undecided:
                parts = ([f"save the frames of {many(len(todo), 'throw')}"] if todo else []) \
                    + ([f"measure and confirm {many(undecided, 'landing point')}"] if undecided else [])
                text, color, start = "Click Start (or press Enter) to " + ", then ".join(parts) \
                                     + ". Nothing is written before that.", C_START, "Start  >"
            elif all(step.state == "done" for step in steps):
                text, color = "Everything is saved, checked and confirmed.", C_START
            elif steps[2].state == "waiting":
                text, color, start = "Frames and landing points are complete. Click Check (or press Enter) to " \
                                     "check the frames against the raw videos.", C_START, "Check  >"
            else:
                text, color = "Nothing is left to do here, but look at the notes above.", C_NOTE
            view.click = None
            view.show(checklist_image(view, steps, points, saved, text, color, LEGEND_IDLE, start))
            action = None
            while action is None:
                key = view.key()
                if key == 27:
                    return "quit"
                key = view.clicked_button() or key
                view.click = None
                if throws:
                    action = {13: "all", 10: "all", ord("l"): "landing", ord("v"): "look"}.get(key)
            report = True

            try:
                # ---- 1 frames
                if action == "all" and todo:
                    steps[0].state, steps[0].progress = "running", 0.0
                    drawn = [0.0]

                    def progress(share: float, text: str) -> None:
                        if time.perf_counter() - drawn[0] < 0.2:    # drawing must not slow the export down
                            return
                        drawn[0] = time.perf_counter()
                        steps[0].progress = share
                        view.working(draw(f"saving the frames:  {text}", C_RELEASE))

                    problems = save_frames(todo, ext, quality, progress)
                    left = incomplete(throws)
                    export_failed = bool(problems or left)
                    saved = {t.trajectory for t in throws} - {t.trajectory for t in left}
                    steps[0].progress = None
                    steps[0].state = "problem" if export_failed else "done"
                    steps[0].lines = [f"{len(saved)} of {len(throws)} throws are on the disk completely "
                                      f"({len(todo) - len(left)} saved now), frame times in {rel(FRAME_TIMES)}"]
                    if export_failed:
                        steps[0].lines.append("PROBLEM: the export is not complete, see the terminal window")
                    todo = left

                # ---- 2 landing points
                missing = [n for n, p in enumerate(points) if p.status == "to measure"]
                if missing:
                    steps[1].state = "running"
                    for done, number in enumerate(missing):
                        throw = throws[number]
                        steps[1].progress = done / len(missing)
                        view.working(draw(f"measuring the landing point of throw {throw.trajectory:03d} ...",
                                          C_RELEASE))
                        landing = measurer.measure(throw)
                        landing_position.store(throw.trajectory, landing, "open")
                        if landing is not None:
                            landing_position.save_check_image(landing, landing_point_image(throw.trajectory),
                                                              f"traj {throw.trajectory:03d}")
                            landing.frames = {}
                        points[number] = point_of(throw, landing)
                        print(f"traj {throw.trajectory:03d}: {landing_position.describe(landing)}"
                              + "".join(f"\n  NOTE {note}" for note in points[number].notes))
                    found = sum(p.x_cm is not None for p in points)
                    steps[1].progress = None
                    steps[1].state = "done" if found == len(points) else "problem"
                    steps[1].lines = [f"{found} of {len(points)} landing points found, "
                                      f"details in {rel(LANDING_MEASUREMENTS)}"]

                # ---- 3 check the frames when all of them are there (again only if nothing else is left to do)
                waiting = any(p.status in UNDECIDED for p in points)
                if action == "all" and not todo and (signature not in _checked or not waiting):
                    steps[2].state = "running"
                    view.working(draw("checking the frames against the raw videos ...", C_RELEASE))
                    _checked.clear()
                    _checked[signature] = frame_check(throws)
                    steps[2].state = "done" if _checked[signature][0] else "problem"
                    steps[2].lines = list(_checked[signature][1])

                # ---- 4 every landing point; a problem with the frames is shown first
                if action == "look":
                    review(view, points, saved, measurer, look=True)
                elif "problem" not in (steps[0].state, steps[2].state) and waiting:
                    review(view, points, saved, measurer)
            except Cancelled:
                pass                                        # back to the checklist: it shows where things stand
            unmeasurable.update({p.throw.trajectory: p for p in points
                                 if not p.method and p.status in ("failed", "rejected")})
    except Leave as leave:
        return leave.target


def main() -> None:
    from src.task2_data_acquisition import task2c_mark_throws
    print(__doc__[__doc__.index("Keys    :"):].rstrip())
    task2c_mark_throws.main(start_step=2)


if __name__ == "__main__":
    main()

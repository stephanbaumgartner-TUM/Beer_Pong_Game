"""Finish the data set after the throws are marked: save the frames, measure the landing points, check, confirm.

Purpose : Tasks 2b, 2c and 2d in one run, after all throws are in data/throws.csv:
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
          A second run only does what is still missing: throws whose frames are complete are not
          exported again, landing points that are decided are not asked again (unless the end of
          the throw was changed).
Input   : data/throws.csv, results/task2/sync_offsets.csv and sound_events.csv, data/videos_raw/
Output  : data/frames/trajNNN/camK/trajNNN_camK_frameFFFF.png, data/frame_times.csv,
          data/landing_positions.csv (trajectory, x_cm, y_cm),
          results/task2/landing_measurements.csv, data/landing_check/trajNNN/trajNNN_landing_point.png
Run     : python -m src.task2_data_acquisition.task2c_finish [--traj 3 4] [--ext jpg] [--quality 95]
          (from project_beer_pong/, in your own terminal: the script opens a window;
           the key f in task2c_mark_throws starts the same)
Needs   : opencv-python (the full build), numpy, scipy, ffprobe on PATH.

Keys    : Enter   start / accept the landing point that is shown
          l       start without saving the frames (landing points only)
          x       reject the landing point      a / d   previous / next frame
          r       back to the measured point    b / n   previous / next throw (no decision)
          Esc     to the summary, there: close
Mouse   : click into the large image: the ball centre is there (in the frame that is shown)
          click into the small image: show this part of the image large
"""
from __future__ import annotations

import argparse
import contextlib
import io
import shutil
import time
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.common.paths import (FRAME_TIMES, FRAMES, LANDING_CAMERA, LANDING_MEASUREMENTS, LANDING_POSITIONS,
                              PROJECT_ROOT, THROWS, landing_point_image)
from src.task2_data_acquisition import task2b_landing_position as landing_position
from src.task2_data_acquisition import task2c_extract_frames as extract
from src.task2_data_acquisition.task2a_sync_by_clap import load_sound_events, sync_maps_for
from src.task2_data_acquisition.task2c_mark_throws import (BG, C_END, C_ERROR, C_NOTE, C_RELEASE, C_START, EDGE,
                                                           MUTED, PAD, PANEL, SOFT, TEXT, TRACK, legend_image, put,
                                                           rounded, screen_size, text_width)
from src.task2_data_acquisition.task2c_ranges import Throw, check_against_landing, load_throws

WINDOW = "Beer Pong - finish the data set"
VIEW_HALF_PX = 90             # the large image shows 180 x 180 pixels of the landing camera
HEADER_H, CAPTION_H, INFO_H = 60, 26, 62
STATUS_COLOR = {"open": C_NOTE, "confirmed": C_START, "rejected": C_END, "failed": C_ERROR}

LEGEND_START = (
    ("START", ((("Enter",), "save the frames, then the landing points"), (("L",), "landing points only"))),
    ("CLOSE", ((("Esc",), "close without doing anything"),)),
)
LEGEND_REVIEW = (
    ("DECIDE", ((("Enter",), "accept this landing point"), (("X",), "reject it"))),
    ("LOOK", ((("A", "D"), "previous / next frame"), (("R",), "back to the measured point"))),
    ("BY HAND", ((("Click",), "large image: the ball centre is there"),
                 (("Click",), "small image: show this part large"))),
    ("THROW", ((("B", "N"), "previous / next throw"), (("Esc",), "to the summary"))),
)
LEGEND_SUMMARY = (
    ("NEXT", ((("V",), "look at the landing points again"), (("Esc", "Enter"), "close"))),
)


class Cancelled(Exception):
    """The window was closed or Esc was pressed while a step was running."""


def rel(path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


# --------------------------------------------------------------------------- state
@dataclass
class Step:
    title: str
    state: str = "waiting"           # waiting, running, done, problem, skipped
    lines: list[str] = field(default_factory=list)
    progress: float | None = None


@dataclass
class Point:
    """The landing point of one throw as far as it is known."""
    throw: Throw
    status: str                      # open, confirmed, rejected, failed (image not readable, sheet not found)
    x_cm: float | None = None
    y_cm: float | None = None
    method: str = ""
    notes: list[str] = field(default_factory=list)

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


def known_point(throw: Throw, measurements: dict, positions: dict) -> Point | None:
    """The stored decision for a throw, None if its landing point has to be measured (again)."""
    row = measurements.get(throw.trajectory)
    position = positions.get(throw.trajectory)
    if row is None:
        if position is None:
            return None
        return Point(throw, "confirmed", position[0], position[1], "entered by hand",
                     [f"value of {LANDING_POSITIONS.name} that was not measured here"])
    if int(row["end_frame_cam1"]) != throw.end:
        return None                                         # the end of the throw was marked anew
    if row["status"] == "confirmed" and position is not None:
        return Point(throw, "confirmed", position[0], position[1], row["method"])
    if row["status"] == "rejected":
        value = (float(row["x_cm"]), float(row["y_cm"])) if row["x_cm"] else (None, None)
        return Point(throw, "rejected", value[0], value[1], row["method"])
    return None


def point_of(throw: Throw, landing, status: str = "open") -> Point:
    if landing is None:
        return Point(throw, "failed", notes=[landing_position.describe(None)])
    if not landing.found:
        return Point(throw, status, method="none", notes=landing.notes())
    return Point(throw, status, round(landing.x_cm, 1), round(landing.y_cm, 1), landing.method, landing.notes())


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


def bar(img: np.ndarray, x0: int, y: int, x1: int, share: float, color) -> None:
    rounded(img, x0, y, x1, y + 8, TRACK, 4)
    if share > 0:
        rounded(img, x0, y, x0 + max(8, int(round((x1 - x0) * min(share, 1.0)))), y + 8, color, 4)


@lru_cache(maxsize=16)
def legend_band(width: int, legend: tuple) -> np.ndarray:
    return legend_image(width, legend)


def steps_image(size: tuple[int, int], subtitle: str, steps: list[Step], status: str, status_color,
                legend) -> np.ndarray:
    """The four steps with their state, below them one line that says what to do."""
    width, height = size
    img = np.full((height, width, 3), BG, np.uint8)
    put(img, "FINISH THE DATA SET", PAD, 40, 22, TEXT, 700)
    put(img, subtitle, width - PAD, 40, 14, MUTED, align="right")
    cv2.line(img, (PAD, HEADER_H), (width - PAD, HEADER_H), EDGE, 1)
    y = HEADER_H + 44
    colors = {"waiting": MUTED, "running": C_RELEASE, "done": C_START, "problem": C_ERROR, "skipped": MUTED}
    for number, step in enumerate(steps, 1):
        color = colors[step.state]
        centre = (PAD + 20, y - 7)
        if step.state == "waiting" or step.state == "skipped":
            cv2.circle(img, centre, 15, color, 2, cv2.LINE_AA)
            put(img, str(number), centre[0], y - 1, 15, color, 700, "center")
        else:
            cv2.circle(img, centre, 15, color, -1, cv2.LINE_AA)
            if step.state == "done":                        # a tick
                cv2.polylines(img, [np.array([(centre[0] - 7, centre[1]), (centre[0] - 2, centre[1] + 5),
                                              (centre[0] + 7, centre[1] - 5)], np.int32)], False, BG, 3, cv2.LINE_AA)
            else:
                put(img, "!" if step.state == "problem" else str(number), centre[0], y - 1, 15, BG, 700, "center")
        x = PAD + 52
        put(img, step.title, x, y, 18, TEXT if step.state != "skipped" else MUTED, 600)
        if step.state == "skipped":
            put(img, "left out", x + text_width(step.title, 18, 600) + 14, y, 14, MUTED)
        y += 12
        for line in step.lines[:5]:
            y += 22
            problem = line.startswith(("PROBLEM", "ERROR", "NOTE"))
            put(img, clipped(line, 14, width - x - PAD), x, y, 14, C_NOTE if problem else SOFT)
        if len(step.lines) > 5:
            y += 22
            put(img, f"... and {len(step.lines) - 5} more lines in the terminal window", x, y, 14, MUTED)
        if step.progress is not None:
            y += 14
            bar(img, x, y, width - PAD - 60, step.progress, color)
            put(img, f"{100 * step.progress:.0f} %", width - PAD, y + 9, 13, SOFT, align="right")
        y += 40
    bottom = legend_band(width, legend)
    y0 = height - bottom.shape[0] - 40
    rounded(img, PAD, y0, width - PAD, y0 + 32, PANEL, 6)
    cv2.circle(img, (PAD + 16, y0 + 16), 4, status_color, -1, cv2.LINE_AA)
    put(img, clipped(status, 14, width - 2 * PAD - 40), PAD + 30, y0 + 21, 14, status_color)
    img[height - bottom.shape[0]:] = bottom
    return img


class Screen:
    """The window: one size for all views, 1 image pixel = 1 screen pixel."""

    def __init__(self) -> None:
        screen = screen_size()
        zoom = int(np.clip(((screen[1] if screen else 1000) - 330) // (2 * VIEW_HALF_PX), 2, 5))
        self.zoom = zoom
        self.view = 2 * VIEW_HALF_PX * zoom                 # side of the large image
        self.small = int(round(self.view * 9 / 16))         # width of the whole landing camera image
        self.width = self.small + self.view + 3 * PAD
        self.review_legend = legend_band(self.width, LEGEND_REVIEW)
        self.height = HEADER_H + CAPTION_H + self.view + INFO_H + self.review_legend.shape[0]
        self.click = None                                   # last click: (x, y) in the window
        self.opened = False

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def show(self, img: np.ndarray) -> None:
        if not self.opened:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
            cv2.imshow(WINDOW, img)
            cv2.resizeWindow(WINDOW, img.shape[1], img.shape[0])
            screen = screen_size()
            cv2.moveWindow(WINDOW, max(0, (screen[0] - img.shape[1]) // 2) if screen else 0, 0)
            cv2.setMouseCallback(WINDOW, self._mouse)
            self.opened = True
        else:
            cv2.imshow(WINDOW, img)

    def _mouse(self, event, x, y, flags, _) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click = (x, y)

    def key(self, wait_ms: int = 30) -> int:
        """Key that was pressed (lower case), 255 for none, 27 also if the window was closed."""
        key = cv2.waitKey(wait_ms) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return 27
        return key + 32 if ord("A") <= key <= ord("Z") else key

    def working(self, img: np.ndarray) -> None:
        """Show a step that is running; Esc or closing the window stops it."""
        self.show(img)
        if self.key(1) == 27:
            raise Cancelled()


# --------------------------------------------------------------------------- steps 1 to 3
def incomplete(throws: list[Throw]) -> list[Throw]:
    """Throws whose frames or frame_times.csv rows are not complete on the disk."""
    times = extract.load_frame_times()
    return [t for t in throws if extract.throw_problems(t, times)[0]]


def frames_plan(todo: list[Throw], ext: str, quality: int) -> list[str]:
    """What saving the frames of these throws needs: lines for the window."""
    per_image, _ = extract.image_sizes(todo, quality, report=False)
    count = sum(t.frames for t in todo)
    size = {e: count * (per_image[1, e] + per_image[2, e]) for e in extract.IMAGE_EXTENSIONS}
    FRAMES.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(FRAMES).free
    other = "jpg" if ext == "png" else "png"
    kind = {"png": "PNG, lossless", "jpg": f"JPG, quality {quality}"}
    lines = [f"{len(todo)} throws to save: {2 * count} images, about {size[ext] / 1e9:.1f} GB ({kind[ext]}), "
             f"{free / 1e9:.0f} GB free on the disk",
             f"as {kind[other].split(',')[0]} it would be about {size[other] / 1e9:.1f} GB "
             f"(start with --ext {other} for that)"]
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


def frame_lines(throws: list[Throw], frames: bool) -> tuple[bool, list[str]]:
    """Step 3, the exported frames: (everything fine, lines for the window)."""
    lines, fine = [], True
    if frames:
        ok, printed = quiet(extract.verify, throws)
        if ok:
            lines += [line for line in printed if line.startswith(("spot check", "ok:"))]
        else:
            fine = False
            start = printed.index("PROBLEMS:") + 1 if "PROBLEMS:" in printed else 0
            lines += [f"PROBLEM frames: {line}" for line in printed[start:]]
    else:
        left = incomplete(throws)
        lines.append("NOTE the frames were left out now: " + (f"{len(left)} of {len(throws)} throws are not "
                     "saved yet" if left else "all throws are on the disk"))
    return fine, lines


def point_lines(points: list[Point]) -> list[str]:
    """Step 3, the landing points: how many there are to look at."""
    counts = {s: sum(p.status == s for p in points) for s in STATUS_COLOR}
    lines = [f"landing points: {counts['confirmed']} confirmed, {counts['open']} to look at, "
             f"{counts['rejected']} rejected" + (f", {counts['failed']} not measurable" if counts["failed"] else "")]
    noted = [p for p in points if p.status == "open" and p.notes]
    if noted:
        lines.append("NOTE look closely at throw " + ", ".join(f"{p.throw.trajectory:03d}" for p in noted[:12])
                     + (" ..." if len(noted) > 12 else ""))
    return lines


def table_lines() -> tuple[bool, list[str]]:
    """data/throws.csv against data/landing_positions.csv."""
    problems = check_against_landing()
    if problems:
        return False, [f"PROBLEM {p}" for p in problems]
    return True, [f"{THROWS.name} and {LANDING_POSITIONS.name}: same throws, no gaps, no duplicates"]


# --------------------------------------------------------------------------- step 4
def overview_scale(screen: Screen, landing) -> float:
    """Image pixels of the landing camera per window pixel of the small image."""
    height, width = next(iter(landing.frames.values())).shape[:2]
    return max(width / screen.small, height / screen.view)


def review_image(screen: Screen, point: Point, number: int, total: int, landing, frame: int | None,
                 centre, message: str, loading: bool = False) -> np.ndarray:
    """One landing point: the whole image, the surroundings of the point enlarged, the numbers."""
    img = np.full((screen.height, screen.width, 3), BG, np.uint8)
    x = pill(img, f"THROW {point.throw.trajectory:03d}", PAD, 16, TEXT, 15)
    x = put(img, f"landing point {number} of {total}", x + 16, 38, 14, MUTED)
    pill(img, point.status.upper(), x + 16, 17, STATUS_COLOR[point.status])
    shown = landing is not None and landing.found
    value = f"x {landing.x_cm:+.1f} cm    y {landing.y_cm:+.1f} cm" if shown else "" if loading else "no landing point"
    put(img, value, screen.width - PAD, 42, 24, TEXT if shown else C_NOTE, 700, "right")

    top = HEADER_H + CAPTION_H
    x_view = 2 * PAD + screen.small
    if loading:
        put(img, "reading the landing camera ...", PAD, top + 40, 16, SOFT)
    elif landing is None:
        put(img, "The landing camera image cannot be read or the chessboard is not found for this throw.",
            PAD, top + 40, 16, C_ERROR)
        put(img, "Check the end of the throw in the viewer, or reject the point (X).", PAD, top + 68, 14, SOFT)
    else:
        contact = f"contact at frame {landing.frame:.2f}" if landing.found else "no contact found"
        put(img, f"landing camera   frame {frame}   ({contact})", PAD, top - 8, 13, MUTED)
        x = put(img, f"enlarged {screen.zoom} x      ", x_view, top - 8, 13, MUTED)
        for color, text in ((C_START, "ball at the contact"), (C_RELEASE, "ball centres before"),
                            (landing_position.BLUE, "and after the contact")):
            cv2.circle(img, (x + 5, top - 13), 4, color, -1, cv2.LINE_AA)
            x = put(img, text + "     ", x + 15, top - 8, 13, MUTED)
        scale = overview_scale(screen, landing)
        whole = landing_position.draw_overview(landing, frame, int(landing.frames[frame].shape[0] / scale))
        whole = whole[:screen.view, :screen.small]
        img[top:top + whole.shape[0], PAD:PAD + whole.shape[1]] = whole
        img[top:top + screen.view, x_view:x_view + screen.view] = landing_position.draw_view(
            landing, frame, VIEW_HALF_PX, screen.zoom, centre)
        x0, y0 = landing_position.view_corner(landing, VIEW_HALF_PX, centre)      # frame of the large image
        cv2.rectangle(img, (PAD + int(x0 / scale), top + int(y0 / scale)),
                      (PAD + int((x0 + 2 * VIEW_HALF_PX) / scale), top + int((y0 + 2 * VIEW_HALF_PX) / scale)),
                      TEXT, 1, cv2.LINE_AA)

    y = top + screen.view + 24
    if message:
        put(img, message, PAD, y, 14, C_ERROR)
    elif loading:
        pass
    elif landing is not None and landing.found:
        sound = "no impact sound" if landing.sound_frame_cam1 is None \
            else f"impact sound at cam1 frame {landing.sound_frame_cam1:.2f}"
        how = {"kink": "moment of the contact from the kink of the ball path",
               "sound": "moment of the contact from the impact sound", "click": "set by hand"}[landing.method]
        put(img, clipped(f"{how}:  cam1 frame {landing.frame_cam1:.2f}   |   {sound}   |   marked end "
                         f"{landing.end_frame_cam1}   |   ball centre moved {landing.height_correction_cm:.2f} cm "
                         "for its height", 14, screen.width - 2 * PAD), PAD, y, 14, SOFT)
    notes = [] if loading else landing.notes() if landing is not None else point.notes
    if notes:
        put(img, clipped("Look closely:  " + ";  ".join(notes), 14, screen.width - 2 * PAD), PAD, y + 24, 14, C_NOTE)
    elif landing is not None:
        put(img, "Nothing special. Accept the point with Enter if the cross sits in the middle of the ball "
                 "at the first contact.", PAD, y + 24, 14, C_START)
    img[screen.height - screen.review_legend.shape[0]:] = screen.review_legend
    return img


def review(screen: Screen, points: list[Point], measurer: Measurer) -> None:
    """Show the landing points one after the other and store every decision."""
    if not points:
        return
    waiting = [n for n, p in enumerate(points) if p.status in ("open", "failed")]
    index = waiting[0] if waiting else 0
    loaded, measured, shown, frame, centre, message = None, None, None, None, None, ""

    def following(start: int) -> int | None:
        """The next throw after `start` that is not decided yet."""
        order = list(range(start + 1, len(points))) + list(range(0, start))
        return next((n for n in order if points[n].status in ("open", "failed")), None)

    while True:
        point = points[index]
        if loaded != index:                                 # measure this throw (again): the images are needed
            screen.show(review_image(screen, point, index + 1, len(points), None, None, None, "", loading=True))
            cv2.waitKey(1)
            measured = measurer.measure(point.throw)
            shown, centre, message, loaded = measured, None, "", index
            frame = measured.nearest_frame if measured is not None else None
            screen.click = None
        screen.show(review_image(screen, point, index + 1, len(points), shown, frame, centre, message))
        key = screen.key()
        if key == 27:
            return
        if screen.click is not None and shown is not None:
            x, y = screen.click
            screen.click = None
            top, x_view = HEADER_H + CAPTION_H, 2 * PAD + screen.small
            if top <= y < top + screen.view and x_view <= x < x_view + screen.view:      # large image: ball centre
                x0, y0 = landing_position.view_corner(shown, VIEW_HALF_PX, centre)
                if centre is None:
                    centre = (shown.u, shown.v)             # keep the part of the image that is shown
                shown = landing_position.clicked(shown, frame, x0 + (x - x_view) / screen.zoom - 0.5,
                                                 y0 + (y - top) / screen.zoom - 0.5)
                message = ""
            elif top <= y < top + screen.view and PAD <= x < PAD + screen.small:         # small image: look there
                scale = overview_scale(screen, shown)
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


# --------------------------------------------------------------------------- the whole run
def run(only: list[int] | None = None, ext: str = "png", quality: int = 95) -> None:
    throws = load_throws()
    if only:
        throws = [t for t in throws if t.trajectory in set(only)]
    if not throws:
        raise SystemExit(f"{rel(THROWS)} has no throws: mark them first (task2c_mark_throws)")
    screen = Screen()
    steps = [Step("Save the frames of all throws"), Step("Measure the landing points"),
             Step("Check everything"), Step("Confirm every landing point")]
    subtitle = f"{len(throws)} throws in {rel(THROWS)}"

    def draw(status: str, color=SOFT, legend=()) -> np.ndarray:
        return steps_image(screen.size, subtitle, steps, status, color, legend)

    try:
        # ---- what there is to do
        screen.working(draw("looking at what is on the disk ..."))
        todo = incomplete(throws)
        steps[0].lines = [f"{len(throws) - len(todo)} of {len(throws)} throws are on the disk completely"]
        if todo:
            steps[0].lines += frames_plan(todo, ext, quality)
        measurements, positions = landing_position.load_measurements(), landing_position.load_positions()
        points = [known_point(t, measurements, positions) for t in throws]
        steps[1].lines = [f"{sum(p is None for p in points)} of {len(throws)} throws to measure "
                          f"(about 1.5 s each), {sum(p is not None for p in points)} decided already"]
        steps[2].lines = ["image counts and names, frame_times.csv, some images against the raw videos, "
                          "throws.csv against landing_positions.csv"]
        steps[3].lines = ["every landing point is shown; only what you accept is written to "
                          + rel(LANDING_POSITIONS)]
        while True:
            screen.show(draw("Press Enter to start. Nothing is written before that.", C_START, LEGEND_START))
            key = screen.key()
            if key == 27:
                raise Cancelled()
            if key in (13, 10, ord("l")):
                with_frames = key != ord("l")
                break

        # ---- 1 frames
        if not with_frames:
            steps[0].state = "skipped"
        elif todo:
            steps[0].state, steps[0].progress = "running", 0.0
            drawn = [0.0]

            def progress(share: float, text: str) -> None:
                if time.perf_counter() - drawn[0] < 0.2:    # drawing must not slow the export down
                    return
                drawn[0] = time.perf_counter()
                steps[0].progress = share
                screen.working(draw(f"saving the frames:  {text}   (Esc stops; the next run continues)", C_RELEASE))

            problems = save_frames(todo, ext, quality, progress)
            steps[0].progress = None
            left = incomplete(throws)
            steps[0].state = "problem" if problems or left else "done"
            steps[0].lines = [f"{len(throws) - len(left)} of {len(throws)} throws are on the disk completely "
                              f"({len(todo)} saved now), frame times in {rel(FRAME_TIMES)}"]
            if problems or left:
                steps[0].lines.append("PROBLEM: the export is not complete, see the terminal window")
        else:
            steps[0].state = "done"

        # ---- 2 landing points
        measurer = Measurer()
        steps[1].state, steps[1].progress = "running", 0.0
        for number, throw in enumerate(throws):
            if points[number] is None:
                steps[1].progress = number / len(throws)
                screen.working(draw(f"measuring the landing point of throw {throw.trajectory:03d} ...", C_RELEASE))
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
        steps[1].state, steps[1].progress = ("done" if found == len(points) else "problem"), None
        steps[1].lines = [f"{found} of {len(points)} landing points found, details in {rel(LANDING_MEASUREMENTS)}"]
        missing = [p.throw.trajectory for p in points if p.x_cm is None]
        if missing:
            steps[1].lines.append("NOTE no landing point found for throw "
                                  + ", ".join(f"{t:03d}" for t in missing[:12]) + ": set it by hand in step 4")

        # ---- 3 checks
        steps[2].state = "running"
        screen.working(draw("checking the frames against the raw videos ...", C_RELEASE))
        fine, checked = frame_lines(throws, with_frames)
        steps[2].state, steps[2].lines = ("done" if fine else "problem"), checked + point_lines(points)
        waiting = sum(p.status in ("open", "failed") for p in points)
        while waiting:
            screen.show(draw(f"Press Enter to look at the {waiting} landing points that are not decided yet.",
                             C_START, (("NEXT", ((("Enter",), "show the landing points"),
                                                 (("Esc",), "close, decide later"))),)))
            key = screen.key()
            if key == 27:
                raise Cancelled()
            if key in (13, 10):
                break

        # ---- 4 confirm, then the summary
        while True:
            if waiting or steps[3].state == "running":
                steps[3].state = "running"
                review(screen, points, measurer)
            counts = {s: sum(p.status == s for p in points) for s in STATUS_COLOR}
            waiting = counts["open"] + counts["failed"]
            ok, lines = table_lines() if not only else (True, [])
            steps[2].lines = checked                        # the landing points are counted in step 4 now
            steps[3].state = "done" if not waiting and not counts["rejected"] and ok else "problem"
            steps[3].lines = [f"{counts['confirmed']} of {len(points)} landing points confirmed and written to "
                              f"{rel(LANDING_POSITIONS)}"] + lines
            if waiting:
                steps[3].lines.append(f"NOTE {waiting} landing points are not decided yet")
            if counts["rejected"]:
                steps[3].lines.append("NOTE rejected, so without a landing point: throw " + ", ".join(
                    f"{p.throw.trajectory:03d}" for p in points if p.status == "rejected"))
            done = all(step.state in ("done", "skipped") for step in steps)
            status = "Everything is saved and checked." if done and with_frames \
                else "Finished. Look at the notes above; a second run only does what is missing."
            print("\n".join(f"{step.title}: {step.state}\n  " + "\n  ".join(step.lines) for step in steps))
            while True:
                screen.show(draw(status, C_START if done else C_NOTE, LEGEND_SUMMARY))
                key = screen.key()
                if key in (27, 13, 10):
                    raise Cancelled()
                if key == ord("v"):
                    steps[3].state = "running"
                    break
    except Cancelled:
        pass
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--traj", type=int, nargs="+", help="only these trajectories (default: all)")
    parser.add_argument("--ext", choices=extract.IMAGE_EXTENSIONS, default="png",
                        help="image format of the frames (default png: lossless)")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality (default 95)")
    args = parser.parse_args()
    print(__doc__[__doc__.index("Keys    :"):].rstrip())
    run(args.traj, args.ext, args.quality)


if __name__ == "__main__":
    main()

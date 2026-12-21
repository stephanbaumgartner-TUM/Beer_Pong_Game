"""Measure the landing point of a throw in the images of the landing camera.

Purpose : Task 2b. The landing camera looks down on the target sheet. The landing point is the
          point of the sheet below the centre of the ball at the moment of the first contact.
          1. Sheet: the inner corners of the chessboard (5 cm squares, origin = middle corner,
             +y = flight direction, the ArUco markers lie on the -y side) give the mapping from
             pixels to centimetres. It is determined anew for every throw, so a slow drift of the
             camera or of the sheet does not matter.
          2. Ball: the orange ball is followed through the frames around the marked end of the
             throw. In every frame a circle is fitted to the outline of the ball; the centre of
             the circle is the centre of the ball (the colour alone would favour the bright side).
          3. Contact: where the ball bounces, its path in the image has a kink. Two smooth curves
             that meet at the kink are fitted to the ball centres; their meeting point is the
             centre of the ball at the contact, also between two frames (at 120 frames per second
             the ball moves up to 3 cm from one frame to the next). The impact sound of cam1 is
             the check: it must lie at the same moment. If the kink is too weak (ball lands
             below the camera), the sound gives the moment and the curves give the place.
          4. Height: at the contact the centre of the ball is 2 cm above the sheet, so it appears
             a little further away from the point below the camera than the landing point is.
             This is corrected with the height of the camera above the sheet (CAMERA_HEIGHT_CM).
          A value only goes to data/landing_positions.csv after it was confirmed: in the finishing
          step (task2c_finish, key f in the viewer), or here with --write.
Input   : data/throws.csv, results/task2/sync_offsets.csv, results/task2/sound_events.csv,
          data/videos_raw/landing/
Output  : results/task2/landing_measurements.csv   (how every landing point was measured)
          data/landing_check/trajNNN/trajNNN_landing_point.png   (image with the point drawn in; local)
          data/landing_positions.csv (trajectory, x_cm, y_cm)   only with --write
Run     : python -m src.task2_data_acquisition.task2b_landing_position [--traj 3 4] [--write]
          python -m src.task2_data_acquisition.task2b_landing_position --end-frame 2105
          (from project_beer_pong/)
Needs   : opencv-python, numpy, ffprobe on PATH (time stamps of the landing camera).
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.common.paths import (LANDING_CAMERA, LANDING_MEASUREMENTS, LANDING_POSITIONS, PROJECT_ROOT, SYNC_CHECK,
                              landing_point_image)
from src.task2_data_acquisition import task2a_sync_check as sync_check
from src.task2_data_acquisition.task2a_sync_by_clap import (SoundEvent, SyncMap, load_sound_events, sync_maps_for,
                                                            video_clock, video_file)
from src.task2_data_acquisition.task2a_sync_check import FrameReader
from src.task2_data_acquisition.task2c_ranges import load_throws

# --- the target sheet
BOARD_CORNERS = (11, 11)        # inner corners of the chessboard (12 x 12 squares)
SQUARE_CM = 5.0
MARKER_DICTIONARY = "DICT_4X4_50"
BALL_RADIUS_CM = 2.0            # 40 mm ball
# Height of the landing camera above the sheet. Only used for the small correction of step 4
# (0.4 cm at the edge of the chessboard). Read from the videos: the ball looks larger the higher
# it is, and gravity fixes how fast it rises after the bounce; 13 bounces give 160 cm, uncertain
# by about 20 cm. A height that is wrong by 20 cm changes a landing point by less than 0.1 cm.
CAMERA_HEIGHT_CM = 160.0

# --- the ball
SEARCH_FRAMES = 14              # frames of the landing camera before and after the marked end that are used
BALL_SOFT_LOW = (3, 90, 90)     # the whole ball including its shaded side (HSV, hue 0..179)
BALL_SOFT_HIGH = (30, 255, 255)
MOVING_MIN = 20                 # grey levels by which a ball pixel differs from the same pixel without the ball
CIRCLE_TOLERANCE_PX = 1.0       # outline points closer to the circle than this belong to the ball
CIRCLE_MIN_SHARE = 0.5          # share of the outline that has to lie on the circle

# --- the bounce
FIT_SIDE = 9                    # frames before and after the bounce that are used for the two curves
MIN_SIDE = 5                    # frames with a ball that are needed on each side
MIN_GAIN = 4.0                  # two curves with a kink must fit this many times better than one smooth curve
MIN_KINK_PX = 1.5               # smallest change of the ball velocity in the image (pixels per frame) that
#                                 gives the moment of the contact; below that the impact sound gives it
SOUND_WINDOW_FRAMES = 4.0       # an impact sound counts if it is this close to the marked end (cam1 frames)
MAX_SOUND_DIFFERENCE_FRAMES = 1.5   # larger difference between the kink and the sound: a note is shown
MAX_SCATTER_PX = 1.5            # largest scatter of the ball centres around the two curves
MAX_GAP_FRAMES = 2.5            # the ball must be seen this close before and after the bounce
VIEW_FRAMES = 6                 # frames before and after the contact that are kept for looking at them

POSITION_FIELDS = ["trajectory", "x_cm", "y_cm"]
MEASUREMENT_FIELDS = ["trajectory", "x_cm", "y_cm", "status", "method", "ball_centre", "frame_landing",
                      "frame_cam1", "sound_frame_cam1", "end_frame_cam1", "u_px", "v_px", "kink_px_per_frame",
                      "path_scatter_px", "sheet_scatter_px", "height_correction_cm", "camera_height_cm"]
STATUSES = ("confirmed", "rejected", "open")


# --------------------------------------------------------------------------- sheet
@dataclass
class Sheet:
    """Mapping between the pixels of one landing camera image and the centimetres of the target sheet."""
    to_pixel: np.ndarray             # 3 x 3 matrix: (x_cm, y_cm, 1) -> pixel
    to_sheet: np.ndarray             # its inverse
    camera: tuple[float, float, float]   # position of the camera in sheet coordinates (cm), z = height
    scale: float                     # pixels per centimetre at the origin
    scatter_px: float                # scatter of the chessboard corners around the mapping
    by_markers: bool                 # True: the direction of +y comes from the ArUco markers

    def cm(self, u: float, v: float, height_cm: float = 0.0) -> tuple[float, float]:
        """Sheet coordinates of the point that is seen at pixel (u, v) and lies `height_cm` above the sheet."""
        p = self.to_sheet @ np.array([u, v, 1.0])
        x, y = p[0] / p[2], p[1] / p[2]
        share = height_cm / self.camera[2]
        return float(x - (x - self.camera[0]) * share), float(y - (y - self.camera[1]) * share)

    def pixel(self, x: float, y: float) -> tuple[float, float]:
        p = self.to_pixel @ np.array([x, y, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])


def _marker_side(img: np.ndarray, centre: np.ndarray) -> np.ndarray | None:
    """Direction (in the image) from the middle of the chessboard to the ArUco markers, None if none is found."""
    if not hasattr(cv2, "aruco"):
        return None
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, MARKER_DICTIONARY)))
    corners, ids, _ = detector.detectMarkers(img)
    if ids is None or len(ids) == 0:
        return None
    direction = np.mean([c.reshape(4, 2).mean(axis=0) for c in corners], axis=0) - centre
    length = float(np.hypot(*direction))
    return direction / length if length > 0 else None


def find_sheet(img: np.ndarray) -> Sheet | None:
    """Find the chessboard of the target sheet in a landing camera image. None if it is not found."""
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(grey, BOARD_CORNERS,
                                               flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if found:
        corners = cv2.cornerSubPix(grey, corners, (7, 7), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01))
    else:                           # slower search that copes with a partly covered board
        found, corners = cv2.findChessboardCornersSB(grey, BOARD_CORNERS, flags=cv2.CALIB_CB_EXHAUSTIVE)
        if not found:
            return None
    rows, cols = BOARD_CORNERS[1], BOARD_CORNERS[0]
    grid = corners.reshape(rows, cols, 2).astype(np.float64)
    mid_row, mid_col = rows // 2, cols // 2
    along_cols = grid[mid_row, -1] - grid[mid_row, 0]       # image direction of a growing column index
    along_rows = grid[-1, mid_col] - grid[0, mid_col]       # image direction of a growing row index

    # -y points to the ArUco markers; seen from above, +x is then 90 degrees to the right of +y
    down = _marker_side(img, grid[mid_row, mid_col])
    by_markers = down is not None
    if down is None:
        down = np.array([0.0, 1.0])                         # as the camera was mounted in the recording
    right = np.array([down[1], -down[0]])
    row_idx, col_idx = np.mgrid[0:rows, 0:cols]
    if abs(along_rows @ down) >= abs(along_cols @ down):    # rows run along y, columns along x
        y = -np.sign(along_rows @ down) * (row_idx - mid_row)
        x = np.sign(along_cols @ right) * (col_idx - mid_col)
    else:
        y = -np.sign(along_cols @ down) * (col_idx - mid_col)
        x = np.sign(along_rows @ right) * (row_idx - mid_row)
    world = np.column_stack([x.ravel(), y.ravel()]) * SQUARE_CM
    pixels = grid.reshape(-1, 2)

    to_pixel, _ = cv2.findHomography(world, pixels, 0)
    if to_pixel is None:
        return None
    projected = cv2.perspectiveTransform(world.reshape(-1, 1, 2), to_pixel).reshape(-1, 2)
    scatter = float(np.sqrt(((projected - pixels) ** 2).sum(axis=1).mean()))
    scale = float(np.hypot(*(projected[1] - projected[0])) / SQUARE_CM)
    to_sheet = np.linalg.inv(to_pixel)

    # position of the camera: the focal length follows from the assumed height (the view from straight above
    # does not show it), the direction of view from the corners
    h, w = grey.shape
    focal = CAMERA_HEIGHT_CM * scale
    matrix = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]])
    world3 = np.column_stack([world, np.zeros(len(world))])
    solved, rvec, tvec = cv2.solvePnP(world3, pixels, matrix, None)
    camera = None
    if solved:
        position = (-cv2.Rodrigues(rvec)[0].T @ tvec).ravel()
        if position[2] > 0:
            camera = (float(position[0]), float(position[1]), float(position[2]))
    if camera is None:              # fall back to: camera straight above the middle of the image
        p = to_sheet @ np.array([w / 2, h / 2, 1.0])
        camera = (float(p[0] / p[2]), float(p[1] / p[2]), CAMERA_HEIGHT_CM)
    return Sheet(to_pixel=to_pixel, to_sheet=to_sheet, camera=camera, scale=scale, scatter_px=scatter,
                 by_markers=by_markers)


# --------------------------------------------------------------------------- ball
def _circle_through(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[float, float, float] | None:
    """Circle through three points: (centre x, centre y, radius), None if they lie on a line."""
    matrix = 2 * np.array([b - a, c - a])
    if abs(np.linalg.det(matrix)) < 1e-9:
        return None
    centre = np.linalg.solve(matrix, np.array([b @ b - a @ a, c @ c - a @ a]))
    return float(centre[0]), float(centre[1]), float(np.hypot(*(a - centre)))


def _fit_circle(points: np.ndarray) -> tuple[float, float, float]:
    """Least squares circle through many points."""
    design = np.column_stack([2 * points, np.ones(len(points))])
    cx, cy, c = np.linalg.lstsq(design, (points ** 2).sum(axis=1), rcond=None)[0]
    return float(cx), float(cy), float(np.sqrt(max(c + cx * cx + cy * cy, 0.0)))


@dataclass
class Scene:
    """The part of the image the ball moves through, without the ball (median of the frames)."""
    image: np.ndarray
    x0: int
    y0: int


def empty_scene(frames: dict[int, np.ndarray], track: list[tuple[int, float, float]], radius_px: float) -> Scene:
    """What the image shows along a ball path when the ball is not there."""
    some = next(iter(frames.values()))
    margin = int(round(4 * radius_px)) + 2
    x0 = max(0, int(min(x for _, x, _ in track)) - margin)
    y0 = max(0, int(min(y for _, _, y in track)) - margin)
    x1 = min(some.shape[1], int(max(x for _, x, _ in track)) + margin + 1)
    y1 = min(some.shape[0], int(max(y for _, _, y in track)) + margin + 1)
    stack = np.stack([frames[i][y0:y1, x0:x1] for i in sorted(frames)[::2]])    # every second frame is enough
    return Scene(np.median(stack, axis=0).astype(np.uint8), x0, y0)


def ball_circle(img: np.ndarray, x: float, y: float, radius_px: float,
                scene: Scene | None = None) -> tuple[float, float, float] | None:
    """Centre and radius of the ball near (x, y): the circle that fits the outline of the ball best.

    Parts of the outline that do not belong to the ball (a coloured shadow next to it) are left out:
    circles through three outline points are tried, the one with the most outline points on it wins.
    radius_px: radius of a ball that lies on the sheet; in the air it is larger.
    scene: the same place without the ball; then only pixels that changed count as ball
           (the wooden floor next to the sheet has nearly the colour of the ball).
    """
    half = int(round(3.5 * radius_px))
    x0, y0 = max(0, int(round(x)) - half), max(0, int(round(y)) - half)
    if scene is not None:
        x0, y0 = max(x0, scene.x0), max(y0, scene.y0)
    x1, y1 = int(round(x)) + half, int(round(y)) + half
    if scene is not None:
        x1 = min(x1, scene.x0 + scene.image.shape[1])
        y1 = min(y1, scene.y0 + scene.image.shape[0])
    window = img[y0:y1, x0:x1]
    if window.size == 0:
        return None
    mask = cv2.inRange(cv2.cvtColor(window, cv2.COLOR_BGR2HSV), BALL_SOFT_LOW, BALL_SOFT_HIGH)
    if scene is not None:
        empty = scene.image[y0 - scene.y0:y1 - scene.y0, x0 - scene.x0:x1 - scene.x0]
        mask[cv2.absdiff(window, empty).max(axis=2) < MOVING_MIN] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    near = [c for c in contours if cv2.pointPolygonTest(c, (float(x - x0), float(y - y0)), True) > -radius_px]
    if not near:
        return None
    points = max(near, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    if len(points) < 12:
        return None

    rng = np.random.default_rng(0)                          # fixed: the same image gives the same result
    best = None
    for _ in range(80):
        circle = _circle_through(*points[rng.choice(len(points), 3, replace=False)])
        if circle is None or not 0.7 * radius_px <= circle[2] <= 2.2 * radius_px:
            continue
        on_circle = np.abs(np.hypot(points[:, 0] - circle[0], points[:, 1] - circle[1]) - circle[2]) \
            < CIRCLE_TOLERANCE_PX
        if best is None or on_circle.sum() > best.sum():
            best = on_circle
    if best is None or best.sum() < max(8, CIRCLE_MIN_SHARE * len(points)):
        return None
    for _ in range(2):                                      # fit to all points on the circle, then once more
        cx, cy, radius = _fit_circle(points[best])
        best = np.abs(np.hypot(points[:, 0] - cx, points[:, 1] - cy) - radius) < CIRCLE_TOLERANCE_PX
        if best.sum() < 8:
            return None
    cx, cy, radius = _fit_circle(points[best])
    return cx + x0, cy + y0, radius


# --------------------------------------------------------------------------- bounce
def _curves(d: np.ndarray, values: np.ndarray, kink: bool) -> tuple[np.ndarray, np.ndarray]:
    """Fit parabolas over the time offsets d: one for all values, or two that meet at d = 0.

    Returns (coefficients, deviations of the values from the curves).
    """
    if kink:
        left, right = d < 0, d >= 0
        design = np.column_stack([np.ones(len(d)), d * left, d * d * left, d * right, d * d * right])
    else:
        design = np.column_stack([np.ones(len(d)), d, d * d])
    coef, *_ = np.linalg.lstsq(design, values, rcond=None)
    return coef, design @ coef - values


def fit_contact(times: np.ndarray, centres: np.ndarray, period: float, at: float | None = None):
    """The bounce in a ball path: (time, u, v, kink in pixels per frame, scatter in pixels, gain) or None.

    times: seconds; centres: (n, 2) ball centres in pixels; period: frame period in seconds.
    Before and after the bounce the centres follow parabolas (the ball flies freely, and the view
    from above stretches the path a little with the height of the ball). The two parabolas meet at
    the bounce; the meeting time for which they fit best is the bounce, also between two frames.
    at: if given, the time of the bounce is known (from the impact sound) and only the curves are fitted.
    gain: how many times better the two parabolas fit than a single one.
    """
    n = len(times)
    if at is None:
        coarse = None
        for k in range(MIN_SIDE, n - MIN_SIDE + 1):         # coarse: bounce between sample k - 1 and k
            tb = (times[k - 1] + times[k]) / 2
            use = np.abs(times - tb) <= (FIT_SIDE + 0.5) * period
            d = times[use] - tb
            if (d < 0).sum() < MIN_SIDE or (d >= 0).sum() < MIN_SIDE:
                continue
            gain = float((_curves(d, centres[use], False)[1] ** 2).sum()
                         / max((_curves(d, centres[use], True)[1] ** 2).sum(), 1e-9))
            if coarse is None or gain > coarse[0]:
                coarse = (gain, k, use)
        if coarse is None:
            return None
        _, k, use = coarse
        candidates = np.arange(times[max(0, k - 2)], times[min(n - 1, k + 1)], period / 50)   # fine: in between
    else:
        use = np.abs(times - at) <= (FIT_SIDE + 0.5) * period
        candidates = [at]
    t, p = times[use], centres[use]
    fine = None
    for tb in candidates:
        d = t - tb
        if (d < 0).sum() < MIN_SIDE - 1 or (d >= 0).sum() < MIN_SIDE - 1:
            continue
        coef, deviation = _curves(d, p, True)
        error = float((deviation ** 2).sum())
        if fine is None or error < fine[0]:
            fine = (error, tb, coef)
    if fine is None:
        return None
    error, tb, coef = fine
    before, after = t[t < tb], t[t >= tb]
    if after[0] - before[-1] > MAX_GAP_FRAMES * period:     # the ball was not seen at the bounce itself
        return None
    gain = float((_curves(t - tb, p, False)[1] ** 2).sum() / max(error, 1e-9))
    scatter = float(np.sqrt(error / max(1, 2 * len(t) - 10)))
    kink = float(np.hypot(*(coef[3] - coef[1])) * period)
    if scatter > MAX_SCATTER_PX or (at is None and (gain < MIN_GAIN or kink < MIN_KINK_PX)):
        return None
    return float(tb), float(coef[0][0]), float(coef[0][1]), kink, scatter, gain


def impact_sound(events: list[SoundEvent], end_frame_cam1: int, fps_cam1: float) -> float | None:
    """cam1 frame (with decimals) of the sharp sound closest to the marked end of a throw, None if there is none.

    The marked end is the first frame in which the ball touches, so the sound starts up to one frame earlier.
    """
    near = [e.t_s * fps_cam1 for e in events if e.kind != "clap"
            and abs(e.t_s * fps_cam1 - (end_frame_cam1 - 0.5)) <= SOUND_WINDOW_FRAMES]
    return min(near, key=lambda f: abs(f - (end_frame_cam1 - 0.5))) if near else None


# --------------------------------------------------------------------------- landing point
@dataclass
class Landing:
    """The landing point of one throw and how it was found."""
    method: str                      # where the moment of the contact comes from: "kink" of the ball path,
    #                                  impact "sound", "click" (set by hand), "none" (nothing found)
    centre: str                      # where the ball centre comes from: "outline" (circle), "colour", "click"
    x_cm: float
    y_cm: float
    frame: float                     # frame of the landing camera in which the ball touches (with decimals)
    frame_cam1: float                # the same moment as a cam1 frame
    end_frame_cam1: int              # the end of the throw that was marked
    u: float                         # pixel of the ball centre at the contact
    v: float
    radius_px: float                 # radius of the ball in the image at the contact
    kink_px: float = 0.0             # change of the ball velocity in the image at the bounce (pixels per frame)
    path_scatter_px: float = 0.0     # scatter of the ball centres around the fitted path
    gain: float = 0.0                # how many times better the path fits with a bounce than without
    sound_frame_cam1: float | None = None   # cam1 frame of the impact sound, if one was heard
    sheet: Sheet | None = field(repr=False, default=None)
    track: list[tuple[int, float, float, float]] = field(repr=False, default_factory=list)   # (frame, u, v, radius)
    frames: dict[int, np.ndarray] = field(repr=False, default_factory=dict)   # the images around the contact

    @property
    def found(self) -> bool:
        return self.method != "none"

    @property
    def height_correction_cm(self) -> float:
        """How far the correction for the height of the ball centre moved the point."""
        x0, y0 = self.sheet.cm(self.u, self.v)
        return float(np.hypot(self.x_cm - x0, self.y_cm - y0))

    @property
    def on_board(self) -> bool:
        """True if the point lies on the chessboard (30 cm around the origin)."""
        return self.found and abs(self.x_cm) <= 30.0 and abs(self.y_cm) <= 30.0

    @property
    def nearest_frame(self) -> int:
        """The kept image that is closest to the contact."""
        return min(self.frames, key=lambda i: abs(i - self.frame))

    def notes(self) -> list[str]:
        """What to look at before this point is confirmed (empty: nothing special)."""
        if not self.found:
            return ["no bounce found: click on the centre of the ball in the frame of the first contact"]
        notes = []
        if self.method == "click":
            return ["set by hand in one frame (the ball moves up to 3 cm per frame)"] \
                + ([] if self.on_board else ["outside the chessboard"])
        if self.method == "sound":
            notes.append("moment of the contact taken from the impact sound (no clear kink in the ball path there)")
        elif self.sound_frame_cam1 is None:
            notes.append("no impact sound near the marked end")
        elif abs(self.frame_cam1 - self.sound_frame_cam1) > MAX_SOUND_DIFFERENCE_FRAMES:
            notes.append(f"kink of the ball path {self.frame_cam1 - self.sound_frame_cam1:+.1f} frames "
                         "away from the impact sound")
        if self.centre == "colour":
            notes.append("outline of the ball not found, colour centre used (about 0.5 cm less exact)")
        if not self.on_board:
            notes.append("outside the chessboard")
        if not -1.5 <= self.frame_cam1 - self.end_frame_cam1 <= 0.5:
            notes.append(f"contact {self.frame_cam1 - self.end_frame_cam1:+.1f} frames away from the marked end")
        return notes


def landing_reader(m: SyncMap) -> FrameReader:
    """Reader for the raw video of the landing camera."""
    clock = np.arange(m.frames) / m.fps if m.constant_fps else video_clock(m.video)[0]
    return FrameReader(video_file(m.video), clock)


def _kept(frames: dict[int, np.ndarray], frame: float) -> dict[int, np.ndarray]:
    return {i: img for i, img in frames.items() if abs(i - round(frame)) <= VIEW_FRAMES}


def measure(reader: FrameReader, m: SyncMap, end_frame_cam1: int,
            events: list[SoundEvent] | None = None) -> Landing | None:
    """Landing point of the throw that ends at cam1 frame `end_frame_cam1`.

    reader, m: raw video of the landing camera and its mapping onto cam1.
    events: sharp sounds of the cam1 recording (results/task2/sound_events.csv); they are used to
            check the moment of the contact, and they give it if the ball path shows no clear kink.
    Returns None if the frames cannot be read or the chessboard is not found; a Landing with
    method "none" if no bounce is found (then the point can still be set by hand, see `clicked`).
    """
    centre = m.frame(end_frame_cam1)
    indices = [i for i in range(centre - SEARCH_FRAMES, centre + SEARCH_FRAMES + 1) if 0 <= i < reader.count]
    frames: dict[int, np.ndarray] = {}
    tracks = sync_check.ball_tracks(reader, indices, frames)
    if not frames:
        return None
    sheet = None
    for index in (indices[0], indices[-1], centre):         # without the ball on the board if possible
        if index in frames:
            sheet = find_sheet(frames[index])
            if sheet is not None:
                break
    if sheet is None:
        return None
    sound = impact_sound(events or [], end_frame_cam1, m.fps_cam1)
    sound_time = None if sound is None else m.time(sound / m.fps_cam1)

    radius = BALL_RADIUS_CM * sheet.scale
    best = None                                             # (rank, fit, method, kind of centre, path, times)
    for track in tracks:
        scene = empty_scene(frames, track, radius)
        outline = []
        for i, x, y in track:
            circle = ball_circle(frames[i], x, y, radius, scene)
            if circle is not None:
                outline.append((i, *circle))
        for kind, path in (("outline", outline), ("colour", [(i, x, y, radius) for i, x, y in track])):
            if len(path) < 2 * MIN_SIDE:
                continue
            times = np.array([m.frame_time(p[0]) for p in path])
            centres = np.array([p[1:3] for p in path])
            period = float(np.median(np.diff(times)))
            fit, method = fit_contact(times, centres, period), "kink"
            if sound_time is not None and (fit is None or abs(fit[0] - sound_time) / m.b * m.fps_cam1
                                           > MAX_SOUND_DIFFERENCE_FRAMES):
                # no clear kink, or a kink somewhere else: the sound was marked as the end of the throw
                by_sound = fit_contact(times, centres, period, at=sound_time)
                if by_sound is not None:
                    fit, method = by_sound, "sound"
            if fit is not None:
                rank = (kind == "outline", method == "kink", fit[5])
                if best is None or rank > best[0]:
                    best = (rank, fit, method, kind, path, times)
                break                                       # the colour centre only if the outline gave nothing

    if best is None:                                        # nothing found: show the marked end
        points = [p for track in tracks for p in track]
        i, u, v = min(points, key=lambda p: abs(p[0] - centre)) if points else (centre, *sheet.pixel(0, 0))
        return Landing(method="none", centre="none", x_cm=float("nan"), y_cm=float("nan"), frame=float(centre),
                       frame_cam1=float(end_frame_cam1), end_frame_cam1=int(end_frame_cam1), u=float(u), v=float(v),
                       radius_px=radius, sound_frame_cam1=sound, sheet=sheet,
                       track=[(i, u, v, radius) for i, u, v in points], frames=_kept(frames, centre))
    _, (t, u, v, kink, scatter, gain), method, kind, path, times = best
    numbers = np.array([p[0] for p in path], float)
    frame = float(np.interp(t, times, numbers))
    x, y = sheet.cm(u, v, BALL_RADIUS_CM)
    return Landing(method=method, centre=kind, x_cm=x, y_cm=y, frame=frame,
                   frame_cam1=float((t - m.a_s) / m.b * m.fps_cam1), end_frame_cam1=int(end_frame_cam1), u=u, v=v,
                   radius_px=float(np.interp(frame, numbers, [p[3] for p in path])), kink_px=kink,
                   path_scatter_px=scatter, gain=gain, sound_frame_cam1=sound, sheet=sheet,
                   track=[(int(p[0]), float(p[1]), float(p[2]), float(p[3])) for p in path],
                   frames=_kept(frames, frame))


def clicked(landing: Landing, frame: int, u: float, v: float) -> Landing:
    """The landing point if the ball centre is set by hand at pixel (u, v) of one frame."""
    x, y = landing.sheet.cm(u, v, BALL_RADIUS_CM)
    shift = frame - landing.frame
    return Landing(method="click", centre="click", x_cm=x, y_cm=y, frame=float(frame),
                   frame_cam1=landing.frame_cam1 + shift, end_frame_cam1=landing.end_frame_cam1, u=float(u),
                   v=float(v), radius_px=landing.radius_px, sound_frame_cam1=landing.sound_frame_cam1,
                   sheet=landing.sheet, track=landing.track, frames=landing.frames)


# --------------------------------------------------------------------------- pictures
GREEN, AMBER, BLUE, RED = (128, 222, 74), (36, 191, 251), (248, 189, 56), (113, 113, 248)


def view_corner(landing: Landing, half_px: int, centre: tuple[float, float] | None = None) -> tuple[int, int]:
    """Top left pixel of the image part of 2 * half_px around `centre` (default: the landing point)."""
    some = next(iter(landing.frames.values()))
    u, v = (landing.u, landing.v) if centre is None else centre
    return (int(np.clip(round(u) - half_px, 0, max(0, some.shape[1] - 2 * half_px))),
            int(np.clip(round(v) - half_px, 0, max(0, some.shape[0] - 2 * half_px))))


def draw_view(landing: Landing, frame: int, half_px: int = 90, zoom: int = 4,
              centre: tuple[float, float] | None = None) -> np.ndarray:
    """The surroundings of the landing point in one frame, enlarged, with the ball path and the landing point."""
    x0, y0 = view_corner(landing, half_px, centre)
    part = landing.frames[frame][y0:y0 + 2 * half_px, x0:x0 + 2 * half_px]
    img = cv2.resize(part, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)

    def place(u: float, v: float) -> tuple[int, int]:
        return int(round((u - x0 + 0.5) * zoom)), int(round((v - y0 + 0.5) * zoom))

    for i, u, v, radius in landing.track:                   # ball centres: before the contact amber, after it blue
        color = AMBER if i < landing.frame else BLUE
        cv2.circle(img, place(u, v), 3, color, -1, cv2.LINE_AA)
        if i == frame and landing.centre == "outline":      # the outline that was found in this frame
            cv2.circle(img, place(u, v), int(round(radius * zoom)), color, 1, cv2.LINE_AA)
    if landing.found:
        cx, cy = place(landing.u, landing.v)
        cv2.circle(img, (cx, cy), int(round(landing.radius_px * zoom)), (0, 0, 0), 3, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), int(round(landing.radius_px * zoom)), GREEN, 1, cv2.LINE_AA)
        for dx, dy in ((26, 0), (0, 26)):
            cv2.line(img, (cx - dx, cy - dy), (cx + dx, cy + dy), (0, 0, 0), 4, cv2.LINE_AA)
            cv2.line(img, (cx - dx, cy - dy), (cx + dx, cy + dy), GREEN, 2, cv2.LINE_AA)
    return img


def draw_overview(landing: Landing, frame: int, height: int = 900) -> np.ndarray:
    """A whole landing camera image with the axes of the sheet and the landing point."""
    img = landing.frames[frame].copy()
    sheet = landing.sheet
    for a, b, color in (((-30, 0), (30, 0), RED), ((0, -30), (0, 30), GREEN)):
        cv2.line(img, tuple(int(round(c)) for c in sheet.pixel(*a)), tuple(int(round(c)) for c in sheet.pixel(*b)),
                 color, 2, cv2.LINE_AA)
    if landing.found:
        centre = (int(round(landing.u)), int(round(landing.v)))
        cv2.circle(img, centre, int(round(2.4 * landing.radius_px)), (0, 0, 0), 6, cv2.LINE_AA)
        cv2.circle(img, centre, int(round(2.4 * landing.radius_px)), GREEN, 3, cv2.LINE_AA)
    scale = height / img.shape[0]
    return cv2.resize(img, (int(round(img.shape[1] * scale)), height), interpolation=cv2.INTER_AREA)


def check_image(landing: Landing, title: str) -> np.ndarray:
    """Overview and enlarged view next to each other, with the numbers."""
    frame = landing.nearest_frame
    img = np.hstack([draw_overview(landing, frame, 720), draw_view(landing, frame, 90, 4)])
    lines = [title, describe(landing)[:118], "; ".join(landing.notes())]
    for n, text in enumerate(t for t in lines if t):
        cv2.rectangle(img, (0, n * 24), (img.shape[1], n * 24 + 24), (0, 0, 0), -1)
        cv2.putText(img, text, (8, n * 24 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


# --------------------------------------------------------------------------- tables
def _rows(path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return [r for r in csv.DictReader(fh) if (r.get("trajectory") or "").strip()]


def load_positions() -> dict[int, tuple[float, float]]:
    """data/landing_positions.csv: trajectory -> (x_cm, y_cm). Rows without numbers are left out."""
    positions = {}
    for row in _rows(LANDING_POSITIONS):
        try:
            positions[int(row["trajectory"])] = (float(row["x_cm"]), float(row["y_cm"]))
        except (KeyError, TypeError, ValueError):
            continue
    return positions


def load_measurements() -> dict[int, dict]:
    """results/task2/landing_measurements.csv: trajectory -> row."""
    return {int(row["trajectory"]): row for row in _rows(LANDING_MEASUREMENTS)}


def _update_table(path, fields: list[str], trajectory: int, row: dict | None) -> None:
    """Replace (row given) or remove (row None) the row of one trajectory; the table stays sorted."""
    before = _rows(path)
    rows = [r for r in before if int(r["trajectory"]) != trajectory]
    if row is not None:
        rows.append(row)
    elif len(rows) == len(before):
        return                                              # nothing to remove: the file stays as it is
    rows.sort(key=lambda r: int(r["trajectory"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def store(trajectory: int, landing: Landing | None, status: str) -> None:
    """Write the result of one throw.

    status: "confirmed", "rejected" or "open" (measured, not looked at yet).
    The measurement goes to results/task2/landing_measurements.csv. The landing point goes to
    data/landing_positions.csv only if it is confirmed; otherwise the row of this throw is removed there.
    landing None: the rows of this throw are removed from both tables.
    """
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    position = measurement = None
    if landing is not None:
        number = (lambda value, digits: "" if not landing.found else f"{value:.{digits}f}")
        measurement = {"trajectory": trajectory, "x_cm": number(landing.x_cm, 2), "y_cm": number(landing.y_cm, 2),
                       "status": status, "method": landing.method, "ball_centre": landing.centre,
                       "frame_landing": f"{landing.frame:.2f}", "frame_cam1": f"{landing.frame_cam1:.2f}",
                       "sound_frame_cam1": "" if landing.sound_frame_cam1 is None
                       else f"{landing.sound_frame_cam1:.2f}",
                       "end_frame_cam1": landing.end_frame_cam1, "u_px": number(landing.u, 2),
                       "v_px": number(landing.v, 2), "kink_px_per_frame": number(landing.kink_px, 2),
                       "path_scatter_px": number(landing.path_scatter_px, 2),
                       "sheet_scatter_px": f"{landing.sheet.scatter_px:.2f}",
                       "height_correction_cm": number(landing.height_correction_cm if landing.found else 0.0, 2),
                       "camera_height_cm": f"{CAMERA_HEIGHT_CM:g}"}
        if status == "confirmed":
            if not landing.found:
                raise ValueError("a throw without a landing point cannot be confirmed")
            position = {"trajectory": trajectory, "x_cm": f"{landing.x_cm:.1f}", "y_cm": f"{landing.y_cm:.1f}"}
    _update_table(LANDING_MEASUREMENTS, MEASUREMENT_FIELDS, trajectory, measurement)
    _update_table(LANDING_POSITIONS, POSITION_FIELDS, trajectory, position)


def describe(landing: Landing | None) -> str:
    if landing is None:
        return "landing camera image not readable or chessboard not found"
    if not landing.found:
        return "no bounce found"
    sound = "none" if landing.sound_frame_cam1 is None else f"{landing.sound_frame_cam1:.2f}"
    return (f"x {landing.x_cm:+6.1f} cm  y {landing.y_cm:+6.1f} cm  by {landing.method:5s}  contact at cam1 frame "
            f"{landing.frame_cam1:.2f} (sound {sound}, marked end {landing.end_frame_cam1})  "
            f"kink {landing.kink_px:.1f} px/frame  path scatter {landing.path_scatter_px:.2f} px")


def save_check_image(landing: Landing, path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), check_image(landing, title))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--traj", type=int, nargs="+", help="only these trajectories (default: all)")
    parser.add_argument("--end-frame", type=int, nargs="+", metavar="CAM1_FRAME",
                        help="measure at these cam1 frames instead of the throws of throws.csv (for a test)")
    parser.add_argument("--write", action="store_true",
                        help="write the measured points to data/landing_positions.csv (this confirms them)")
    args = parser.parse_args()

    if args.end_frame:
        maps = sync_maps_for(None)
        if LANDING_CAMERA not in maps:
            raise SystemExit("no sync entry for the landing camera: run task2a_sync_by_clap")
        reader = landing_reader(maps[LANDING_CAMERA])
        events = load_sound_events(maps[LANDING_CAMERA].video_cam1)
        for end in args.end_frame:
            landing = measure(reader, maps[LANDING_CAMERA], end, events)
            print(f"cam1 frame {end}: {describe(landing)}" + "".join(f"\n  NOTE {n}" for n in landing.notes())
                  if landing is not None else f"cam1 frame {end}: {describe(landing)}")
            if landing is not None:
                out = SYNC_CHECK / f"landing_point_frame{end}.png"
                save_check_image(landing, out, f"cam1 frame {end}")
                print(f"  wrote {out.relative_to(PROJECT_ROOT).as_posix()}")
        return

    throws = load_throws()
    if args.traj:
        throws = [t for t in throws if t.trajectory in set(args.traj)]
    if not throws:
        raise SystemExit("no throws: mark them first (task2c_mark_throws)")
    stored = load_positions()
    readers: dict[str, FrameReader] = {}
    found = 0
    for throw in throws:
        maps = sync_maps_for(throw.video_cam1)
        if LANDING_CAMERA not in maps:
            raise SystemExit(f"no sync entry for the landing camera of {throw.video_cam1}")
        m = maps[LANDING_CAMERA]
        if m.video not in readers:
            readers[m.video] = landing_reader(m)
        landing = measure(readers[m.video], m, throw.end, load_sound_events(throw.video_cam1))
        text = f"traj {throw.trajectory:03d}: {describe(landing)}"
        if throw.trajectory in stored:
            text += f"   stored: x {stored[throw.trajectory][0]:+.1f}  y {stored[throw.trajectory][1]:+.1f}"
        print(text + "".join(f"\n  NOTE {n}" for n in (landing.notes() if landing is not None else [])))
        if landing is not None:
            save_check_image(landing, landing_point_image(throw.trajectory), f"traj {throw.trajectory:03d}")
            if landing.found:
                found += 1
                if args.write:
                    store(throw.trajectory, landing, "confirmed")
    print(f"{found} of {len(throws)} landing points found; images in data/landing_check/trajNNN/")
    if args.write:
        print(f"written to {LANDING_POSITIONS.relative_to(PROJECT_ROOT).as_posix()}")
    else:
        print("nothing written to data/landing_positions.csv: confirm the points with "
              "python -m src.task2_data_acquisition.task2c_finish (or use --write)")


if __name__ == "__main__":
    main()

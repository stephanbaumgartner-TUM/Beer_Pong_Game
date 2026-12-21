"""Step through all synchronized cameras side by side and mark the range of every throw.

Purpose : Task 2c. Shows cam1 frame i next to the frames of cam2 and of the landing camera that
          were recorded at the same moment (mapping from results/task2/sync_offsets.csv), together
          with the frame number and the time of cam1. You jump from clap to clap, the clap is
          proposed as start of the throw, you mark the end (and optionally the release) and save.
          Each throw is checked and written to data/throws.csv right away, so nothing is lost if
          the window is closed.
          Standard range: start = clap (frame id 0), end = first frame in which the ball touches
          the target sheet or the table, release (optional) = first frame in which the ball has
          left the hand.
Input   : results/task2/sync_offsets.csv and sound_events.csv (run task2a_sync_by_clap first),
          data/videos_raw/
Output  : data/throws.csv (trajectory, video_cam1, start_frame_cam1, release_frame_cam1, end_frame_cam1)
Run     : python -m src.task2_data_acquisition.task2c_mark_throws [--traj 7] [--height 540]
          python -m src.task2_data_acquisition.task2c_mark_throws --list
          (from project_beer_pong/, in your own terminal: the script opens a window)
Needs   : opencv-python (the full build; opencv-python-headless cannot open windows).

Keys    : c / x   next / previous clap (the clap becomes the proposed start)
          . / ,   next / previous sharp sound of any kind (e.g. the impact of the ball)
          d / a   +1 / -1 frame       w / s  +0.1 s / -0.1 s      e / q  +1 s / -1 s
          space   play / pause        g      go to a frame or time (typed in the console)
          1       start = this frame  2      end = this frame     3      release = this frame
          r       clear the marks     n or Enter  save the throw and go to the next clap
          u       undo the last save  + / -  next / previous trajectory number
          Esc     quit
Note    : the trajectory numbers must match data/landing_positions.csv.
          The same ranges can be entered without the window: task2c_ranges (add, import).
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import OrderedDict

import cv2
import numpy as np

from src.common.paths import PROJECT_ROOT, THROWS
from src.task2_data_acquisition.task2a_sync_by_clap import (SyncMap, cam1_videos, format_time,
                                                            load_sound_events, sync_maps_for)
from src.task2_data_acquisition.task2a_sync_check import FrameReader, open_readers
from src.task2_data_acquisition.task2c_ranges import (Throw, add_throws, describe, load_throws,
                                                      parse_position, remove_throw)

WINDOW = "Beer Pong - mark throws (Esc: quit)"
KEYS_HELP = ("c/x clap   ,/. sound   d/a 1 frame   w/s 0.1 s   e/q 1 s   space play   g goto   "
             "1 start   2 end   3 release   r clear   n save   u undo   +/- traj   Esc quit")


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


def _text(img, text, org, scale=0.6, color=(255, 255, 255)):
    """Text on a dark box, readable on any background."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 4, y - h - 5), (x + w + 4, y + base + 3), (0, 0, 0), -1)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- viewer
def run(video_cam1: str, maps: dict[str, SyncMap], traj: int, height: int) -> None:
    any_map = next(iter(maps.values()))
    fps, count1 = any_map.fps_cam1, any_map.frames_cam1
    readers = {camera: Reader(source, height) for camera, source in open_readers(video_cam1, maps).items()}
    step_small, step_big = max(1, round(fps / 10)), max(1, round(fps))

    events = load_sound_events(video_cam1)
    claps = sorted({e.frame_cam1 for e in events if e.kind == "clap"})
    sounds = sorted({e.frame_cam1 for e in events})
    if not claps:
        print("NOTE: no claps in results/task2/sound_events.csv, the keys c and x do nothing "
              "(run task2a_sync_by_clap, see its option --clap-level-db)")

    state = {"i": 0, "start": None, "end": None, "release": None, "traj": traj, "play": False,
             "saved": [], "slider": False, "msg": "", "throws": load_throws()}

    def recorded() -> list[Throw]:
        return [t for t in state["throws"] if t.video_cam1 == video_cam1]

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

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    def on_slider(pos):
        if not state["slider"]:
            state["i"] = pos

    cv2.createTrackbar("frame", WINDOW, 0, max(1, count1 - 1), on_slider)

    def panel(camera: str, index: int, label: str) -> np.ndarray:
        reader = readers[camera]
        img = reader.get(index)
        if img is None:
            img = np.zeros((reader.size[1], reader.size[0], 3), np.uint8)
            _text(img, "outside video", (10, 55), 0.5, (0, 165, 255))
        else:
            img = img.copy()
        _text(img, label, (10, 25), 0.55)
        return img

    def draw():
        i = state["i"]
        panels = [panel("cam1", i, f"cam1  frame {i}  t = {format_time(i / fps)}")]
        panels += [panel(camera, m.frame(i), f"{camera}  frame {m.frame(i)}") for camera, m in maps.items()]
        view = np.hstack(panels)

        bar = np.zeros((100, view.shape[1], 3), np.uint8)
        start, end, release = state["start"], state["end"], state["release"]
        show = lambda value: "-" if value is None else str(value)
        marks = f"traj {state['traj']:03d}   start {show(start)}   release {show(release)}   end {show(end)}"
        if start is not None:
            last = end if end is not None else i
            marks += f"   frame id {i - start}   length {(last - start + 1) / fps:.2f} s"
        _text(bar, marks, (10, 25), 0.65, (0, 255, 255))

        inside = [t.trajectory for t in recorded() if t.start <= i <= t.end]
        if state["msg"]:
            _text(bar, state["msg"], (10, 55), 0.55, (80, 80, 255))
        elif inside:
            _text(bar, f"already marked here: traj {', '.join(f'{t:03d}' for t in inside)}",
                  (10, 55), 0.55, (0, 165, 255))
        elif claps:
            k = bisect_right(claps, i)
            where = f"at clap {k} of {len(claps)}" if k and claps[k - 1] == i else \
                f"between clap {k} and {k + 1} of {len(claps)}" if 0 < k < len(claps) else \
                f"before clap 1 of {len(claps)}" if k == 0 else f"after clap {k} of {len(claps)}"
            _text(bar, f"{where}   throws saved: {len(recorded())}", (10, 55), 0.55, (200, 255, 200))
        _text(bar, KEYS_HELP, (10, 85), 0.45, (200, 200, 200))
        cv2.imshow(WINDOW, np.vstack([view, bar]))
        state["slider"] = True
        cv2.setTrackbarPos("frame", WINDOW, i)
        state["slider"] = False

    def save():
        start, end = state["start"], state["end"]
        if start is None or end is None:
            state["msg"] = "set the start (1 or a clap with c) and the end (2) first"
            return
        throw = Throw(trajectory=state["traj"], video_cam1=video_cam1, start=start, end=end,
                      release=state["release"])
        replaced = any(t.trajectory == throw.trajectory for t in state["throws"])
        try:
            state["throws"] = add_throws([throw], replace=True)
        except ValueError as error:
            print("not saved:\n  " + str(error).replace("\n", "\n  "))
            state["msg"] = "not saved: " + str(error).split("\n")[0]
            return
        print(("replaced " if replaced else "saved ") + describe(throw, maps))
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
        state["throws"] = load_throws()
        state["traj"] = number
        print(f"removed traj {number:03d}")

    moves = {ord("d"): 1, ord("a"): -1, ord("w"): step_small, ord("s"): -step_small,
             ord("e"): step_big, ord("q"): -step_big}
    shown = None
    while True:
        current = (state["i"], state["start"], state["end"], state["release"], state["traj"], state["msg"],
                   len(state["throws"]))
        if current != shown:            # redraw only on change (slider, keys, playback)
            draw()
            shown = current
        key = cv2.waitKey(1 if state["play"] else 30) & 0xFF
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if state["play"]:
            state["i"] = min(state["i"] + 1, count1 - 1)
        if key == 255:                  # no key pressed
            continue
        state["msg"] = ""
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
        elif key == ord("g"):
            state["play"] = False
            try:
                typed = input("go to cam1 frame (e.g. 8700) or time (e.g. 01:12.500): ")
                state["i"] = int(np.clip(parse_position(typed, fps), 0, count1 - 1))
            except (ValueError, EOFError):
                state["msg"] = "could not read the frame or time"
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--list", action="store_true", help="list the synchronized recordings")
    parser.add_argument("--video", help="cam1 recording, relative to data/videos_raw/ "
                                        "(only needed with more than one synchronized recording)")
    parser.add_argument("--traj", type=int, help="number of the next throw (default: highest in throws.csv + 1)")
    parser.add_argument("--height", type=int, default=540, help="display height of the cameras in pixels")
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
    run(video_cam1, maps, traj, args.height)


if __name__ == "__main__":
    main()

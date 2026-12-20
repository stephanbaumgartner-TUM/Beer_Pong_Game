"""Step through both synchronized videos side by side and mark start and end of every throw.

Purpose : Task 2c. Shows cam1 frame i next to the cam2 frame recorded at the same moment
          (mapping from results/task2/sync_offsets.csv). You mark where a throw starts
          (ball leaves the hand) and ends (ball lands); each throw is written to data/throws.csv
          right away, so nothing is lost if the window is closed.
Input   : results/task2/sync_offsets.csv (run task2a_sync_by_clap first), data/videos_raw/
Output  : data/throws.csv  (trajectory, video_cam1, video_cam2, start_frame_cam1, end_frame_cam1)
Run     : python -m src.task2_data_acquisition.task2c_mark_throws --list
          python -m src.task2_data_acquisition.task2c_mark_throws --pair 1 [--traj 7]
Needs   : opencv-python (the full build; opencv-python-headless cannot open windows).

Keys    : d / a  +1 / -1 frame        w / s  +0.1 s / -0.1 s      e / q  +1 s / -1 s
          space  play / pause         c      jump to the clap (sync check)
          1      start of throw       2      end of throw          n or Enter  save throw
          u      undo last save       g      go to frame (type number in the console)
          Esc    quit
Note    : the trajectory numbers must match data/landing_positions.csv.
"""
from __future__ import annotations

import argparse
import csv
from collections import OrderedDict

import cv2
import numpy as np

from src.common.paths import DATA, PROJECT_ROOT
from src.task2_data_acquisition.task2a_sync_by_clap import SyncMap, load_sync_maps, video_file

THROWS_CSV = DATA / "throws.csv"
THROW_FIELDS = ["trajectory", "video_cam1", "video_cam2", "start_frame_cam1", "end_frame_cam1"]
WINDOW = "Beer Pong - cam1 | cam2  (Esc: quit)"


# --------------------------------------------------------------------------- throws.csv
def load_throws() -> list[dict]:
    if not THROWS_CSV.exists():
        return []
    with THROWS_CSV.open(newline="") as fh:
        return [{k: (int(v) if k in ("trajectory", "start_frame_cam1", "end_frame_cam1") else v)
                 for k, v in row.items()} for row in csv.DictReader(fh)]


def save_throws(rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: r["trajectory"])
    with THROWS_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=THROW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------- video access
class Reader:
    """Frame access with a small cache; short jumps forward are decoded, long ones seek."""

    def __init__(self, path, width: int, cache: int = 120):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH), self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        self.size = (width, int(round(width * h / w)))
        self.next = 0
        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.cache_size = cache

    def get(self, i: int) -> np.ndarray | None:
        if not 0 <= i < self.count:
            return None
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        if not self.next <= i < self.next + 90:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            self.next = i
        while self.next < i:
            self.cap.grab()
            self.next += 1
        ok, img = self.cap.read()
        self.next += 1
        if not ok:
            return None
        small = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        self.cache[i] = small
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return small


def _text(img, text, org, scale=0.6, color=(255, 255, 255)):
    """Text on a dark box, readable on any background."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 4, y - h - 5), (x + w + 4, y + base + 3), (0, 0, 0), -1)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- viewer
def run(m: SyncMap, traj: int, width: int) -> None:
    r1 = Reader(video_file(m.video_cam1), width)
    r2 = Reader(video_file(m.video_cam2), width)
    fps = m.fps_cam1
    step_small, step_big = max(1, round(fps / 10)), max(1, round(fps))
    clap = int(round(m.clap_frame_cam1))

    state = {"i": clap, "start": None, "end": None, "traj": traj, "play": False,
             "saved": [], "slider": False}

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    def on_slider(pos):
        if not state["slider"]:
            state["i"] = pos

    cv2.createTrackbar("frame", WINDOW, 0, max(1, r1.count - 1), on_slider)

    def draw():
        i = state["i"]
        j = m.cam2_frame(i)
        blank = np.zeros((r1.size[1], r1.size[0], 3), np.uint8)
        f1 = r1.get(i)
        f2 = r2.get(j)
        f1 = blank.copy() if f1 is None else f1.copy()
        f2 = cv2.resize(f2, r1.size) if f2 is not None else blank.copy()
        _text(f1, f"cam1  frame {i}   t = {i / fps:.3f} s", (10, 25))
        _text(f2, f"cam2  frame {j}" + ("" if 0 <= j < r2.count else "  (outside video)"), (10, 25))
        view = np.hstack([f1, f2])

        bar = np.zeros((70, view.shape[1], 3), np.uint8)
        start, end = state["start"], state["end"]
        marks = f"traj {state['traj']:03d}   start: {start if start is not None else '-'}" \
                f"   end: {end if end is not None else '-'}"
        if start is not None:
            marks += f"   ({((end if end is not None else i) - start) / fps:.2f} s)"
        _text(bar, marks, (10, 25), 0.65, (0, 255, 255))
        inside = [r["trajectory"] for r in load_throws_for_pair()
                  if r["start_frame_cam1"] <= i <= r["end_frame_cam1"]]
        if inside:
            _text(bar, f"already marked here: traj {', '.join(f'{t:03d}' for t in inside)}",
                  (10, 55), 0.55, (0, 165, 255))
        else:
            _text(bar, "d/a 1 frame  w/s 0.1 s  e/q 1 s  space play  c clap  1 start  2 end  "
                       "n save  u undo  g goto  Esc quit", (10, 55), 0.5, (200, 200, 200))
        cv2.imshow(WINDOW, np.vstack([view, bar]))
        state["slider"] = True
        cv2.setTrackbarPos("frame", WINDOW, i)
        state["slider"] = False

    def load_throws_for_pair():
        return [r for r in load_throws() if r["video_cam1"] == m.video_cam1]

    def save():
        start, end = state["start"], state["end"]
        if start is None or end is None or end <= start:
            print("set start (1) and end (2) first, end after start")
            return
        rows = [r for r in load_throws() if r["trajectory"] != state["traj"]]
        if len(rows) < len(load_throws()):
            print(f"traj {state['traj']:03d} already existed and was replaced")
        rows.append({"trajectory": state["traj"], "video_cam1": m.video_cam1,
                     "video_cam2": m.video_cam2, "start_frame_cam1": start, "end_frame_cam1": end})
        save_throws(rows)
        print(f"saved traj {state['traj']:03d}: cam1 frames {start}-{end} "
              f"(cam2 {m.cam2_frame(start)}-{m.cam2_frame(end)})")
        state["saved"].append(state["traj"])
        state["traj"] += 1
        state["start"] = state["end"] = None

    def undo():
        if not state["saved"]:
            print("nothing to undo in this session")
            return
        traj_undo = state["saved"].pop()
        save_throws([r for r in load_throws() if r["trajectory"] != traj_undo])
        state["traj"] = traj_undo
        print(f"removed traj {traj_undo:03d}")

    moves = {ord("d"): 1, ord("a"): -1, ord("w"): step_small, ord("s"): -step_small,
             ord("e"): step_big, ord("q"): -step_big}
    shown = None
    while True:
        current = (state["i"], state["start"], state["end"], state["traj"])
        if current != shown:            # redraw only on change (slider, keys, playback)
            draw()
            shown = current
        key = cv2.waitKey(1 if state["play"] else 30) & 0xFF
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if state["play"]:
            state["i"] = min(state["i"] + 1, r1.count - 1)
        if key in moves:
            state["i"] = int(np.clip(state["i"] + moves[key], 0, r1.count - 1))
        elif key == ord(" "):
            state["play"] = not state["play"]
        elif key == ord("c"):
            state["i"] = clap
        elif key == ord("1"):
            state["start"] = state["i"]
        elif key == ord("2"):
            state["end"] = state["i"]
        elif key in (ord("n"), 13, 10):
            save()
        elif key == ord("u"):
            undo()
        elif key == ord("g"):
            try:
                state["i"] = int(np.clip(int(input("go to cam1 frame: ")), 0, r1.count - 1))
            except ValueError:
                pass
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--list", action="store_true", help="list the synchronized video pairs")
    parser.add_argument("--pair", type=int, default=1, help="pair number from --list (default 1)")
    parser.add_argument("--traj", type=int, help="number of the next throw (default: highest in throws.csv + 1)")
    parser.add_argument("--width", type=int, default=800, help="display width per camera in pixels")
    args = parser.parse_args()

    maps = load_sync_maps()
    if args.list:
        throws = load_throws()
        for n, m in enumerate(maps, 1):
            done = [r["trajectory"] for r in throws if r["video_cam1"] == m.video_cam1]
            print(f"{n:3d}  {m.video_cam1}  <->  {m.video_cam2}   offset {m.offset_frames:+.2f} frames"
                  f"   throws marked: {len(done)}")
        return
    if not 1 <= args.pair <= len(maps):
        raise SystemExit(f"--pair must be 1..{len(maps)}")
    traj = args.traj or max([r["trajectory"] for r in load_throws()], default=0) + 1
    print(f"{THROWS_CSV.relative_to(PROJECT_ROOT)}: next throw gets trajectory {traj:03d}")
    run(maps[args.pair - 1], traj, args.width)


if __name__ == "__main__":
    main()

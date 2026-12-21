"""Enter, list, remove, import and check the frame range of every throw (data/throws.csv).

Purpose : Task 2c. data/throws.csv is the only source for the range of every throw. A range is
          stored in cam1 frames (the cam1 timeline is the reference of the project); the frames
          of the other cameras always follow from results/task2/sync_offsets.csv.
          Standard range: from the clap (frame id 0) to the first frame in which the ball touches
          the target sheet or the table (last frame). Optional: the first frame in which the ball
          has left the hand (release).
          Every entry is checked: end after start, range inside the video of every camera,
          no overlap with another throw, at most 9999 frames (frame id has four digits).
Input   : results/task2/sync_offsets.csv (run task2a_sync_by_clap first),
          for `import` a table with the columns trajectory,from,to[,release],
          for `check` data/landing_positions.csv
Output  : data/throws.csv (trajectory, video_cam1, start_frame_cam1, release_frame_cam1, end_frame_cam1)
Run     : python -m src.task2_data_acquisition.task2c_ranges add --traj 5 --from 01:12.500 --to 01:14.200
          python -m src.task2_data_acquisition.task2c_ranges add --traj 5 --from-frame 8700 --to-frame 8904
          python -m src.task2_data_acquisition.task2c_ranges list
          python -m src.task2_data_acquisition.task2c_ranges remove --traj 5
          python -m src.task2_data_acquisition.task2c_ranges import my_ranges.csv
          python -m src.task2_data_acquisition.task2c_ranges check
          (from project_beer_pong/; all times and frames are on the cam1 timeline)
Note    : in a table a whole number is a cam1 frame, everything else is a time:
          8700 = frame 8700, 72.5 = 72.5 s, 01:12.500 = 1 min 12.5 s.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from src.common.paths import LANDING_POSITIONS, PROJECT_ROOT, THROWS
from src.task2_data_acquisition.task2a_sync_by_clap import SyncMap, format_time, sync_maps_for

THROW_FIELDS = ["trajectory", "video_cam1", "start_frame_cam1", "release_frame_cam1", "end_frame_cam1"]
MAX_FRAMES = 9999      # the frame id in the file names has four digits


@dataclass
class Throw:
    """Range of one throw on the cam1 timeline (frames of the raw cam1 video, both ends included)."""
    trajectory: int
    video_cam1: str            # relative to data/videos_raw/
    start: int                 # frame id 0: the clap
    end: int                   # last frame: the ball touches the target sheet or the table
    release: int | None = None  # optional: first frame in which the ball has left the hand

    @property
    def frames(self) -> int:
        return self.end - self.start + 1

    @property
    def release_frame_id(self) -> int | None:
        """Frame id (0 = start of the range) of the release, None if it was not marked."""
        return None if self.release is None else self.release - self.start


# --------------------------------------------------------------------------- throws.csv
def load_throws() -> list[Throw]:
    """All throws of data/throws.csv, sorted by trajectory number (empty list without the file)."""
    if not THROWS.exists():
        return []
    with THROWS.open(newline="") as fh:
        reader = csv.DictReader(fh)
        missing = set(THROW_FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"{THROWS.relative_to(PROJECT_ROOT)} has an old format (missing {sorted(missing)})")
        throws = [Throw(trajectory=int(row["trajectory"]), video_cam1=row["video_cam1"],
                        start=int(row["start_frame_cam1"]), end=int(row["end_frame_cam1"]),
                        release=int(row["release_frame_cam1"]) if row["release_frame_cam1"].strip() else None)
                  for row in reader]
    return sorted(throws, key=lambda t: t.trajectory)


def save_throws(throws: list[Throw]) -> None:
    THROWS.parent.mkdir(parents=True, exist_ok=True)
    with THROWS.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(THROW_FIELDS)
        for t in sorted(throws, key=lambda t: t.trajectory):
            writer.writerow([t.trajectory, t.video_cam1, t.start, "" if t.release is None else t.release, t.end])


# --------------------------------------------------------------------------- times and frames
def parse_time(text: str) -> float:
    """'01:12.500' -> 72.5, '72.5' -> 72.5, '1:02:03.5' -> 3723.5 (a comma also works as decimal sign)."""
    parts = text.strip().lower().removesuffix("s").strip().replace(",", ".").split(":")
    if not 1 <= len(parts) <= 3 or any(p == "" for p in parts):
        raise ValueError(f"cannot read the time {text!r} (expected e.g. 01:12.500 or 72.5)")
    try:
        numbers = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"cannot read the time {text!r} (expected e.g. 01:12.500 or 72.5)") from None
    seconds = 0.0
    for number in numbers:
        seconds = seconds * 60 + number
    return seconds


def time_to_frame(seconds: float, fps_cam1: float) -> int:
    """cam1 frame that is shown at this time of the cam1 video (nearest frame)."""
    return int(round(seconds * fps_cam1))


def parse_position(text: str, fps_cam1: float) -> int:
    """A whole number is a cam1 frame, everything else a time on the cam1 timeline."""
    text = text.strip()
    if text.lstrip("+-").isdigit():
        return int(text)
    return time_to_frame(parse_time(text), fps_cam1)


# --------------------------------------------------------------------------- checks
def check_throw(throw: Throw, others: list[Throw], maps: dict[str, SyncMap]) -> list[str]:
    """Everything that is wrong with one range (empty list: the range is fine).

    `others` are the throws it must not overlap with, `maps` the sync mappings of its recording.
    """
    errors = []
    name = f"traj {throw.trajectory:03d}"
    if throw.trajectory < 1:
        errors.append(f"{name}: trajectory numbers start at 1")
    if throw.end <= throw.start:
        errors.append(f"{name}: the end (frame {throw.end}) must be after the start (frame {throw.start})")
        return errors
    if throw.frames > MAX_FRAMES:
        errors.append(f"{name}: {throw.frames} frames, at most {MAX_FRAMES} fit into the four-digit frame id")
    if throw.release is not None and not throw.start <= throw.release <= throw.end:
        errors.append(f"{name}: the release (frame {throw.release}) must lie between start and end")

    any_map = next(iter(maps.values()))
    if throw.start < 0 or throw.end >= any_map.frames_cam1:
        errors.append(f"{name}: cam1 frames {throw.start}-{throw.end} are outside the video "
                      f"(0-{any_map.frames_cam1 - 1})")
    for camera, m in maps.items():
        first, last = m.frame(throw.start), m.frame(throw.end)
        if first < 0 or last >= m.frames:
            errors.append(f"{name}: {camera} frames {first}-{last} are outside the video (0-{m.frames - 1}); "
                          f"{camera} did not record this part")

    for other in others:
        if other.trajectory == throw.trajectory or other.video_cam1 != throw.video_cam1:
            continue
        if throw.start <= other.end and other.start <= throw.end:
            errors.append(f"{name}: overlaps traj {other.trajectory:03d} (cam1 frames {other.start}-{other.end})")
    return errors


def add_throws(new: list[Throw], replace: bool = False) -> list[Throw]:
    """Check the new throws and write them to data/throws.csv (all or none).

    Raises ValueError with one line per problem. Returns the complete new table.
    """
    existing = load_throws()
    errors = []
    numbers = [t.trajectory for t in new]
    for number in sorted({n for n in numbers if numbers.count(n) > 1}):
        errors.append(f"traj {number:03d}: given {numbers.count(number)} times")
    known = {t.trajectory for t in existing}
    if not replace:
        for number in sorted(set(numbers) & known):
            errors.append(f"traj {number:03d}: already in {THROWS.name} (use --replace to overwrite it)")
    kept = [t for t in existing if t.trajectory not in set(numbers)]
    for throw in new:
        maps = sync_maps_for(throw.video_cam1)
        errors += check_throw(throw, kept + new, maps)
    if errors:
        raise ValueError("\n".join(dict.fromkeys(errors)))   # every message once, order kept
    table = sorted(kept + new, key=lambda t: t.trajectory)
    save_throws(table)
    return table


def remove_throw(trajectory: int) -> bool:
    throws = load_throws()
    kept = [t for t in throws if t.trajectory != trajectory]
    if len(kept) == len(throws):
        return False
    save_throws(kept)
    return True


def landing_numbers() -> list[int]:
    """Trajectory numbers of data/landing_positions.csv in file order (rows without a number are skipped)."""
    if not LANDING_POSITIONS.exists():
        return []
    with LANDING_POSITIONS.open(newline="") as fh:
        return [int(row["trajectory"]) for row in csv.DictReader(fh) if (row.get("trajectory") or "").strip()]


def check_against_landing() -> list[str]:
    """Compare data/throws.csv with data/landing_positions.csv: same count, no gaps, no duplicates."""
    throws = [t.trajectory for t in load_throws()]
    landing = landing_numbers()
    problems = []
    for label, numbers in ((THROWS.name, throws), (LANDING_POSITIONS.name, landing)):
        duplicates = sorted({n for n in numbers if numbers.count(n) > 1})
        if duplicates:
            problems.append(f"{label}: trajectory numbers used more than once: {duplicates}")
        if numbers:
            gaps = sorted(set(range(1, max(numbers) + 1)) - set(numbers))
            if gaps:
                problems.append(f"{label}: gaps in the trajectory numbers, missing {gaps}")
    if len(throws) != len(landing):
        problems.append(f"{len(throws)} throws in {THROWS.name}, {len(landing)} in {LANDING_POSITIONS.name}")
    only_throws = sorted(set(throws) - set(landing))
    only_landing = sorted(set(landing) - set(throws))
    if only_throws:
        problems.append(f"range but no landing position: {only_throws}")
    if only_landing:
        problems.append(f"landing position but no range: {only_landing}")
    return problems


# --------------------------------------------------------------------------- report
def describe(throw: Throw, maps: dict[str, SyncMap]) -> str:
    """One line: range in cam1 frames and times, length and the frames of the other cameras."""
    fps = next(iter(maps.values())).fps_cam1
    text = (f"traj {throw.trajectory:03d}  cam1 {throw.start:6d}-{throw.end:6d}  "
            f"{format_time(throw.start / fps)}-{format_time(throw.end / fps)}  "
            f"{throw.frames:5d} frames = {throw.frames / fps:5.2f} s")
    text += f"  release {throw.release:6d}" if throw.release is not None else "  release      -"
    for camera, m in maps.items():
        text += f"  {camera} {m.frame(throw.start)}-{m.frame(throw.end)}"
    return text


def print_table(throws: list[Throw]) -> None:
    if not throws:
        print(f"{THROWS.relative_to(PROJECT_ROOT)}: no throws yet")
        return
    for video in sorted({t.video_cam1 for t in throws}):
        maps = sync_maps_for(video)
        print(video)
        for throw in throws:
            if throw.video_cam1 == video:
                print("  " + describe(throw, maps))
    print(f"{len(throws)} throws in {THROWS.relative_to(PROJECT_ROOT)}")


# --------------------------------------------------------------------------- import
def read_table(path: Path, video_cam1: str, fps_cam1: float) -> list[Throw]:
    """Table with the columns trajectory,from,to[,release] -> throws (comma or semicolon separated)."""
    text = path.read_text(encoding="utf-8-sig")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"{path.name} is empty")
    delimiter = ";" if lines[0].count(";") > lines[0].count(",") else ","
    reader = csv.DictReader(lines, delimiter=delimiter)
    names = {(name or "").strip().lower(): name for name in reader.fieldnames or []}
    missing = [column for column in ("trajectory", "from", "to") if column not in names]
    if missing:
        raise ValueError(f"{path.name}: column(s) {missing} missing, expected trajectory,from,to[,release]")
    throws, errors = [], []
    for number, row in enumerate(reader, 2):
        try:
            release = (row.get(names.get("release", "")) or "").strip() if "release" in names else ""
            throws.append(Throw(trajectory=int(row[names["trajectory"]].strip()), video_cam1=video_cam1,
                                start=parse_position(row[names["from"]], fps_cam1),
                                end=parse_position(row[names["to"]], fps_cam1),
                                release=parse_position(release, fps_cam1) if release else None))
        except (ValueError, AttributeError) as error:
            errors.append(f"{path.name} line {number}: {error}")
    if errors:
        raise ValueError("\n".join(errors))
    return throws


# --------------------------------------------------------------------------- command line
def _recording(video: str | None) -> tuple[str, dict[str, SyncMap]]:
    maps = sync_maps_for(video)
    return next(iter(maps.values())).video_cam1, maps


def _fail(error: ValueError) -> None:
    raise SystemExit("nothing was saved:\n  " + str(error).replace("\n", "\n  "))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("add", help="add the range of one throw (times or frames on the cam1 timeline)")
    add.add_argument("--traj", type=int, required=True, help="trajectory number")
    add.add_argument("--from", dest="start", help="start time, e.g. 01:12.500 or 72.5")
    add.add_argument("--to", dest="end", help="end time")
    add.add_argument("--release", help="optional: time at which the ball has left the hand")
    add.add_argument("--from-frame", type=int, help="start as cam1 frame")
    add.add_argument("--to-frame", type=int, help="end as cam1 frame")
    add.add_argument("--release-frame", type=int, help="optional: release as cam1 frame")
    add.add_argument("--replace", action="store_true", help="overwrite the throw if it already exists")

    commands.add_parser("list", help="show all ranges")

    remove = commands.add_parser("remove", help="remove the range of one throw")
    remove.add_argument("--traj", type=int, required=True)

    load = commands.add_parser("import", help="read ranges from a table (trajectory,from,to[,release])")
    load.add_argument("file", type=Path)
    load.add_argument("--replace", action="store_true", help="overwrite throws that already exist")

    commands.add_parser("check", help="compare data/throws.csv with data/landing_positions.csv")

    for sub in (add, load):
        sub.add_argument("--video", help="cam1 recording, relative to data/videos_raw/ "
                                         "(only needed with more than one synchronized recording)")
    args = parser.parse_args()

    if args.command == "list":
        print_table(load_throws())

    elif args.command == "remove":
        if remove_throw(args.traj):
            print(f"removed traj {args.traj:03d} from {THROWS.relative_to(PROJECT_ROOT)}")
        else:
            raise SystemExit(f"traj {args.traj:03d} is not in {THROWS.relative_to(PROJECT_ROOT)}")

    elif args.command == "check":
        throws = load_throws()
        problems = check_against_landing()
        for video in sorted({t.video_cam1 for t in throws}):     # the ranges themselves, e.g. after a new sync
            maps = sync_maps_for(video)
            for throw in throws:
                if throw.video_cam1 == video:
                    problems += check_throw(throw, throws, maps)
        print(f"{len(throws)} throws in {THROWS.name}, {len(landing_numbers())} rows in {LANDING_POSITIONS.name}")
        if problems:
            raise SystemExit("problems:\n  " + "\n  ".join(dict.fromkeys(problems)))
        print("ok: same trajectory numbers in both tables, no gaps, no duplicates, all ranges valid")

    elif args.command == "add":
        video, maps = _recording(args.video)
        fps = next(iter(maps.values())).fps_cam1

        def position(time_text: str | None, frame: int | None, what: str, required: bool = True) -> int | None:
            if (time_text is None) == (frame is None):
                if required or time_text is not None:
                    add.error(f"give the {what} either as time or as frame")
                return None
            try:
                return frame if frame is not None else time_to_frame(parse_time(time_text), fps)
            except ValueError as error:
                add.error(str(error))

        throw = Throw(trajectory=args.traj, video_cam1=video,
                      start=position(args.start, args.from_frame, "start (--from or --from-frame)"),
                      end=position(args.end, args.to_frame, "end (--to or --to-frame)"),
                      release=position(args.release, args.release_frame, "release", required=False))
        try:
            add_throws([throw], replace=args.replace)
        except ValueError as error:
            _fail(error)
        print("saved " + describe(throw, maps))

    elif args.command == "import":
        video, maps = _recording(args.video)
        try:
            new = read_table(args.file, video, next(iter(maps.values())).fps_cam1)
            add_throws(new, replace=args.replace)
        except ValueError as error:
            _fail(error)
        for throw in new:
            print("saved " + describe(throw, maps))
        print(f"{len(new)} throws imported into {THROWS.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

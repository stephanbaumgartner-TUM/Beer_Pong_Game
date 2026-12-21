"""Central paths and file names of the Beer Pong project.

Purpose : one place that defines where data, models, results and the Task 8
          prediction files live, and how frames and labels are named.
Used by : every script in src/ (import from here, never hard-code paths).
Check   : run ``python -m src.common.paths`` from project_beer_pong/.
"""
from pathlib import Path

# project_beer_pong/ (this file lives in project_beer_pong/src/common/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# --- data set (recorded, measured, labelled or given) -----------------------
DATA = PROJECT_ROOT / "data"
VIDEOS_RAW = DATA / "videos_raw"                # uncut recordings, per camera
VIDEOS = DATA / "videos"                        # cut videos (task 2c), per camera
FRAMES = DATA / "frames"                        # single frames (task 2c)
FRAMES_ZIP = DATA / "frames_zip"                # frames packed per trajectory, for sharing and labelling (task 2d)
LABELS = DATA / "labels"                        # label text files (task 3a)
CALIBRATION = DATA / "calibration"              # calibration recordings (task 4a)
TESTSETS = DATA / "task8_testsets"              # given test sets and camera parameters
LANDING_CHECK = DATA / "landing_check"          # landing camera images around every impact (task 2b)
LANDING_POSITIONS = DATA / "landing_positions.csv"   # measured landing positions (task 2b)
REFERENCE_POINTS = DATA / "reference_points.csv"     # measured world points for calibration (task 4a)
THROWS = DATA / "throws.csv"                    # frame range of every throw on the cam1 timeline (task 2c)
FRAME_TIMES = DATA / "frame_times.csv"          # frame id -> time and original frame of each camera (task 2c)

# --- everything produced by code --------------------------------------------
MODELS = PROJECT_ROOT / "models"
RESULTS = PROJECT_ROOT / "results"
PREDICTIONS_TASK8 = PROJECT_ROOT / "predictions_task8"

SYNC_OFFSETS = RESULTS / "task2" / "sync_offsets.csv"        # time mapping of every camera onto cam1 (task 2a)
SOUND_EVENTS = RESULTS / "task2" / "sound_events.csv"        # claps and other sharp sounds on the cam1 timeline
SYNC_BOUNCES = RESULTS / "task2" / "sync_bounces.csv"        # ball bounces found in the images (check of the sync)
VIDEO_INVENTORY = RESULTS / "task2" / "video_inventory.csv"  # measured properties of the raw videos
SYNC_CHECK = RESULTS / "task2" / "sync_check"                # images to check the synchronization by eye
LANDING_MEASUREMENTS = RESULTS / "task2" / "landing_measurements.csv"   # how every landing point was measured

# Cameras 1 and 2 track the ball; their frames are the image data set.
CAMERAS = (1, 2)
# The third camera films the target sheet. It is only used to read the landing point
# of every throw; its images do not belong to the object detection data set.
LANDING_CAMERA = "landing"


def results_dir(task: int) -> Path:
    """Folder for figures, intermediate results and notes of one task (1 to 8)."""
    if task not in range(1, 9):
        raise ValueError(f"task must be 1..8, got {task}")
    return RESULTS / f"task{task}"


def camera_name(camera: int | str) -> str:
    """Name of a camera in folders and files: 1 -> 'cam1', 2 -> 'cam2', 'landing' -> 'landing'."""
    if camera == LANDING_CAMERA:
        return LANDING_CAMERA
    if camera in CAMERAS:
        return f"cam{camera}"
    raise ValueError(f"camera must be one of {CAMERAS} or '{LANDING_CAMERA}', got {camera!r}")


def raw_video_dir(camera: int | str) -> Path:
    """data/videos_raw/cam1/, data/videos_raw/cam2/ or data/videos_raw/landing/"""
    return VIDEOS_RAW / camera_name(camera)


def _check(trajectory: int, camera: int, frame: int) -> None:
    if camera not in CAMERAS:
        raise ValueError(f"camera must be one of {CAMERAS}, got {camera}")
    if trajectory < 1 or frame < 0:
        raise ValueError("trajectory starts at 1, frame id at 0")


def frame_stem(trajectory: int, camera: int, frame: int) -> str:
    """File name without extension, e.g. traj012_cam1_frame0045."""
    _check(trajectory, camera, frame)
    return f"traj{trajectory:03d}_cam{camera}_frame{frame:04d}"


def frame_path(trajectory: int, camera: int, frame: int, ext: str = "png") -> Path:
    """data/frames/traj012/cam1/traj012_cam1_frame0045.png"""
    stem = frame_stem(trajectory, camera, frame)
    return FRAMES / f"traj{trajectory:03d}" / f"cam{camera}" / f"{stem}.{ext}"


def label_path(trajectory: int, camera: int, frame: int) -> Path:
    """Label file of a frame: same name, extension .txt, same structure under data/labels/."""
    stem = frame_stem(trajectory, camera, frame)
    return LABELS / f"traj{trajectory:03d}" / f"cam{camera}" / f"{stem}.txt"


def video_path(trajectory: int, camera: int, raw: bool = False, ext: str = "mp4") -> Path:
    """data/videos/cam1/traj012_cam1.mp4 (raw=True: data/videos_raw/...)."""
    _check(trajectory, camera, 0)
    base = VIDEOS_RAW if raw else VIDEOS
    return base / f"cam{camera}" / f"traj{trajectory:03d}_cam{camera}.{ext}"


def landing_video_path(trajectory: int, ext: str = "mp4") -> Path:
    """Cut clip of the landing camera: data/videos/landing/traj012_landing.mp4"""
    if trajectory < 1:
        raise ValueError("trajectory starts at 1")
    return VIDEOS / LANDING_CAMERA / f"traj{trajectory:03d}_{LANDING_CAMERA}.{ext}"


def clip_frames_csv(trajectory: int) -> Path:
    """Table that maps every frame of the cut clips of one throw to the original frames:
    data/videos/traj012_frames.csv"""
    if trajectory < 1:
        raise ValueError("trajectory starts at 1")
    return VIDEOS / f"traj{trajectory:03d}_frames.csv"


def short_video_path(name: str, camera: int | str, ext: str = "mp4") -> Path:
    """Shortened recording of one camera (pauses removed, all cameras cut at the same moments):
    data/videos/cam1/session01_short_cam1.mp4, data/videos/landing/session01_short_landing.mp4"""
    return VIDEOS / camera_name(camera) / f"{name}_{camera_name(camera)}.{ext}"


def short_frames_csv(name: str) -> Path:
    """Table that maps every frame of a shortened recording to the original frames:
    data/videos/session01_short_frames.csv"""
    return VIDEOS / f"{name}_frames.csv"


def landing_check_path(trajectory: int, index: int, ext: str = "png") -> Path:
    """Landing camera image number `index` around the impact of one throw:
    data/landing_check/traj012/traj012_landing_0007.png"""
    if trajectory < 1 or index < 0:
        raise ValueError("trajectory starts at 1, index at 0")
    name = f"traj{trajectory:03d}_{LANDING_CAMERA}_{index:04d}.{ext}"
    return LANDING_CHECK / f"traj{trajectory:03d}" / name


def landing_point_image(trajectory: int) -> Path:
    """Landing camera image with the measured landing point drawn in:
    data/landing_check/traj012/traj012_landing_point.png"""
    if trajectory < 1:
        raise ValueError("trajectory starts at 1")
    return LANDING_CHECK / f"traj{trajectory:03d}" / f"traj{trajectory:03d}_{LANDING_CAMERA}_point.png"


def frames_zip_path(trajectory: int) -> Path:
    """data/frames_zip/traj012_frames.zip"""
    if trajectory < 1:
        raise ValueError("trajectory starts at 1")
    return FRAMES_ZIP / f"traj{trajectory:03d}_frames.zip"


if __name__ == "__main__":
    folders = [DATA, VIDEOS_RAW, VIDEOS, FRAMES, FRAMES_ZIP, LABELS, CALIBRATION, TESTSETS, LANDING_CHECK,
               MODELS, RESULTS, PREDICTIONS_TASK8]
    folders += [raw_video_dir(c) for c in (*CAMERAS, LANDING_CAMERA)]
    folders += [VIDEOS / camera_name(c) for c in (*CAMERAS, LANDING_CAMERA)]
    folders += [results_dir(t) for t in range(1, 9)]
    for folder in folders:
        status = "ok     " if folder.is_dir() else "MISSING"
        print(f"{status} {folder.relative_to(PROJECT_ROOT)}")
    print("example frame:", frame_path(12, 1, 45).relative_to(PROJECT_ROOT))
    print("example label:", label_path(12, 1, 45).relative_to(PROJECT_ROOT))
    print("example clip :", video_path(12, 1).relative_to(PROJECT_ROOT))

"""Draw the camera parameters for the summary, the report and the slides.

Purpose : show the results of the calibration in three figures and print the parameters
          of one throw as a list.
Subtask : 4a
Input   : results/task4/task4a_camera_parameters.json, task4a_camera_poses.csv
          (task4a_estimate_camera_poses.py)
          results/task4/task4a_camK_intrinsics.json (uncertainty)
          data/reference_points.csv (table, markers, tape measure positions)
Output  : results/task4/task4a_figure_setup.png        extrinsic parameters: position and view
          results/task4/task4a_figure_intrinsics.png   intrinsic parameters: field of view, distortion
          results/task4/task4a_figure_rotation.png     movement of the image over all throws
Run     : python -m src.task4_calibration_3d.task4a_plot_camera_parameters
          Existing figures are only replaced with --overwrite.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from src.common.paths import CAMERAS, PROJECT_ROOT, results_dir
from src.task4_calibration_3d.task4a_calibrate_cameras import MARKER_CM, intrinsics_file
from src.task4_calibration_3d.task4a_estimate_camera_poses import load_reference_points, parameters_file, poses_file

# --- parameters -------------------------------------------------------------
EXAMPLE = "traj001"                 # throw shown as the example for the extrinsic parameters
FLOOR_CM = -71                      # the table is 71 cm high
SHEET_CM = 30                       # the chessboard reaches from -30 to 30 cm
ANGLES_DEG = (10, 20, 30, 40)       # rings in the field of view
COLOURS = {1: "#257de0", 2: "#f47230"}
NAMES = {1: "cam1 (GoPro)", 2: "cam2 (DJI)"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": MUTED, "axes.edgecolor": "#b5b5b5",
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def figure_file(name: str) -> Path:
    return results_dir(4) / f"task4a_figure_{name}.png"


def german(value: float, digits: int = 1, sign: bool = False) -> str:
    return f"{value:{'+' if sign else ''}.{digits}f}".replace(".", ",").replace("-", "−")


def view_angles(rotation: np.ndarray) -> tuple[float, float]:
    """Direction seen from above (0 = +x, 90 = +y) and angle below the horizontal, in degrees."""
    x, y, z = rotation[2]           # optical axis in world coordinates
    return np.degrees(np.arctan2(y, x)), np.degrees(np.arcsin(-z))


# --- figures ----------------------------------------------------------------
def plot_setup(cameras: dict, reference: dict[str, np.ndarray]) -> None:
    """Table with both cameras from above and from the side. The ball flies from left to right."""
    fig, (top, side) = plt.subplots(2, 1, figsize=(9, 10.6), sharex=True, height_ratios=(216, 252), layout="constrained")
    y0, y1 = reference["table_back_left"][1], reference["table_front_left"][1]
    half = reference["table_front_right"][0]
    top.add_patch(Rectangle((y0, -half), y1 - y0, 2 * half, fc="#f1f1f1", ec="#b5b5b5"))
    top.add_patch(Rectangle((-SHEET_CM, -SHEET_CM), 2 * SHEET_CM, 2 * SHEET_CM, fc="#d2d2d2", ec="none"))
    for name, point in reference.items():
        if name.startswith("aruco_"):
            top.add_patch(Rectangle((point[1] - MARKER_CM / 2, point[0] - MARKER_CM / 2), MARKER_CM, MARKER_CM,
                                    fc="#8a8a8a", ec="none"))
    top.text(-172, 0, "Tisch", color=MUTED, ha="center", va="center")
    top.text(-57.5, 41, "ArUco-Marker", color=MUTED, ha="center", va="center", fontsize=9)
    top.text(0, 41, "Schachbrett", color=MUTED, ha="center", va="center", fontsize=9)
    side.plot([y0, y1], [0, 0], color="#8a8a8a", lw=3, solid_capstyle="butt")
    side.axhline(FLOOR_CM, color="#b5b5b5", lw=1)
    side.text(-222, FLOOR_CM + 4, "Boden", color=MUTED, fontsize=9)
    side.text(-172, 5, "Tischplatte (z = 0)", color=MUTED, ha="center", fontsize=9)
    for axes, vertical in ((top, 0), (side, 2)):
        axes.plot(0, 0, marker="+", ms=12, mew=2, color=TEXT)
        axes.annotate("M", (0, 0), (5, 5), textcoords="offset points", fontweight="bold")
        for camera in CAMERAS:
            throw = cameras[f"cam{camera}"]["throws"][EXAMPLE]
            position, direction = np.array(throw["camera_centre_world_cm"]), np.array(throw["R_world_to_cam"])[2]
            target = position - direction * position[2] / direction[2]      # optical axis meets the table plane
            tape = reference[f"cam{camera}"]
            axes.annotate("", (target[1], target[vertical]), (position[1], position[vertical]),
                          arrowprops={"arrowstyle": "-|>", "color": COLOURS[camera], "lw": 2, "shrinkA": 0, "shrinkB": 0})
            axes.plot(position[1], position[vertical], "o", ms=11, color=COLOURS[camera], mec="white", mew=2, zorder=5)
            axes.plot(tape[1], tape[vertical], "o", ms=8, mfc="none", mec=MUTED, mew=1.3, zorder=4)
            label = f"{NAMES[camera]}\nx {german(position[0])}  y {german(position[1])}  z {german(position[2])} cm"
            offset = {(1, 0): (14, 0), (1, 2): (14, 0), (2, 0): (-60, 24), (2, 2): (-60, 24)}[camera, vertical]
            axes.annotate(label, (position[1], position[vertical]), offset, textcoords="offset points", va="center",
                          fontsize=9.5)
        axes.set_aspect("equal")
        axes.grid(color=GRID, lw=0.7)
        axes.set_axisbelow(True)
    top.annotate("", (-120, 62), (-185, 62), arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.3})
    top.text(-152, 71, "Flugrichtung", color=MUTED, ha="center", va="center", fontsize=9)
    top.set(ylim=(88, -128), yticks=range(-100, 51, 50), ylabel="x in cm (nach rechts)", title="Von oben")
    side.set(xlim=(-228, 172), ylim=(-80, 172), xlabel="y in cm (Flugrichtung)", ylabel="z in cm (nach oben)",
             title="Von der Seite")
    handles = [plt.Line2D([], [], marker="o", ls="none", ms=9, color=MUTED, label="berechnete Position"),
               plt.Line2D([], [], marker="o", ls="none", ms=8, mfc="none", mec=MUTED, label="Maßband"),
               plt.Line2D([], [], color=MUTED, lw=2, marker=">", ms=6, label="Blickachse bis zur Tischebene")]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(figure_file("setup"), dpi=170)
    plt.close(fig)


def plot_intrinsics(cameras: dict) -> None:
    """Rings of equal viewing angle show focal length and principal point; right: distortion."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.9), width_ratios=(1.78, 0.62, 1.25), layout="constrained")
    for camera, ax in zip(CAMERAS, axes):
        data = cameras[f"cam{camera}"]
        width, height, matrix = data["image_width"], data["image_height"], np.array(data["K"])
        focal, centre = (matrix[0, 0] + matrix[1, 1]) / 2, matrix[:2, 2]
        frame = Rectangle((0, 0), width, height, fc="#f7f7f7", ec="#8a8a8a")
        ax.add_patch(frame)
        for angle in ANGLES_DEG:
            radius = focal * np.tan(np.radians(angle))
            up = np.array([0, -radius]) if height > width else np.array([-radius, 0])
            ring = Circle(centre, radius, fill=False, ec=COLOURS[camera], lw=1.6)
            ax.add_patch(ring)
            ring.set_clip_path(frame)
            ax.text(*(centre + up), f"{angle}°", ha="center", va="center", fontsize=9,
                    bbox={"fc": "#f7f7f7", "ec": "none", "pad": 1})
        ax.plot(*centre, "+", ms=11, mew=2, color=TEXT)
        across, upright = (2 * np.degrees(np.arctan([width / 2 / matrix[0, 0], height / 2 / matrix[1, 1]])))
        ax.set(xlim=(-10, width + 10), ylim=(height + 10, -10), aspect="equal", xticks=(0, width), yticks=(0, height),
               title=f"{NAMES[camera]}")
        ax.set_xlabel(f"Bildwinkel {across:.0f}° × {upright:.0f}°\nHauptpunkt {centre[0]:.0f} / {centre[1]:.0f} px")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)

    ax = axes[2]
    ax.axhline(0, color="#8a8a8a", lw=1)
    for camera in CAMERAS:
        data = cameras[f"cam{camera}"]
        matrix, k1 = np.array(data["K"]), data["dist"][0]
        spread = json.loads(intrinsics_file(camera).read_text(encoding="utf-8"))["std_from_resampling"]["k1"]
        focal = (matrix[0, 0] + matrix[1, 1]) / 2
        corner = np.hypot(data["image_width"], data["image_height"]) / 2
        radius = np.linspace(0, corner, 200)
        shift = radius * (radius / focal) ** 2       # times k1 = shift in pixels
        ax.fill_between(radius, (k1 - spread) * shift, (k1 + spread) * shift, color=COLOURS[camera], alpha=0.18, lw=0)
        ax.plot(radius, k1 * shift, color=COLOURS[camera], lw=2)
        ax.annotate(f"{NAMES[camera]}\nk1 = {german(k1, 4)}", (radius[125], k1 * shift[125]), (-8, 24 if k1 > 0 else -26),
                    textcoords="offset points", ha="right", va="center", fontsize=9.5)
    ax.axvline(960, color="#b5b5b5", lw=1, ls=(0, (4, 3)))
    ax.text(948, 8.6, "Mitte der kurzen\nBildkante", color=MUTED, fontsize=8.5, ha="right", va="top")
    ax.grid(color=GRID, lw=0.7)
    ax.set(xlim=(0, 1110), ylim=(-10, 9), yticks=(-10, -5, 0, 5), xlabel="Abstand von der Bildmitte in px", ylabel="Verschiebung in px (+ nach außen)",
           title="Verzeichnung")
    fig.savefig(figure_file("intrinsics"), dpi=170)
    plt.close(fig)


def plot_rotation(rows: list[dict]) -> None:
    """Horizontal image position of the sheet in every throw, compared with throw 1."""
    fig, ax = plt.subplots(figsize=(9.5, 4), layout="constrained")
    for camera in CAMERAS:
        own = [r for r in rows if int(r["camera"]) == camera]
        throws, shift = [int(r["trajectory"]) for r in own], [float(r["shift_x_px"]) for r in own]
        ax.plot(throws, shift, "-o", color=COLOURS[camera], lw=2, ms=5, mec="white", mew=0.8)
        ax.annotate(NAMES[camera], (throws[-1], shift[-1]), (8, 0), textcoords="offset points", va="center")
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.set(xlim=(0, 47), xticks=(1, 5, 10, 15, 20, 25, 30, 35, 41), xlabel="Wurf", ylabel="Verschiebung in px",
           title="Waagerechte Verschiebung des Blatts im Bild gegenüber Wurf 1")
    fig.savefig(figure_file("rotation"), dpi=170)
    plt.close(fig)


# --- list -------------------------------------------------------------------
def print_parameters(cameras: dict) -> None:
    for camera in CAMERAS:
        data, throw = cameras[f"cam{camera}"], cameras[f"cam{camera}"]["throws"][EXAMPLE]
        matrix, rotation = np.array(data["K"]), np.array(throw["R_world_to_cam"])
        azimuth, down = view_angles(rotation)
        print(f"cam{camera}, {data['image_width']} x {data['image_height']} px")
        print(f"  fx {matrix[0, 0]:.1f}  fy {matrix[1, 1]:.1f}  cx {matrix[0, 2]:.1f}  cy {matrix[1, 2]:.1f}  k1 {data['dist'][0]:.4f}")
        print(f"  {EXAMPLE}: R {np.round(rotation, 4).tolist()}")
        print(f"  {EXAMPLE}: t {np.round(throw['t_world_to_cam_cm'], 2)} cm, position {np.round(throw['camera_centre_world_cm'], 1)} cm")
        print(f"  {EXAMPLE}: view {azimuth:.1f} deg from +x towards +y, {down:.1f} deg downwards")


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the camera parameters (task 4a).")
    parser.add_argument("--overwrite", action="store_true", help="replace the figures of an earlier run")
    args = parser.parse_args()
    old = [figure_file(n) for n in ("setup", "intrinsics", "rotation") if figure_file(n).exists()]
    if old and not args.overwrite:
        sys.exit(f"{old[0].relative_to(PROJECT_ROOT)} already exists. Run again with --overwrite to replace it.")
    if not parameters_file().is_file():
        sys.exit("no camera parameters. Run task4a_estimate_camera_poses first.")
    cameras = json.loads(parameters_file().read_text(encoding="utf-8"))["cameras"]
    with open(poses_file(), newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    plot_setup(cameras, load_reference_points())
    plot_intrinsics(cameras)
    plot_rotation(rows)
    print_parameters(cameras)


if __name__ == "__main__":
    main()

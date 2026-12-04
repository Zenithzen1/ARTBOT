#!/usr/bin/env python3
"""Render and inspect an ArtBot G-code file.

Examples:
    python scripts/simulate.py drawing.gcode -o preview.png --layered
    python scripts/simulate.py drawing.gcode -o marker.png --pen-width-mm 2   # true marker width
    python scripts/simulate.py drawing.gcode --animate --speed 200
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from artbot.utils.config_loader import load_config  # noqa: E402

LAYER_COLORS = {"geometry": "#17202a", "detail": "#7d8b99",
                # pipeline layers: photo edges / ridge lines, graphic outlines / centrelines
                "edge": "#17202a", "line": "#2471a3", "outline": "#17202a", "centerline": "#c0392b"}


def parse_gcode(path):
    """Return (segments Nx2x2, draw flags, layer names) for every G0/G1 move."""
    segments, draw, layers = [], [], []
    x = y = 0.0
    pen_down = False
    layer = "geometry"
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split(";")[0].strip().upper()
        comment = raw.split(";", 1)[1].strip() if ";" in raw else ""
        if comment.startswith("===== Layer:"):
            layer = comment.split(":", 1)[1].strip().strip("=").strip()
        if line.startswith("M3"):
            pen_down = True
        elif line.startswith(("M5", "M2")):
            pen_down = False
        elif line.startswith(("G0", "G1")):
            values = {token[0]: float(token[1:]) for token in line.split()[1:] if token[:1] in "XY"}
            nx, ny = values.get("X", x), values.get("Y", y)
            segments.append(((x, y), (nx, ny)))
            draw.append(line.startswith("G1") and pen_down)
            layers.append(layer)
            x, y = nx, ny
    return np.array(segments, float).reshape(-1, 2, 2), np.array(draw, bool), layers


def _layer_color(layer, layered):
    if not layered:
        return LAYER_COLORS["geometry"]
    return LAYER_COLORS.get(layer.split("_")[0], LAYER_COLORS["detail"])


def _board_axes(config, title):
    machine = config["machine"]
    width, height = float(machine["work_area_width_mm"]), float(machine["work_area_height_mm"])
    fig, ax = plt.subplots(figsize=(15, 15 * height / width + 0.8))
    ax.add_patch(Rectangle((0, 0), width, height, fill=False, edgecolor="#aab7b8", linewidth=0.8))
    ax.set_xlim(-10, width + 10)
    ax.set_ylim(height + 10, -10)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    return fig, ax


def _points_per_mm(fig, ax):
    fig.canvas.draw()
    bbox = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    return bbox.width * 72.0 / fig.dpi / abs(x1 - x0)


def render(path, output=None, show_travel=False, layered=False, pen_width_mm=0.0, config=None):
    config = config or load_config()
    segments, draw, layers = parse_gcode(path)
    title = f"ArtBot preview: {Path(path).name}\n{int(draw.sum())} drawing segments"
    if pen_width_mm:
        title += f", {pen_width_mm:g} mm marker"
    fig, ax = _board_axes(config, title)
    width = 0.6
    if pen_width_mm:
        width = pen_width_mm * _points_per_mm(fig, ax)
    if show_travel:
        ax.add_collection(LineCollection(segments[~draw], colors="#d5d8dc", linewidths=0.3))
    colors = [_layer_color(layer, layered) for layer, flag in zip(layers, draw) if flag]
    ax.add_collection(LineCollection(segments[draw], colors=colors, linewidths=width, capstyle="round"))
    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {output}")
    else:
        plt.show()


def animate(path, speed=200, interval=20, config=None):
    config = config or load_config()
    segments, draw, _ = parse_gcode(path)
    fig, ax = _board_axes(config, f"ArtBot animation: {Path(path).name}")
    drawn = LineCollection([], colors="#17202a", linewidths=0.7)
    travel = LineCollection([], colors="#d5d8dc", linewidths=0.25)
    ax.add_collection(travel)
    ax.add_collection(drawn)
    pen, = ax.plot([], [], "o", color="#c0392b", ms=5)
    progress = ax.text(0.01, 0.99, "", transform=ax.transAxes, va="top")

    def update(frame):
        end = min(len(segments), (frame + 1) * max(1, speed))
        drawn.set_segments(segments[:end][draw[:end]])
        travel.set_segments(segments[:end][~draw[:end]])
        if end:
            pen.set_data([segments[end - 1, 1, 0]], [segments[end - 1, 1, 1]])
        progress.set_text(f"{end}/{len(segments)} moves")
        return drawn, travel, pen, progress

    frames = len(segments) // max(1, speed) + 2
    _animation = FuncAnimation(fig, update, frames=frames, interval=interval, repeat=False, blit=True)
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Preview ArtBot G-code")
    parser.add_argument("gcode")
    parser.add_argument("-o", "--output", default=None, help="Write a PNG instead of opening a window")
    parser.add_argument("--config", default=None)
    parser.add_argument("--show-travel", action="store_true", help="Draw pen-up moves in grey")
    parser.add_argument("--layered", action="store_true", help="Colour strokes by layer")
    parser.add_argument("--pen-width-mm", type=float, default=0.0,
                        help="Draw strokes at true marker width to judge density (e.g. 2)")
    parser.add_argument("--animate", action="store_true")
    parser.add_argument("--speed", type=int, default=200, help="Moves per animation frame")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if not Path(args.gcode).is_file():
            raise FileNotFoundError(f"G-code file not found: {args.gcode}")
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Error: {error}")
    if args.animate:
        animate(args.gcode, speed=args.speed, config=config)
    else:
        render(args.gcode, args.output, args.show_travel, args.layered, args.pen_width_mm, config)


if __name__ == "__main__":
    main()

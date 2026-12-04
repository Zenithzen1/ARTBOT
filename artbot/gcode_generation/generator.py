"""Safe, layer-aware G-code generation."""

from datetime import datetime

import numpy as np


def _segment_seconds(deltas, feed_mm_min, motion):
    """Time for straight moves under the firmware's trapezoidal profile.

    Every move starts and ends at start_speed and accelerates at the rate of
    whichever axis saturates first (mirrors moveTo() in ArtBot.ino).
    """
    lengths = np.linalg.norm(deltas, axis=1)
    lengths = lengths[lengths > 1e-9]
    deltas = deltas[np.linalg.norm(deltas, axis=1) > 1e-9]
    if not len(lengths):
        return 0.0
    ux = np.abs(deltas[:, 0]) / lengths
    uy = np.abs(deltas[:, 1]) / lengths
    ax = float(motion.get("accel_x_mm_s2", 200))
    ay = float(motion.get("accel_y_mm_s2", 100))
    with np.errstate(divide="ignore"):
        accel = np.minimum(np.where(ux > 1e-3, ax / ux, np.inf), np.where(uy > 1e-3, ay / uy, np.inf))
    cruise = feed_mm_min / 60.0
    start = min(cruise, float(motion.get("start_speed_mm_s", 8)))
    ramp = (cruise ** 2 - start ** 2) / (2 * accel)
    full = 2 * (cruise - start) / accel + np.maximum(lengths - 2 * ramp, 0) / cruise
    peak = np.sqrt(start ** 2 + accel * lengths)
    short = 2 * (peak - start) / accel
    return float(np.sum(np.where(lengths >= 2 * ramp, full, short)))


def _trapezoid(length, v0, v1, cruise, accel):
    """Seconds for one line from v0 to v1 (both <= cruise) under constant acceleration."""
    d_acc = (cruise * cruise - v0 * v0) / (2 * accel)
    d_dec = (cruise * cruise - v1 * v1) / (2 * accel)
    if d_acc + d_dec <= length:
        return (cruise - v0) / accel + (cruise - v1) / accel + (length - d_acc - d_dec) / cruise
    peak = np.sqrt((2 * accel * length + v0 * v0 + v1 * v1) / 2)
    return (peak - v0) / accel + (peak - v1) / accel


def _lookahead_seconds(path_points, feed_mm_min, motion):
    """Drawing time with the firmware's corner look-ahead (JUNCTION_LOOKAHEAD 1).

    Mirrors queueMove()/junctionSpeed() in ArtBot.ino: each corner is passed
    at the junction-deviation speed, capped at max_junction_speed_mm_s, at
    most what the move before can reach and what the move after can still
    stop from; every stroke starts and ends at start_speed.
    """
    ax = float(motion.get("accel_x_mm_s2", 200))
    ay = float(motion.get("accel_y_mm_s2", 100))
    dev = float(motion.get("junction_deviation_mm", 0.0))
    cruise = feed_mm_min / 60.0
    start = min(cruise, float(motion.get("start_speed_mm_s", 8)))
    vmax = max(min(cruise, float(motion.get("max_junction_speed_mm_s", 20.0))), start)
    total = 0.0
    for pts in path_points:
        d = np.diff(pts, axis=0)
        length = np.linalg.norm(d, axis=1)
        keep = length > 1e-9
        d, length = d[keep], length[keep]
        if not len(length):
            continue
        u = d / length[:, None]
        with np.errstate(divide="ignore"):
            acc = np.minimum(np.where(np.abs(u[:, 0]) > 1e-3, ax / np.abs(u[:, 0]), np.inf),
                             np.where(np.abs(u[:, 1]) > 1e-3, ay / np.abs(u[:, 1]), np.inf))
        entry = start
        for i in range(len(length)):
            if i + 1 < len(length):
                cos_t = -float(u[i] @ u[i + 1])
                if cos_t > 0.999:
                    v = start
                else:
                    sin_h = np.sqrt(0.5 * (1.0 - cos_t))
                    v = cruise if sin_h >= 0.9999 else np.sqrt(min(acc[i], acc[i + 1]) * dev * sin_h / (1 - sin_h))
                v = min(max(v, start), vmax)
                v = min(v, np.sqrt(entry * entry + 2 * acc[i] * length[i]),
                        np.sqrt(start * start + 2 * acc[i + 1] * length[i + 1]))
                exit_v = max(v, start)
            else:
                exit_v = start
            total += _trapezoid(length[i], min(entry, cruise), min(exit_v, cruise), cruise, acc[i])
            entry = exit_v
    return total


def estimate_minutes(paths, config):
    """Plot time estimate: accelerated drawing + travel moves + pen settling."""
    motion = config.get("motion", {})
    draw_feed = float(motion.get("draw_feed_rate", 3000))
    rapid_feed = float(motion.get("rapid_feed_rate", 5000))
    settle = float(config.get("pen", {}).get("settle_time_ms", 150)) / 1000
    if not paths:
        return 0.0, 0.0, 0.0
    draw_deltas = np.vstack([np.diff(path.points, axis=0) for path in paths])
    hop_from = np.vstack([np.zeros((1, 2))] + [path.points[-1:] for path in paths[:-1]])
    hop_to = np.vstack([path.points[:1] for path in paths])
    travel_deltas = hop_to - hop_from
    draw = float(np.sum(np.linalg.norm(draw_deltas, axis=1)))
    travel = float(np.sum(np.linalg.norm(travel_deltas, axis=1)))
    # M3/M5 each settle in firmware, followed by a G4 settle in the program.
    if float(motion.get("junction_deviation_mm", 0.0)) > 0:      # firmware JUNCTION_LOOKAHEAD 1
        drawing = _lookahead_seconds([path.points for path in paths], draw_feed, motion)
    else:
        drawing = _segment_seconds(draw_deltas, draw_feed, motion)
    seconds = (drawing
               + _segment_seconds(travel_deltas, rapid_feed, motion)
               + len(paths) * 4 * settle)
    return draw, travel, seconds / 60


def generate_gcode(paths, config, source_name="unknown", profile_name="full"):
    motion = config.get("motion", {})
    pen = config.get("pen", {})
    draw_feed = int(motion.get("draw_feed_rate", 3000))
    rapid_feed = int(motion.get("rapid_feed_rate", 5000))
    down = pen.get("down_command", "M3 S90")
    up = pen.get("up_command", "M5")
    dwell = float(pen.get("settle_time_ms", 150)) / 1000
    paths = [path for path in paths if len(path.points) >= 2]
    draw_distance, travel_distance, minutes = estimate_minutes(paths, config)

    lines = [
        "; ArtBot G-Code v3",
        f"; Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"; Source: {source_name}",
        f"; Profile: {profile_name}",
        f"; Paths: {len(paths)}",
        f"; Draw distance: {draw_distance / 1000:.1f} m",
        f"; Travel distance: {travel_distance / 1000:.1f} m",
        f"; Estimated minutes: {minutes:.1f}",
        "",
        "G21 ; millimetres",
        "G90 ; absolute positioning",
        f"{up} ; pen up",
        f"G4 P{dwell:.3f} ; settle",
        "",
    ]
    active_layer = None
    for index, path in enumerate(paths, 1):
        if path.layer != active_layer:
            lines.extend([f"; ===== Layer: {path.layer} =====", ""])
            active_layer = path.layer
        start = path.points[0]
        lines.append(f"; Path {index}/{len(paths)} source={path.source}")
        lines.append(f"G0 X{start[0]:.3f} Y{start[1]:.3f} F{rapid_feed} ; travel")
        lines.extend([down, f"G4 P{dwell:.3f} ; settle"])
        lines.extend(f"G1 X{x:.3f} Y{y:.3f} F{draw_feed}" for x, y in path.points[1:])
        lines.extend([up, f"G4 P{dwell:.3f} ; settle", ""])
    park = float(config.get("machine", {}).get("buffer_mm", 50))
    lines.extend(["; Park clear of the drawing", f"G0 X{park:.3f} Y{park:.3f} F{rapid_feed}", "M2 ; program end"])
    return "\n".join(lines) + "\n"

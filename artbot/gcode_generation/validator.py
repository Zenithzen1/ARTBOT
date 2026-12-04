"""Geometry and G-code safety validation."""

import math
import re

import numpy as np

_MOVE_RE = re.compile(r"^(G0|G1)\s+(.+)$")
_SUPPORTED = ("G0", "G1", "G4", "G21", "G90", "M2", "M3", "M5")


def _bounds(config):
    machine = config.get("machine", {})
    return float(machine.get("work_area_width_mm", 1700)), float(machine.get("work_area_height_mm", 1100))


def validate_paths(paths, config):
    width, height = _bounds(config)
    errors = []
    for index, path in enumerate(paths):
        if path.points.ndim != 2 or path.points.shape[1] != 2 or len(path.points) < 2:
            errors.append(f"path {index} has invalid shape")
            continue
        if not np.isfinite(path.points).all():
            errors.append(f"path {index} contains non-finite coordinates")
            continue
        xs, ys = path.points[:, 0], path.points[:, 1]
        if xs.min() < 0 or xs.max() > width or ys.min() < 0 or ys.max() > height:
            errors.append(f"path {index} exceeds machine bounds")
        if np.any(np.linalg.norm(np.diff(path.points, axis=0), axis=1) < 0.001):
            errors.append(f"path {index} contains zero-length segments")
    return errors


def validate_gcode(gcode, config):
    """Check pen state, units, positioning mode, bounds, and numeric sanity."""
    width, height = _bounds(config)
    errors = []
    pen_down = False
    units_set = absolute_set = False
    for line_number, raw in enumerate(gcode.splitlines(), 1):
        line = raw.split(";")[0].strip().upper()
        if not line:
            continue
        if not line.startswith(_SUPPORTED):
            errors.append(f"line {line_number}: unsupported command '{line}'")
            continue
        if line.startswith("G21"):
            units_set = True
        elif line.startswith("G90"):
            absolute_set = True
        elif line.startswith("M3"):
            pen_down = True
        elif line.startswith(("M5", "M2")):
            pen_down = False
        elif line.startswith(("G0", "G1")):
            if not (units_set and absolute_set):
                errors.append(f"line {line_number}: move before G21/G90 are declared")
            match = _MOVE_RE.match(line)
            if not match:
                errors.append(f"line {line_number}: malformed move")
                continue
            for token in match.group(2).split():
                if token[0] not in "XYF":
                    continue
                try:
                    value = float(token[1:])
                except ValueError:
                    errors.append(f"line {line_number}: invalid {token}")
                    continue
                if not math.isfinite(value):
                    errors.append(f"line {line_number}: non-finite value")
                elif token[0] == "X" and not 0 <= value <= width:
                    errors.append(f"line {line_number}: X{value} outside 0..{width:g} mm")
                elif token[0] == "Y" and not 0 <= value <= height:
                    errors.append(f"line {line_number}: Y{value} outside 0..{height:g} mm")
                elif token[0] == "F" and value <= 0:
                    errors.append(f"line {line_number}: non-positive feed rate")
            if match.group(1) == "G0" and pen_down:
                errors.append(f"line {line_number}: rapid move while pen is down")
            if match.group(1) == "G1" and not pen_down:
                errors.append(f"line {line_number}: draw move while pen is up")
    if pen_down:
        errors.append("program ends with pen down")
    return errors


def assert_valid(paths, gcode, config):
    errors = validate_paths(paths, config) + validate_gcode(gcode, config)
    if errors:
        raise ValueError("Validation failed:\n" + "\n".join(errors[:20]))

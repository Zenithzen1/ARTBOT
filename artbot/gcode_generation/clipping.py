"""Map pixel paths into the machine work area."""

import numpy as np

from artbot.model import VectorPath


def draw_scale(config):
    """processing.draw_scale: the share of the usable area the drawing fills (centred), 0 < s <= 1."""
    s = float((config.get("processing") or {}).get("draw_scale", 1.0))
    if not 0.0 < s <= 1.0:
        raise ValueError("processing.draw_scale must be in (0, 1]")
    return s


def scale_paths(paths, image_width, image_height, config):
    machine = config.get("machine", {})
    width = float(machine.get("work_area_width_mm", 1700))
    height = float(machine.get("work_area_height_mm", 1100))
    margin = float(machine.get("buffer_mm", 50))
    usable_width = max(1, width - 2 * margin)
    usable_height = max(1, height - 2 * margin)
    fill = draw_scale(config)
    scale = min(usable_width / image_width, usable_height / image_height) * fill
    offset_x = margin + (usable_width - image_width * scale) / 2
    offset_y = margin + (usable_height - image_height * scale) / 2
    result = []
    for path in paths:
        points = path.points.copy().astype(np.float64)
        points[:, 0] = points[:, 0] * scale + offset_x
        points[:, 1] = points[:, 1] * scale + offset_y
        points[:, 0] = np.clip(points[:, 0], margin, width - margin)
        points[:, 1] = np.clip(points[:, 1], margin, height - margin)
        if config.get("machine", {}).get("origin", "top-left") == "bottom-left":
            points[:, 1] = height - points[:, 1]
        result.append(path.copy(points))
    return result

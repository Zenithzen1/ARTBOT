"""Configuration loading with project-relative defaults."""

from pathlib import Path
from copy import deepcopy

import yaml


DEFAULT_CONFIG = {
    "machine": {
        "frame_width_mm": 1800,      # reference only
        "frame_height_mm": 1200,     # reference only
        "buffer_mm": 50,
        "work_area_width_mm": 1700,
        "work_area_height_mm": 1100,
        "origin": "top-left",
    },
    "motion": {
        "draw_feed_rate": 3000,
        "rapid_feed_rate": 5000,
        "accel_x_mm_s2": 200,
        "accel_y_mm_s2": 100,
        "start_speed_mm_s": 8,
        "junction_deviation_mm": 0.0,
        "max_junction_speed_mm_s": 20.0,
        "steps_per_mm": 80.0,        # reference only (firmware STEPS_PER_MM)
    },
    "pen": {"down_command": "M3 S90", "up_command": "M5", "settle_time_ms": 150},
    "processing": {
        "denoise": "auto",
        "denoise_min_noise": 1.5,
        "mode": "auto",
        "marker_mm": 2.0,
        "dedupe_overlap": 0.5,
        "graphic_ink_budget_m": 55,
        "photo_ink_budget_m": 90,
        "max_minutes": 60,
        "draw_scale": 1.0,
        "shrink_to_fit": "lineart",
        "simplify_mm": 0.3,
        "loop_overlap_mm": 1.5,
        "two_opt_passes": 2,
        "join_strokes": True,
        "join_max_mm": 10.0,
        "join_visible_mm": 0.5,
        "graphic_thin_mm": 5.0,
        "graphic_min_stroke_mm": 6.0,
        "photo_method": "ridges",
        "photo_line_detector": "steger",
        "photo_regions": True,
        "photo_min_stroke_mm": 12.0,
        "tone": "all",
        "tone_spacing_mm": 4.0,
        "tone_levels": [0.40, 0.58, 0.76],
        "tone_angles_deg": [135, 45, 0],
        "tone_zigzag": True,
        "tone_share": 0.4,
    },
}


def _merge(base, override):
    """Deep-merge override into base; empty YAML entries (None) keep the default."""
    result = deepcopy(base)
    for key, value in (override or {}).items():
        if value is None and key in result:
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path=None):
    """Defaults merged with a YAML file.

    path=None reads the repo's config/machine.yaml (defaults alone if it is
    missing); an explicit path that does not exist raises FileNotFoundError,
    so a mistyped --config never silently runs with the wrong machine.
    """
    if path is None:
        config_path = Path(__file__).resolve().parents[2] / "config" / "machine.yaml"
        if not config_path.is_file():
            return deepcopy(DEFAULT_CONFIG)
    else:
        config_path = Path(path)
        if not config_path.is_file():
            raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config must be a YAML mapping: {config_path}")
    return _merge(DEFAULT_CONFIG, loaded)

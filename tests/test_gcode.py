"""G-code generation, validation, ordering, and time-estimate tests."""

from pathlib import Path

import numpy as np
import pytest

from artbot.gcode_generation.generator import estimate_minutes, generate_gcode
from artbot.gcode_generation.path_sorting import sort_paths
from artbot.gcode_generation.validator import assert_valid, validate_gcode, validate_paths
from artbot.model import VectorPath
from artbot.utils.config_loader import DEFAULT_CONFIG

ROOT = Path(__file__).resolve().parents[1]
HEADER = "G21\nG90\nM5\n"


def _travel(paths):
    current, total = np.zeros(2), 0.0
    for path in paths:
        total += float(np.linalg.norm(path.points[0] - current))
        current = path.points[-1]
    return total


@pytest.mark.parametrize("body, message", [
    ("G0 X1800 Y10 F5000\n", "outside"),
    ("G0 X10 Y-1 F5000\n", "outside"),
    ("M3\nG4 P0.1\nM5\nG1 X10 Y10 F3000\n", "pen is up"),
    ("G0 X10 Y10 F0\n", "feed"),
    ("G28\n", "unsupported"),
])
def test_validator_rejects_unsafe_programs(body, message):
    errors = validate_gcode(HEADER + body + "M2\n", DEFAULT_CONFIG)
    assert any(message in error for error in errors), errors


def test_validator_requires_units_and_absolute_mode():
    errors = validate_gcode("M5\nG0 X10 Y10 F5000\nM2\n", DEFAULT_CONFIG)
    assert any("G21/G90" in error for error in errors)


def test_validator_rejects_program_ending_pen_down():
    assert validate_gcode(HEADER + "G0 X10 Y10\nM3\nG1 X20 Y10\n", DEFAULT_CONFIG)


def test_path_validation_catches_bounds_and_degenerate_segments():
    outside = VectorPath(np.array([[10.0, 10.0], [2000.0, 10.0]]), "geometry")
    repeated = VectorPath(np.array([[10.0, 10.0], [10.0, 10.0], [20.0, 10.0]]), "geometry")
    errors = validate_paths([outside, repeated], DEFAULT_CONFIG)
    assert any("bounds" in error for error in errors)
    assert any("zero-length" in error for error in errors)


def test_generated_program_is_valid_and_parks_inside_bounds():
    paths = [VectorPath(np.array([[100.0, 100.0], [300.0, 100.0], [300.0, 300.0]]), "geometry")]
    gcode = generate_gcode(paths, DEFAULT_CONFIG, "unit", "structure")
    assert_valid(paths, gcode, DEFAULT_CONFIG)
    assert gcode.rstrip().endswith("M2 ; program end")


@pytest.mark.parametrize("name", sorted(p.name for p in (ROOT / "firmware" / "gcode").glob("*.gcode")))
def test_demo_programs_are_valid(name):
    text = (ROOT / "firmware" / "gcode" / name).read_text(encoding="utf-8")
    assert not validate_gcode(text, DEFAULT_CONFIG)


def test_sorting_keeps_every_path_and_reduces_travel():
    rng = np.random.default_rng(3)
    paths = []
    for index in range(300):
        start = rng.uniform([60, 60], [1600, 1000])
        end = start + rng.normal(0, 15, 2)
        paths.append(VectorPath(np.vstack([start, end]), "geometry", source=str(index)))
    ordered = sort_paths(paths, preserve_layers=False)
    assert sorted(path.source for path in ordered) == sorted(path.source for path in paths)
    for path in ordered:
        original = paths[int(path.source)].points
        assert np.allclose(path.points, original) or np.allclose(path.points, original[::-1])
    assert _travel(ordered) < 0.1 * _travel(paths)


def test_sorting_respects_layer_order():
    make = lambda layer, x: VectorPath(np.array([[x, 100.0], [x + 10, 100.0]]), layer)
    ordered = sort_paths([make("text", 60), make("geometry", 900), make("detail_shadow", 70)])
    assert [path.layer for path in ordered] == ["geometry", "detail_shadow", "text"]


def test_time_estimate_accounts_for_acceleration():
    long_line = [VectorPath(np.array([[100.0, 100.0], [1100.0, 100.0]]), "geometry")]
    _, _, long_minutes = estimate_minutes(long_line, DEFAULT_CONFIG)
    # 1000 mm at 50 mm/s is 20 s; ramps add a little, so expect 20-25 s plus settle and travel.
    assert 20 / 60 < long_minutes < 30 / 60

    zigzag = np.array([[100.0 + i, 100.0 + (i % 2)] for i in range(1001)])
    _, _, zigzag_minutes = estimate_minutes([VectorPath(zigzag, "geometry")], DEFAULT_CONFIG)
    # 1000 tiny segments never reach cruise speed, so they must take far longer.
    assert zigzag_minutes > 3 * long_minutes


# ------------------------------------------------ corner look-ahead time model (firmware JUNCTION_LOOKAHEAD)
def _lookahead_config(dev, cap):
    import copy
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["motion"].update(junction_deviation_mm=dev, max_junction_speed_mm_s=cap)
    return config


def test_lookahead_off_by_default_and_capped_at_start_speed_matches_the_stop_model():
    rng = np.random.default_rng(3)
    paths = [VectorPath(np.cumsum(rng.normal(0, 3, (40, 2)), 0) + 400, "edge") for _ in range(10)]
    assert DEFAULT_CONFIG["motion"]["junction_deviation_mm"] == 0.0
    stop = estimate_minutes(paths, DEFAULT_CONFIG)[2]
    capped = estimate_minutes(paths, _lookahead_config(0.05, 8.0))[2]      # corners at START_SPEED_MM_S
    assert capped == pytest.approx(stop, rel=1e-9)
    assert estimate_minutes(paths, _lookahead_config(0.05, 20.0))[2] < stop


def test_lookahead_keeps_speed_on_a_straight_line_and_stops_on_a_reversal():
    straight = [VectorPath(np.stack([np.linspace(100, 400, 61), np.full(61, 100.0)], 1), "edge")]
    stop = estimate_minutes(straight, DEFAULT_CONFIG)[2]
    ahead = estimate_minutes(straight, _lookahead_config(0.05, 50.0))[2]
    assert ahead < 0.6 * stop
    zigzag = [VectorPath(np.array([[100.0, 100.0], [150.0, 100.0]] * 10), "edge")]   # full reversals
    assert estimate_minutes(zigzag, _lookahead_config(0.05, 50.0))[2] == pytest.approx(
        estimate_minutes(zigzag, DEFAULT_CONFIG)[2], rel=1e-9)

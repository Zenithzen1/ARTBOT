"""End-to-end pipeline tests on the bundled samples plus the pipeline's own helpers."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from artbot.gcode_generation.validator import validate_gcode
from artbot.model import VectorPath
from artbot.pipeline import (MEAN_STROKE_2MM, STROKES_PER_2MM, _drop_edge_huggers, _overlap_loops, build_outputs,
                             extract_paths)
from artbot.utils.config_loader import DEFAULT_CONFIG, load_config

REPO = Path(__file__).resolve().parents[1]
SAMPLES = {
    "campus_entrance.png": "photo",
    "campus_aerial.webp": "photo",
    "iitd_seal.jpg": "graphic",
    "iitd_logo.webp": "graphic",
}


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    """Each sample is converted once (the photo engine takes ~8 s per image)."""
    out = tmp_path_factory.mktemp("final")
    cache = {}

    def run(name):
        if name not in cache:
            cache[name] = build_outputs(REPO / "samples" / name, out, load_config())
        return cache[name]
    return run


@pytest.mark.parametrize("name", list(SAMPLES))
def test_sample_end_to_end(converted, name):
    config = load_config()
    result, outputs = converted(name)
    d = result.diagnostics
    assert d["mode"] == SAMPLES[name]
    assert all(outputs[k].is_file() for k in ("gcode", "report", "preview"))
    assert not validate_gcode(outputs["gcode"].read_text(encoding="utf-8"), config)
    assert json.loads(outputs["report"].read_text(encoding="utf-8"))["diagnostics"]["mode"] == d["mode"]

    machine = config["machine"]
    margin = machine["buffer_mm"]
    pts = np.vstack([p.points for p in result.paths])
    assert pts[:, 0].min() >= margin - 1e-6 and pts[:, 0].max() <= machine["work_area_width_mm"] - margin + 1e-6
    assert pts[:, 1].min() >= margin - 1e-6 and pts[:, 1].max() <= machine["work_area_height_mm"] - margin + 1e-6

    # acceptance gates
    marker = config["processing"]["marker_mm"]
    assert d["coverage_efficiency"] >= 0.95
    assert d["short_paths"] == 0 and d["short_path_mm"] == pytest.approx(2.5 * marker)
    assert d["est_minutes"] <= config["processing"]["max_minutes"]
    assert d["outline_ink_m"] <= config["processing"][f"{d['mode']}_ink_budget_m"] + 0.5
    if d["mode"] == "photo":                    # 400 strokes / 120 mm mean for a 2 mm marker
        assert d["counts"]["final"] <= STROKES_PER_2MM * 2.0 / marker
        assert d["mean_stroke_mm"] >= MEAN_STROKE_2MM * marker / 2.0
        assert abs(sum(d["polarity_share"].values()) - 1) < 0.01


def test_aerial_frame_is_cropped(converted):
    crop = converted("campus_aerial.webp")[0].diagnostics["crop"]
    assert crop["applied"] and (crop["x0"], crop["y0"]) == (17, 21)


def test_mode_override_and_bad_mode():
    bgr = np.full((200, 300, 3), 255, np.uint8)
    bgr[80:120, 50:250] = (0, 0, 200)
    config = load_config()
    config["processing"]["mode"] = "graphic"
    paths, box, d = extract_paths(bgr, config)
    assert d["mode"] == "graphic" and d["mode_source"] == "forced" and box == (0, 0, 300, 200)
    assert paths
    config["processing"]["mode"] = "sketch"
    with pytest.raises(ValueError):
        extract_paths(bgr, config)


def test_edge_hugging_strokes_are_dropped():
    along_top = VectorPath(np.array([[5.0, 2.0], [290.0, 3.0]]), "edge")
    inside = VectorPath(np.array([[50.0, 100.0], [250.0, 100.0]]), "edge")
    kept = _drop_edge_huggers([along_top, inside], 300, 200, mm_per_px=1.0)
    assert kept == [inside]


def test_closed_loops_overlap_their_start():
    square = np.array([[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]], float) + 100
    loop = VectorPath(square, "outline", closed=True)
    out = _overlap_loops([loop], 1.5)[0]
    assert np.allclose(out.points[:5], square)
    assert np.allclose(out.points[-1], [101.5, 100.0])
    assert np.all(np.linalg.norm(np.diff(out.points, axis=0), axis=1) > 0.01)


def test_config_processing_keys_match_defaults():
    with (REPO / "config" / "machine.yaml").open(encoding="utf-8") as handle:
        shipped = yaml.safe_load(handle)["processing"]
    assert set(shipped) == set(DEFAULT_CONFIG["processing"])
    assert "layers" not in DEFAULT_CONFIG and "regions" not in DEFAULT_CONFIG

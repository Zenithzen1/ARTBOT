"""Regression tests for the code-review / end-to-end robustness findings.

Each test reproduces one confirmed defect: hairlines erased by the graphic
median filter, ignored EXIF orientation, silent config fallbacks, unbounded
preview and graphic working sizes, plot time not capped, and raw tracebacks
from the command-line scripts.
"""

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from artbot.gcode_generation.generator import estimate_minutes
from artbot.image_processing import graphic
from artbot.image_processing.loading import load_image
from artbot.image_processing.postprocess import apply_budget
from artbot.image_processing.vectorize import polyline_length
from artbot.model import VectorPath
from artbot.pipeline import cap_minutes, extract_paths, render_preview
from artbot.utils.config_loader import DEFAULT_CONFIG, load_config

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(*args):
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=120)


def _ink_mm(paths, mm_per_px):
    return sum(polyline_length(p.points) for p in paths) * mm_per_px


# ------------------------------------------------ 1. graphic hairlines + frozen samples
def _hairline_logo(n):
    img = np.full((n, n, 3), 255, np.uint8)
    cv2.circle(img, (n // 2, n // 2), n // 3, (0, 0, 0), 1)                  # 1-px ring
    cv2.line(img, (n // 5, n // 5), (4 * n // 5, n // 5), (0, 0, 180), 1)    # 1-px red rule
    return img


@pytest.mark.parametrize("n", [400, 1000])
def test_graphic_keeps_one_pixel_lines(n):
    """The 3x3 median used to erase 1-px lines (0 paths at 1000 px, 31 mm at 400 px)."""
    paths, _, d = extract_paths(_hairline_logo(n), load_config())
    assert d["mode"] == "graphic"
    expected = (2 * np.pi * (n // 3) + 0.6 * n) * d["mm_per_px"]    # ring + rule, drawn once
    assert _ink_mm(paths, d["mm_per_px"]) > 0.8 * expected


def test_graphic_keeps_tiny_hairline_circle():
    img = np.full((20, 20, 3), 255, np.uint8)
    cv2.circle(img, (10, 10), 6, (0, 0, 0), 1)
    paths, _, d = extract_paths(img, load_config())
    assert d["mode"] == "graphic" and paths


@pytest.mark.parametrize("name, n_paths, ink_mm", [("iitd_seal.jpg", 50, 28544.7),
                                                   ("iitd_logo.webp", 89, 31186.4)])
def test_graphic_samples_are_frozen(name, n_paths, ink_mm):
    """The user signed off the logo/seal output at the 2 mm reference marker:
    the hairline fix, the marker scaling and the colour-edge pass (single-colour
    ink: skipped) must not change it."""
    config = copy.deepcopy(DEFAULT_CONFIG)          # marker_mm 2.0, graphic_thin_mm 5.0
    paths, _, d = extract_paths(load_image(SAMPLES / name), config)
    assert len(paths) == n_paths
    assert _ink_mm(paths, d["mm_per_px"]) == pytest.approx(ink_mm, abs=1.0)


# ------------------------------------------------ 2. EXIF orientation
def test_load_image_honours_exif_orientation(tmp_path):
    pil = pytest.importorskip("PIL.Image")
    stored = np.full((300, 600, 3), 255, np.uint8)
    stored[:, :100] = 0                                  # dark strip on the stored left edge
    image = pil.fromarray(stored)
    exif = image.getexif()
    exif[0x0112] = 6                                     # Orientation: rotate 90 CW to display
    path = tmp_path / "portrait.jpg"
    image.save(path, exif=exif.tobytes())
    bgr = load_image(path)
    assert bgr.shape == (600, 300, 3)                    # displayed upright as portrait
    assert bgr[:50].mean() < 60 and bgr[-50:].mean() > 200   # the strip is now on top


@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("mode, suffix", [("RGB", "jpg"), ("RGBA", "png"), ("RGBA", "webp"), ("LA", "png"), ("RGB", "tif")])
def test_load_image_matches_viewer_for_every_orientation(tmp_path, orientation, mode, suffix):
    pil = pytest.importorskip("PIL.Image")
    ops = pytest.importorskip("PIL.ImageOps")
    stored = np.full((300, 600, 3), 255, np.uint8)
    stored[:, :100] = 0                                  # asymmetric: dark strip on one side
    stored[:60, :] = 0
    image = pil.fromarray(stored).convert(mode)
    exif = image.getexif()
    exif[0x0112] = orientation
    path = tmp_path / f"o{orientation}.{suffix}"
    image.save(path, exif=exif.tobytes())
    with pil.open(path) as shown:
        want = np.asarray(ops.exif_transpose(shown).convert("RGB"))[:, :, ::-1]
    got = load_image(path)
    assert got.shape == want.shape
    assert np.abs(got.astype(int) - want.astype(int)).mean() < 8


# ------------------------------------------------ 3. config loading
def test_explicit_missing_config_raises():
    with pytest.raises(FileNotFoundError):
        load_config(ROOT / "config" / "does_not_exist.yaml")


@pytest.mark.parametrize("text", ["processing:\n", "processing:\n  photo_ink_budget_m:\n  mode:\n"])
def test_empty_yaml_values_keep_defaults(tmp_path, text):
    path = tmp_path / "partial.yaml"
    path.write_text(text, encoding="utf-8")
    config = load_config(path)
    assert config["processing"] == DEFAULT_CONFIG["processing"]
    bgr = np.full((120, 160, 3), 255, np.uint8)
    bgr[40:80, 30:130] = (0, 0, 200)
    assert extract_paths(bgr, config)[0]                 # used to crash on None


def test_machine_yaml_matches_defaults():
    with (ROOT / "config" / "machine.yaml").open(encoding="utf-8") as handle:
        shipped = yaml.safe_load(handle)
    assert set(shipped) == set(DEFAULT_CONFIG)
    for section in shipped:
        assert set(shipped[section]) == set(DEFAULT_CONFIG[section]), section
    assert load_config() == {k: {**DEFAULT_CONFIG[k], **shipped[k]} for k in DEFAULT_CONFIG}


@pytest.mark.parametrize("script, args", [
    ("convert", ["samples/iitd_seal.jpg", "--config", "nope.yaml"]),
    ("convert", ["samples/nope.png"]),
    ("validate", ["firmware/gcode/demo_square.gcode", "--config", "nope.yaml"]),
    ("simulate", ["firmware/gcode/demo_square.gcode", "--config", "nope.yaml"]),
    ("send_gcode", ["firmware/gcode/demo_square.gcode", "--config", "nope.yaml"]),
])
def test_scripts_report_missing_files_in_one_line(script, args):
    run = _run(ROOT / "scripts" / f"{script}.py", *args)
    assert run.returncode == 1
    assert "Traceback" not in run.stderr
    assert run.stderr.strip().startswith("Error:") and "nope" in run.stderr
    assert len(run.stderr.strip().splitlines()) == 1


def test_send_gcode_reports_unopenable_port(monkeypatch, capsys):
    send_gcode = _script("send_gcode")

    def refuse(*_args, **_kwargs):
        raise send_gcode.serial.SerialException("could not open port 'COM99'")

    monkeypatch.setattr(send_gcode.serial, "Serial", refuse)
    with pytest.raises(SystemExit) as stop:
        send_gcode.send(ROOT / "firmware" / "gcode" / "demo_square.gcode", "COM99", 115200, config=load_config())
    assert "Error: cannot open serial port COM99" in str(stop.value.code)


# ------------------------------------------------ 4. preview size
def test_preview_width_is_capped_for_thin_strips():
    row = np.zeros((1, 500, 3), np.uint8)
    preview = render_preview(row, [], load_config())
    assert preview.shape[0] == 900 and preview.shape[1] < 2400 + 12 + 1400 + 1


# ------------------------------------------------ 5. graphic working size
def test_graphic_working_size_is_capped(monkeypatch):
    seen = []
    real = graphic.ink_mask

    def spy(bgr, scale):
        mask = real(bgr, scale)
        seen.append(mask.shape)
        return mask

    monkeypatch.setattr(graphic, "ink_mask", spy)
    img = np.full((500, 6000, 3), 255, np.uint8)
    cv2.rectangle(img, (1000, 100), (5000, 400), (0, 0, 200), 40)
    paths = graphic.extract_graphic(img, 0.25)
    assert max(seen[0]) <= graphic.WORK_MAX_LONG
    pts = np.vstack([p.points for p in paths])               # still in source pixels
    assert pts[:, 0].min() == pytest.approx(980, abs=4) and pts[:, 0].max() == pytest.approx(5020, abs=4)


# ------------------------------------------------ 6. budgets and the plot-time cap
def test_budget_is_per_mode():
    config = load_config()
    config["processing"].update(mode="graphic", graphic_ink_budget_m=0.4, photo_ink_budget_m=77)
    bgr = np.full((200, 300, 3), 255, np.uint8)
    cv2.rectangle(bgr, (20, 20), (280, 180), (0, 0, 200), 6)
    cv2.circle(bgr, (150, 100), 50, (0, 0, 0), 6)
    paths, _, d = extract_paths(bgr, config)
    assert d["mode"] == "graphic" and d["ink_budget_m"] == 0.4
    assert _ink_mm(paths, d["mm_per_px"]) <= 400
    config["processing"]["mode"] = "photo"
    assert extract_paths(bgr, config)[2]["ink_budget_m"] == 77


def test_apply_budget_ranks_without_touching_inputs():
    paths = [VectorPath(np.array([[0.0, 10 * i], [300.0, 10 * i]]), "edge", metadata={"strength": 1 + i})
             for i in range(5)]
    kept = apply_budget(paths, 1.0, 1.0, 5)
    assert [p.metadata["rank"] for p in kept] == [2, 1, 0]
    assert all("rank" not in p.metadata for p in paths)


def _grid_paths(n=200):
    """n short strokes scattered over the board; rank 0 is the best."""
    rng = np.random.default_rng(7)
    out = []
    for i in range(n):
        a = rng.uniform([60, 60], [1600, 1000])
        out.append(VectorPath(np.array([a, a + [40.0, 0.0]]), "edge", metadata={"rank": i}))
    return out


def test_time_cap_drops_lowest_ranked_strokes():
    config = load_config()
    paths = _grid_paths()
    full = estimate_minutes(paths, config)[2]
    kept, info = cap_minutes(paths, config, full / 2)
    assert info["applied"] and info["dropped"] == len(paths) - len(kept) > 0
    assert estimate_minutes(kept, config)[2] <= full / 2
    ranks = sorted(p.metadata["rank"] for p in kept)
    assert ranks == list(range(len(kept)))                # the best strokes, no holes
    again, _ = cap_minutes(_grid_paths(), config, full / 2)
    assert [p.metadata["rank"] for p in again] == [p.metadata["rank"] for p in kept]


def test_time_cap_keeps_everything_when_it_fits_and_never_empties():
    config = load_config()
    paths = _grid_paths(20)
    kept, info = cap_minutes(paths, config, 1e6)
    assert kept is paths and not info["applied"]
    kept, info = cap_minutes(paths, config, 0.0)
    assert len(kept) == 1 and kept[0].metadata["rank"] == 0 and info["applied"]


def test_convert_budget_flag_and_gate_warnings(tmp_path):
    img = np.full((200, 300, 3), 255, np.uint8)
    cv2.rectangle(img, (20, 20), (280, 180), (0, 0, 200), 6)
    cv2.imwrite(str(tmp_path / "mark.png"), img)
    config = tmp_path / "tight.yaml"
    config.write_text("processing:\n  max_minutes: 0.5\n", encoding="utf-8")
    run = _run(ROOT / "scripts" / "convert.py", tmp_path / "mark.png", "-o", tmp_path,
               "--mode", "graphic", "--budget-m", "20", "--config", config)
    assert run.returncode == 0, run.stderr
    report = json.loads((tmp_path / "mark_report.json").read_text(encoding="utf-8"))
    d = report["diagnostics"]
    assert d["mode"] == "graphic" and d["ink_budget_m"] == 20
    assert d["counts"]["after_budget"] == 2                  # outer and inner outline
    assert d["time_cap"]["applied"] and d["time_cap"]["dropped"] == 1 and d["counts"]["final"] == 1
    assert "time cap dropped 1 strokes" in run.stdout
    assert "WARNING:  estimated plot time" in run.stdout     # one outline alone is still > 0.5 min

    convert = _script("convert")
    bad = {"est_minutes": 61.0, "coverage_efficiency": 0.9, "short_paths": 2, "short_path_mm": 5.0}
    warnings = convert.gate_warnings(bad, 60)
    assert len(warnings) == 3
    good = {"est_minutes": 30.0, "coverage_efficiency": 0.97, "short_paths": 0, "short_path_mm": 5.0}
    assert convert.gate_warnings(good, 60) == []
    empty = {"est_minutes": 0.0, "coverage_efficiency": 0.0, "short_paths": 0, "short_path_mm": 5.0,
             "counts": {"final": 0}}
    assert len(convert.gate_warnings(empty, 60)) == 1 and "nothing" in convert.gate_warnings(empty, 60)[0]

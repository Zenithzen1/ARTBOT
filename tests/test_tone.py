"""Tone layer: darkness map, hatching, zigzag chaining and the pipeline fit."""

import numpy as np
import pytest

from artbot.image_processing.tone import Hatcher, _runs, darkness_map, hatch
from artbot.pipeline import process_image
from artbot.utils.config_loader import load_config


def _config(**proc):
    config = load_config()
    config["processing"].update(proc)
    return config


def test_darkness_map_keeps_flat_images_flat():
    for value, expected in ((255, 0.0), (0, 1.0), (128, 0.5)):
        img = np.full((60, 80, 3), value, np.uint8)
        dark, f = darkness_map(img, 2.0, 4.0)
        assert f == pytest.approx(2.0)
        assert dark.shape == (120, 160)
        assert np.allclose(dark, expected, atol=0.08), (value, float(dark.mean()))


def test_darkness_map_stretches_contrast():
    img = np.full((100, 100, 3), 230, np.uint8)
    img[:, 50:] = 20                                    # light grey and near black: full range
    dark, _ = darkness_map(img, 1.0, 4.0)
    assert dark[:, :40].max() < 0.05 and dark[:, 60:].min() > 0.95
    img[:, 50:] = 170                                   # low contrast: stretched, but at most 2x
    dark, _ = darkness_map(img, 1.0, 4.0)
    step = float(dark[:, 60:].mean() - dark[:, :40].mean())
    assert 0.3 < step < 0.6


def test_runs_bridge_gaps_and_drop_dots():
    row = np.zeros(40, bool)
    row[2:10] = True
    row[12:20] = True           # 2-sample gap: bridged
    row[30:32] = True           # too short: dropped
    assert _runs(row, gap=2, min_len=4) == [(2, 19)]


def test_hatch_fills_a_square_with_one_zigzag():
    mask = np.zeros((100, 100), bool)
    mask[20:80, 20:80] = True
    lines = hatch(mask, 0.0, 5.0, zigzag=True)
    assert len(lines) == 1                              # the whole square in one pen-down
    pts = lines[0]
    assert pts[:, 0].min() >= 19 and pts[:, 0].max() <= 80
    ys = np.unique(np.round(pts[:, 1]))
    assert len(ys) == 12 and np.allclose(np.diff(ys), 5.0, atol=1)
    separate = hatch(mask, 0.0, 5.0, zigzag=False)
    assert len(separate) == 12


def test_hatch_does_not_zigzag_across_a_gap():
    mask = np.zeros((100, 100), bool)
    mask[20:80, 10:40] = True
    mask[20:80, 60:90] = True                           # two patches, 20 cells apart
    lines = hatch(mask, 0.0, 5.0, zigzag=True)
    assert len(lines) == 2
    for pts in lines:
        assert (pts[:, 0].max() < 45) or (pts[:, 0].min() > 55)


def test_darker_areas_get_more_layers():
    img = np.full((200, 300, 3), 255, np.uint8)
    img[:, 100:200] = 110
    img[:, 200:] = 0
    paths = Hatcher(img, 2.0, _config()).paths()
    levels = {"mid": set(), "dark": set()}
    for p in paths:
        x = p.points[:, 0]
        assert x.min() >= 95                             # nothing on the white third
        for name, (a, b) in (("mid", (110, 190)), ("dark", (210, 290))):
            if x.min() < b and x.max() > a:                 # the polyline spans into that band
                levels[name].add(p.metadata["tone_level"])
    assert levels["dark"] == {0, 1, 2} and 0 < len(levels["mid"]) < 3


def test_pipeline_draws_tone_after_outlines_within_the_cap():
    img = np.full((300, 400, 3), 235, np.uint8)
    yy, xx = np.mgrid[:300, :400]
    img[(yy - 150) ** 2 + (xx - 200) ** 2 < 90 ** 2] = 40           # a dark disc on a light ground
    img = (img.astype(np.int16) + np.random.default_rng(0).integers(-6, 7, img.shape)).clip(0, 255).astype(np.uint8)
    config = _config(mode="photo", max_minutes=20)
    d = process_image("disc.png", config, img).diagnostics
    assert d["tone"]["applied"] and d["tone"]["paths"] > 0
    assert d["est_minutes"] <= 20
    off = process_image("disc.png", _config(mode="photo", max_minutes=20, tone="off"), img).diagnostics
    assert off["tone"] == {"applied": False}


def test_bad_tone_settings_raise():
    img = np.full((50, 50, 3), 0, np.uint8)
    with pytest.raises(ValueError):
        Hatcher(img, 1.0, _config(tone_levels=[0.4, 0.6], tone_angles_deg=[45]))
    with pytest.raises(ValueError):
        process_image("x.png", _config(mode="photo", tone="sometimes"), img)


def test_yaml_off_turns_tone_off():
    img = np.full((120, 160, 3), 30, np.uint8)
    img[:, :80] = 230
    d = process_image("x.png", _config(mode="photo", tone=False), img).diagnostics      # YAML `tone: off`
    assert d["tone"] == {"applied": False}

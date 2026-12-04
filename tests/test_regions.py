"""Region rules: faces, person masks, scene kinds, texture ceiling, draw scale and shrink-to-fit."""

import copy
from pathlib import Path

import cv2
import numpy as np
import pytest

from artbot.gcode_generation.clipping import scale_paths
from artbot.image_processing import photo, regions
from artbot.image_processing.loading import board_scale, classify, crop_frame, load_image
from artbot.image_processing.vectorize import polyline_length
from artbot.model import VectorPath
from artbot.pipeline import process_image
from artbot.utils.config_loader import DEFAULT_CONFIG

EVAL = Path(__file__).resolve().parents[1] / "samples" / "eval"


# ------------------------------------------------ faces and the person around them
@pytest.mark.parametrize("name, n", [
    ("portrait_lincoln.jpg", 1),       # deep-set eyes in shadow: only the split-eye cascades see them
    ("portrait_ride.jpg", 1),          # two overlapping face boxes and a mission patch: one face
    ("portrait_glover.jpg", 1),
    ("night_town.jpg", 0),             # a "face" in a wall mural: no eye, rejected
    ("crowd_market.jpg", 0),           # crowd faces are too small to be the subject
])
def test_detect_faces(name, n):
    assert len(regions.detect_faces(crop_frame(load_image(EVAL / name))[0])) == n


def test_person_mask_separates_a_close_up_from_its_backdrop():
    bgr = crop_frame(load_image(EVAL / "portrait_lincoln.jpg"))[0]
    face = regions.detect_faces(bgr)[0]
    mask = regions.person_mask(bgr, face)
    assert 0.35 < mask.mean() < 0.8                       # used to be 1.0: the body box spanned the frame
    cx, cy = int((face[0] + face[2]) / 2), int((face[1] + face[3]) / 2)
    assert mask[cy, cx] and not mask[5, 5] and not mask[5, -5]


def test_box_helpers():
    assert regions.grow((10, 10, 20, 20), 0.5) == (5, 5, 25, 25)
    pts = np.array([[12.0, 12.0], [50.0, 50.0]])
    assert regions.share_in_boxes(pts, [(10, 10, 20, 20)]) == 0.5
    assert regions.share_in_boxes(pts, []) == 0.0


# ------------------------------------------------ scene kind and the texture ceiling
def _squiggle(x, y, rng, length=40):
    t = np.linspace(0, 1, 30)
    return np.stack([x + length * t, y + 4 * np.sin(t * 9 + rng.uniform(0, 6))], 1)


def _ripples(seed=0, n=400, size=400):
    rng = np.random.default_rng(seed)
    return [(_squiggle(*rng.uniform(0, size - 50, 2), rng), False, 1.0 + rng.uniform(), 4) for _ in range(n)]


def _long_lines(n=20, size=400):
    return [(np.array([[10.0, 10 + 18 * i], [390.0, 10 + 18 * i]]), False, 2.0, 4) for i in range(n)]


def test_scene_kind():
    assert photo.scene_kind(_ripples(), 1.0)[0] == "textured"
    assert photo.scene_kind(_long_lines(), 1.0)[0] == "structured"
    assert photo.scene_kind(_long_lines(), 1.0, faces=[(0, 0, 10, 10)])[0] == "portrait"


def test_texture_ceiling_caps_crowded_cells_and_spares_the_rest():
    strokes = _ripples() + _long_lines()
    kept = photo._thin_texture(strokes, (400, 400), 1.0)
    short = [st for st in kept if polyline_length(st[0]) < photo.TEX_SHORT_MM]
    assert len(short) < 0.25 * 400                                    # ripples thinned to a suggestion
    assert sum(polyline_length(st[0]) >= photo.TEX_SHORT_MM for st in kept) == 20   # long lines untouched
    protected = photo._thin_texture(strokes, (400, 400), 1.0, protect=[(-20, -20, 420, 420)])
    assert len(protected) == len(strokes)                             # a portrait face is never thinned


# ------------------------------------------------ draw scale and shrink-to-fit
def test_draw_scale_shrinks_and_centres_the_drawing():
    config = copy.deepcopy(DEFAULT_CONFIG)
    full = board_scale(400, 200, config)
    config["processing"]["draw_scale"] = 0.5
    assert board_scale(400, 200, config) == pytest.approx(0.5 * full)
    path = VectorPath(np.array([[0.0, 0.0], [399.0, 199.0]]), "edge")
    p = scale_paths([path], 400, 200, config)[0].points
    m = config["machine"]
    assert np.allclose(p.mean(0), [m["work_area_width_mm"] / 2, m["work_area_height_mm"] / 2], atol=3)
    config["processing"]["draw_scale"] = 1.5
    with pytest.raises(ValueError):
        board_scale(400, 200, config)


def test_shrink_to_fit_keeps_every_stroke():
    img = np.full((300, 400, 3), 255, np.uint8)
    for y in range(30, 280, 25):
        cv2.line(img, (20, y), (380, y), (0, 0, 0), 2)
    config = copy.deepcopy(DEFAULT_CONFIG)
    proc = config["processing"]
    proc.update(mode="graphic", graphic_ink_budget_m=15.0)
    proc["shrink_to_fit"] = "never"
    dropped = process_image("lines.png", config, img).diagnostics
    assert dropped["counts"]["after_budget"] < dropped["counts"]["after_dedupe"]
    proc["shrink_to_fit"] = "always"
    fit = process_image("lines.png", config, img).diagnostics
    assert fit["fit"]["draw_scale"] < 1.0 and fit["fit"]["passes"] >= 2
    assert fit["counts"]["after_budget"] == fit["counts"]["after_dedupe"]
    assert fit["outline_ink_m"] <= 15.0 + 0.5           # the budget is for outlines; tone hatching comes on top


def test_lineart_flag():
    assert classify(crop_frame(load_image(EVAL / "lineart_durer_rhino.jpg"))[0])[1]["lineart"]
    assert not classify(crop_frame(load_image(EVAL / "logo_nasa.png"))[0])[1]["lineart"]


def test_graphic_outline_loses_its_run_along_the_image_border():
    from artbot.pipeline import _cut_border_runs
    from artbot.image_processing.vectorize import polyline_length
    # a fill touching the bottom edge: its outline's bottom side is the image border
    loop = np.array([[50, 299], [50, 200], [350, 200], [350, 299], [50, 299]], float)
    path = VectorPath(loop, "outline", closed=True)
    out = _cut_border_runs([path], 400, 300, 1.0, 6.0)
    assert len(out) == 1 and not out[0].closed
    assert polyline_length(out[0].points) == pytest.approx(99 + 300 + 99, abs=1)
    inner = VectorPath(np.array([[50, 250], [50, 200], [350, 200], [350, 250], [50, 250]], float), "outline", closed=True)
    assert _cut_border_runs([inner], 400, 300, 1.0, 6.0)[0] is inner          # nowhere near the border

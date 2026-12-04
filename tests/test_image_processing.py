"""Loading, frame crop, classifier, skeleton vectoriser and post-pass tests."""

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage.morphology import skeletonize

from artbot.image_processing.loading import board_scale, classify, crop_frame, load_image
from artbot.image_processing.postprocess import apply_budget, dedupe_marker_width, simplify_mm
from artbot.image_processing.vectorize import (
    is_closed, polyline_length, smooth_polyline, trace_skeleton, wiggle)
from artbot.model import VectorPath
from artbot.utils.config_loader import DEFAULT_CONFIG

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"


def _canvas(size=120):
    return np.zeros((size, size), np.uint8)


def _straightness(points):
    """Max distance of the points from the chord between the ends."""
    a, b = points[0], points[-1]
    d = (b - a) / np.linalg.norm(b - a)
    rel = points - a
    return float(np.max(np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])))


# ---------------------------------------------------------------- loading
def test_load_composites_alpha_over_white(tmp_path):
    rgba = np.zeros((20, 20, 4), np.uint8)
    rgba[:, :, 2] = 255                 # red everywhere ...
    rgba[5:15, 5:15, 3] = 255           # ... but only the centre is opaque
    path = tmp_path / "logo.png"
    cv2.imwrite(str(path), rgba)
    bgr = load_image(path)
    assert bgr.shape == (20, 20, 3) and bgr.dtype == np.uint8
    assert (bgr[0, 0] == 255).all()                      # transparent -> white
    assert tuple(bgr[10, 10]) == (0, 0, 255)             # opaque keeps its colour


def test_load_grayscale_and_missing(tmp_path):
    path = tmp_path / "grey.png"
    cv2.imwrite(str(path), np.full((8, 9), 77, np.uint8))
    assert load_image(path).shape == (8, 9, 3)
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "nope.png")


def test_crop_frame_removes_plain_border():
    rng = np.random.default_rng(0)
    photo = rng.integers(0, 200, (200, 300, 3), dtype=np.uint8)
    framed = cv2.copyMakeBorder(photo, 10, 12, 8, 9, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cropped, (x0, y0) = crop_frame(framed)
    assert (x0, y0) == (8 + 3, 10 + 3)
    assert cropped.shape[:2] == (200 - 6, 300 - 6)
    assert (cropped < 250).any(axis=2).mean() > 0.95     # no white frame left


def test_crop_frame_keeps_unframed_images():
    rng = np.random.default_rng(1)
    photo = rng.integers(0, 255, (150, 200, 3), dtype=np.uint8)
    assert crop_frame(photo)[1] == (0, 0) and crop_frame(photo)[0].shape == photo.shape
    # a graphic with a white margin around a small mark is not a frame
    logo = np.full((200, 200, 3), 255, np.uint8)
    cv2.circle(logo, (100, 100), 60, (0, 0, 200), 6)
    cropped, offset = crop_frame(logo)
    assert offset == (0, 0) and cropped.shape == logo.shape


def test_crop_frame_on_samples():
    _, offset = crop_frame(load_image(SAMPLES / "campus_aerial.webp"))
    assert offset[0] > 10 and offset[1] > 10
    for name in ("campus_entrance.png", "iitd_seal.jpg", "iitd_logo.webp"):
        image = load_image(SAMPLES / name)
        cropped, offset = crop_frame(image)
        assert offset == (0, 0) and cropped.shape == image.shape, name


@pytest.mark.parametrize("name, kind", [
    ("iitd_seal.jpg", "graphic"),
    ("iitd_logo.webp", "graphic"),
    ("campus_entrance.png", "photo"),
    ("campus_aerial.webp", "photo"),
])
def test_classifier_on_samples(name, kind):
    image, _ = crop_frame(load_image(SAMPLES / name))
    found, stats = classify(image)
    assert found == kind, stats
    assert {"palette_fit", "border_spread"} <= set(stats)


def test_board_scale_matches_scale_paths():
    from artbot.gcode_generation.clipping import scale_paths
    s = board_scale(400, 100, DEFAULT_CONFIG)
    path = VectorPath(np.array([[0.0, 0.0], [400.0, 0.0]]), "edge")
    scaled = scale_paths([path], 400, 100, DEFAULT_CONFIG)[0].points
    assert np.isclose(scaled[1, 0] - scaled[0, 0], 400 * s)


# ------------------------------------------------------------- vectoriser
def test_trace_line():
    img = _canvas()
    cv2.line(img, (10, 60), (110, 60), 1, 1)
    paths = trace_skeleton(img > 0)
    assert len(paths) == 1
    assert np.isclose(polyline_length(paths[0]), 100, atol=1)
    assert not is_closed(paths[0])


def test_trace_l_shape_is_one_stroke():
    img = _canvas()
    cv2.line(img, (20, 10), (20, 100), 1, 1)
    cv2.line(img, (20, 100), (100, 100), 1, 1)
    paths = trace_skeleton(img > 0)
    assert len(paths) == 1
    assert polyline_length(paths[0]) > 165


def test_trace_plus_gives_two_straight_strokes():
    img = _canvas()
    cv2.line(img, (10, 60), (110, 60), 1, 1)
    cv2.line(img, (60, 10), (60, 110), 1, 1)
    paths = trace_skeleton(img > 0)
    assert len(paths) == 2
    for p in paths:
        assert polyline_length(p) > 95
        assert _straightness(p) < 1.0                    # straight through the junction
    horizontal = [p for p in paths if np.allclose(p[:, 1], 60)]
    vertical = [p for p in paths if np.allclose(p[:, 0], 60)]
    assert len(horizontal) == 1 and len(vertical) == 1


def test_trace_circle_is_one_closed_loop():
    img = _canvas()
    cv2.circle(img, (60, 60), 40, 1, 2)
    paths = trace_skeleton(skeletonize(img > 0))
    assert len(paths) == 1
    assert is_closed(paths[0])
    assert np.isclose(polyline_length(paths[0]), 2 * np.pi * 40, rtol=0.1)


def test_trace_bridges_small_aligned_gap():
    img = _canvas()
    cv2.line(img, (10, 60), (50, 60), 1, 1)
    cv2.line(img, (56, 60), (110, 60), 1, 1)             # 5 px of empty pixels
    paths = trace_skeleton(img > 0)
    assert len(paths) == 1
    assert np.isclose(polyline_length(paths[0]), 100, atol=1)


def test_trace_prunes_spurs_and_visits_each_pixel_once():
    img = _canvas()
    cv2.line(img, (10, 60), (110, 60), 1, 1)
    cv2.line(img, (60, 60), (60, 54), 1, 1)              # 6 px spur
    paths = trace_skeleton(img > 0)
    assert len(paths) == 1 and _straightness(paths[0]) < 1.0
    img = _canvas()
    cv2.line(img, (10, 60), (110, 60), 1, 1)
    cv2.line(img, (60, 60), (60, 10), 1, 1)              # T junction: bar + stem
    paths = trace_skeleton(img > 0)
    pixels = np.vstack([np.round(p).astype(int) for p in paths])
    unique = {tuple(q) for q in pixels}
    assert len(pixels) - len(unique) <= 2                # only the shared junction point


def test_trace_is_fast_on_large_skeleton():
    image = cv2.resize(load_image(SAMPLES / "campus_entrance.png"), (1400, 884))
    edges = cv2.Canny(cv2.GaussianBlur(image, (0, 0), 1.5), 30, 90)
    skel = skeletonize(edges > 0)
    started = time.perf_counter()
    paths = trace_skeleton(skel)
    assert time.perf_counter() - started < 1.0
    assert len(paths) > 50


def test_smooth_and_wiggle():
    t = np.linspace(0, 2 * np.pi, 400)
    circle = np.stack([50 + 30 * np.cos(t), 50 + 30 * np.sin(t)], 1)
    smoothed = smooth_polyline(circle, 2.0, closed=True)
    assert is_closed(smoothed)
    assert np.allclose(np.linalg.norm(smoothed - 50, axis=1), 30, atol=0.2)
    stairs = np.array([[i // 2 + i % 2, i // 2] for i in range(60)], float)
    smooth = smooth_polyline(stairs, 2.0, closed=False)
    assert np.allclose(smooth[[0, -1]], stairs[[0, -1]])
    assert wiggle(smooth, 4) < wiggle(stairs, 1)
    assert wiggle(np.array([[0, 0], [100, 0.0]]), 4) == 0.0


# --------------------------------------------------------------- post-pass
def _vp(points, strength=1.0, closed=False):
    return VectorPath(np.asarray(points, float), "edge", closed=closed, metadata={"strength": strength})


def test_simplify_keeps_closing_segment_of_circle():
    t = np.linspace(0, 2 * np.pi, 200)
    pts = np.stack([500 + 100 * np.cos(t), 400 + 100 * np.sin(t)], 1)
    pts[-1] = pts[0]
    out = simplify_mm([_vp(pts, closed=True)], 0.3)[0]
    assert out.closed
    assert np.array_equal(out.points[0], out.points[-1])
    longest = np.max(np.linalg.norm(np.diff(out.points, axis=0), axis=1))
    assert longest < 20                                   # no seam gap
    assert np.isclose(polyline_length(out.points), 2 * np.pi * 100, rtol=0.01)


def test_simplify_open_drops_zero_length_segments():
    out = simplify_mm([_vp([[0, 0], [0, 0], [10, 0], [20, 0.05], [30, 0]])], 0.3)[0]
    assert len(out.points) == 2 and not out.closed


def test_dedupe_drops_exact_duplicate():
    line = [[10, 10], [200, 10]]
    paths = [_vp(line, 2.0), _vp(line, 1.0), _vp([[10, 80], [200, 80]], 0.5)]
    kept = dedupe_marker_width(paths, mm_per_px=1.0)
    assert len(kept) == 2
    assert kept[0].metadata["strength"] == 2.0           # most salient copy survives


def test_budget_respects_limit_and_min_length():
    paths = [_vp([[0, i * 10], [300, i * 10]], strength=1 + i) for i in range(10)]
    paths.append(_vp([[0, 500], [3, 500]], strength=100))  # too short
    kept = apply_budget(paths, mm_per_px=1.0, budget_m=1.0, min_length_mm=5)
    total = sum(polyline_length(p.points) for p in kept)
    assert total <= 1000 and len(kept) == 3
    assert sorted(p.metadata["strength"] for p in kept) == [8, 9, 10]


# =========================================================== graphic branch
# (owned by the graphic agent; tests for artbot/image_processing/graphic.py)
from artbot.image_processing.graphic import extract_graphic  # noqa: E402

RED = (30, 20, 220)


def _ring(thickness, size=400, radius=120):
    img = np.full((size, size, 3), 255, np.uint8)
    cv2.circle(img, (size // 2, size // 2), radius, RED, thickness, cv2.LINE_AA)
    return img


def _ink_mm(paths, mm_per_px):
    return sum(polyline_length(p.points) for p in paths) * mm_per_px


def test_graphic_thick_ring_gives_two_closed_outlines():
    paths = extract_graphic(_ring(12), 1.0, DEFAULT_CONFIG)       # 12 mm band
    assert [p.layer for p in paths] == ["outline", "outline"]
    assert all(p.closed and is_closed(p.points) for p in paths)
    lengths = sorted(polyline_length(p.points) for p in paths)
    assert lengths[0] == pytest.approx(2 * np.pi * 114, rel=0.03)  # inner edge
    assert lengths[1] == pytest.approx(2 * np.pi * 126, rel=0.03)  # outer edge


def test_graphic_thin_ring_gives_one_centerline():
    paths = extract_graphic(_ring(2), 1.0, DEFAULT_CONFIG)        # ~2 mm band
    assert len(paths) == 1
    ring = paths[0]
    assert ring.layer == "centerline" and ring.closed and is_closed(ring.points)
    assert polyline_length(ring.points) == pytest.approx(2 * np.pi * 120, rel=0.03)
    radius = np.linalg.norm(ring.points - 200, axis=1)
    assert np.abs(radius - 120).max() < 1.5                       # drawn down the middle


def test_graphic_drops_specks_and_short_fragments():
    img = np.full((400, 400, 3), 255, np.uint8)
    cv2.circle(img, (100, 100), 1, RED, -1)                       # speck < 3 mm^2
    cv2.line(img, (300, 300), (304, 300), RED, 2)                 # 4 mm hairline dash
    cv2.rectangle(img, (150, 150), (250, 250), RED, -1)           # a real shape
    paths = extract_graphic(img, 1.0, DEFAULT_CONFIG)
    assert len(paths) == 1 and paths[0].layer == "outline"


def test_graphic_letter_hole_is_kept():
    img = np.full((300, 300, 3), 255, np.uint8)
    cv2.putText(img, "O", (60, 240), cv2.FONT_HERSHEY_SIMPLEX, 7, RED, 30)
    paths = extract_graphic(img, 1.0, DEFAULT_CONFIG)
    assert sum(p.layer == "outline" for p in paths) == 2          # outer edge + hole


@pytest.mark.parametrize("image", ["synthetic", "iitd_logo.webp"])
def test_graphic_is_invariant_to_negative(image):
    if image == "synthetic":
        bgr = _ring(12)
        cv2.circle(bgr, (200, 200), 60, RED, 2, cv2.LINE_AA)
        cv2.putText(bgr, "A", (170, 230), cv2.FONT_HERSHEY_SIMPLEX, 3, RED, 12)
    else:
        bgr, _ = crop_frame(load_image(SAMPLES / image))
    mm = board_scale(bgr.shape[1], bgr.shape[0], DEFAULT_CONFIG)
    pos = extract_graphic(bgr, mm, DEFAULT_CONFIG)
    neg = extract_graphic(255 - bgr, mm, DEFAULT_CONFIG)
    assert pos and abs(len(neg) - len(pos)) <= max(1, 0.05 * len(pos))
    assert _ink_mm(neg, mm) == pytest.approx(_ink_mm(pos, mm), rel=0.05)


# ------------------------------------------------ router: shading gives a photo away
EVAL = Path(__file__).resolve().parents[1] / "samples" / "eval"


@pytest.mark.parametrize("name, kind", [
    ("portrait_curie.jpg", "photo"),          # B/W portrait on a dark backdrop: few greys, plain border
    ("building_speyer.jpg", "photo"),         # close-up of a stone wall: few colours, plain border
    ("seal_us_great_seal.png", "graphic"),    # flat colour seal running to the image edge
    ("lineart_durer_rhino.jpg", "graphic"),   # engraving: shading between dense sharp hatching
    ("portrait_lincoln.jpg", "photo"),
])
def test_router_on_the_images_it_used_to_misroute(name, kind):
    found, stats = classify(crop_frame(load_image(EVAL / name))[0])
    assert found == kind, stats


def test_router_flat_logo_is_a_graphic():
    logo = np.full((300, 300, 3), 255, np.uint8)
    cv2.circle(logo, (150, 150), 100, (160, 60, 20), -1)
    cv2.putText(logo, "AB", (95, 175), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 8)
    kind, st = classify(logo)
    assert kind == "graphic" and st["ramp"] < 0.15


# ------------------------------------------------ graphic: boundaries between ink colours
def _two_colour_logo():
    img = np.full((400, 400, 3), 255, np.uint8)
    cv2.circle(img, (200, 200), 150, (150, 60, 10), -1)                 # blue disc
    pts = np.array([[60, 260], [340, 120], [350, 150], [70, 290]], np.int32)
    cv2.fillPoly(img, [pts], (40, 50, 230))                              # red band across it
    return img


def test_colour_boundaries_inside_the_ink_are_drawn():
    img = _two_colour_logo()
    paths = extract_graphic(img, 1.0, DEFAULT_CONFIG)
    inner = [p for p in paths if p.layer == "colour_edge"]
    assert len(inner) >= 2                       # both long sides of the band inside the disc
    for p in inner:                              # ...and nowhere near the white background
        r = np.linalg.norm(p.points - 200, axis=1)
        assert r.max() < 150


def test_single_colour_ink_gets_no_colour_edges():
    img = _two_colour_logo()
    img[np.all(img == (40, 50, 230), axis=2)] = (150, 60, 10)            # band now the disc's colour
    assert not [p for p in extract_graphic(img, 1.0, DEFAULT_CONFIG) if p.layer == "colour_edge"]


def test_finer_marker_keeps_thinner_ink_as_outlines():
    img = np.full((200, 400, 3), 255, np.uint8)
    img[90:94, 40:360] = (30, 30, 30)            # 4 px = 4 mm at 1 mm/px
    coarse = extract_graphic(img, 1.0, {"processing": {"marker_mm": 2.0, "graphic_thin_mm": 5.0}})
    fine = extract_graphic(img, 1.0, {"processing": {"marker_mm": 1.0, "graphic_thin_mm": 2.5}})
    assert [p.layer for p in coarse] == ["centerline"]
    assert [p.layer for p in fine] == ["outline"]

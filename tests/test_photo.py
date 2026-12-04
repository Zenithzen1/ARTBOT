"""Photo branch: polarity labelling, layers, coordinates and both engines."""

import cv2
import numpy as np
import pytest

from skimage.morphology import skeletonize

from artbot.image_processing import photo
from artbot.image_processing.photo import extract_photo
from artbot.image_processing.vectorize import is_closed, polyline_length, trace_skeleton

MM_PER_PX = 1.25           # work resolution = source resolution (fast)


def _canvas(value=140):
    return np.full((240, 320, 3), value, np.uint8)


def _main(paths):
    assert paths, "no strokes found"
    return max(paths, key=lambda p: polyline_length(p.points))


def test_bright_bar_is_one_p1_plus_centreline():
    img = _canvas()
    img[119:122, 30:290] = 235                     # 3 px = 3.75 mm: narrower than W_OUTLINE_BRIGHT_MM
    best = _main(extract_photo(img, MM_PER_PX))
    assert best.layer == "line" and best.metadata["polarity"] == "P1+"
    assert np.allclose(best.points[:, 1], 120, atol=2.0)
    assert polyline_length(best.points) > 200


def test_dark_bar_is_p1_minus():
    img = _canvas()
    cv2.line(img, (160, 25), (160, 215), (40, 40, 40), 3)
    best = _main(extract_photo(img, MM_PER_PX))
    assert best.layer == "line" and best.metadata["polarity"] == "P1-"
    assert np.allclose(best.points[:, 0], 160, atol=2.0)


def test_step_edge_is_polarity_free_edge():
    img = _canvas(60)
    img[:, 160:] = 200
    paths = extract_photo(img, MM_PER_PX)
    best = _main(paths)
    assert best.layer == "edge" and best.metadata["polarity"] == "edge"
    assert np.allclose(best.points[:, 0], 159.5, atol=2.0)
    # one stroke per edge: nothing parallel to it
    assert sum(abs(np.median(p.points[:, 0]) - 159.5) < 6 for p in paths) == 1


def test_ring_is_closed_and_every_path_has_strength():
    img = _canvas(220)
    cv2.circle(img, (160, 120), 70, (30, 30, 30), 3)
    paths = extract_photo(img, MM_PER_PX)
    best = _main(paths)
    assert best.closed and np.allclose(best.points[0], best.points[-1])
    assert polyline_length(best.points) == pytest.approx(2 * np.pi * 70, rel=0.05)
    assert all(p.metadata["strength"] > 0 for p in paths)


@pytest.mark.parametrize("method", ["ridges", "structure"])
def test_paths_stay_inside_source_image(method):
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), (0, 0), 1.0)
    cv2.rectangle(img, (60, 50), (260, 190), (250, 250, 250), 4)
    paths = extract_photo(img, MM_PER_PX, method=method)
    assert paths
    for p in paths:
        assert p.points.min() >= -1 and (p.points.max(0) <= [320, 240]).all()
        assert p.metadata["method"] == method


def test_blank_image_and_bad_method():
    assert extract_photo(_canvas(), MM_PER_PX) == []
    assert extract_photo(_canvas(), MM_PER_PX, method="structure") == []
    with pytest.raises(ValueError):
        extract_photo(_canvas(), MM_PER_PX, method="nope")


def test_upscaled_image_keeps_pixel_centres():
    # mm_per_px 5 -> the work image is 4x the source; the step between x = 39
    # and x = 40 must come back at 39.5, not shifted by (1 - 1/4) / 2 px
    img = np.full((60, 80, 3), 200, np.uint8)
    img[:, 40:] = 60
    best = _main(extract_photo(img, 5.0))
    assert abs(np.median(best.points[:, 0]) - 39.5) < 0.25


def test_dashed_line_is_not_joined_across_its_gaps():
    img = np.full((200, 400, 3), 110, np.uint8)
    for x in range(20, 380, 60):
        cv2.rectangle(img, (x, 97), (x + 34, 103), (245, 245, 245), -1)
    paths = extract_photo(img, MM_PER_PX)
    assert len(paths) == 6
    # 7 px (8.75 mm) bright dashes are outlined, each on its own: none spans a gap
    assert all(np.ptp(p.points[:, 0]) < 45 for p in paths)


def test_faint_coffer_grid_is_drawn_cell_by_cell():
    # cream coffers between white ribs, a few dE apart (the entrance canopy)
    img = np.full((300, 400, 3), (235, 238, 240), np.uint8)
    for y in range(40, 260, 30):
        for x in range(40, 360, 30):
            cv2.rectangle(img, (x + 4, y + 4), (x + 26, y + 26), (190, 215, 228), -1)
    paths = extract_photo(img, MM_PER_PX)
    assert sum(p.closed for p in paths) >= 80          # 88 cells
    # one outline per cell, never a second one beside it
    assert sum(polyline_length(p.points) for p in paths) < 88 * 4 * 22 * 1.15


def test_edges_without_any_line_do_not_wrap_the_flank_veto():
    # no ridge line at all: the flank veto is empty and must not reach the
    # top-left corner through wrapped distance-transform indices
    img = np.full((240, 320, 3), 200, np.uint8)
    cv2.rectangle(img, (12, 12), (120, 90), (60, 60, 60), -1)
    best = _main(extract_photo(img, MM_PER_PX))
    assert best.closed and polyline_length(best.points) > 0.9 * 2 * (108 + 78)
    assert np.allclose(best.points.min(0), 11.5, atol=1.0)


@pytest.mark.parametrize("width", [4, 6, 10])
def test_wide_bright_bar_is_outlined_not_drawn_as_its_negative(width):
    """A bright bar wider than W_OUTLINE_BRIGHT_MM is drawn as its outline; one
    dark centreline would be the bar's negative (report section 2.4)."""
    img = _canvas()
    img[120 - width // 2:120 - width // 2 + width, 30:290] = 235
    paths = extract_photo(img, MM_PER_PX)
    best = _main(paths)
    assert best.layer == "edge" and best.closed
    assert np.ptp(best.points[:, 1]) == pytest.approx(width, abs=1.5)
    old = _main(extract_photo(img, MM_PER_PX, {"processing": {"photo_line_detector": "kernel"}}))
    assert old.layer == "line" and old.metadata["polarity"] == "P1+"       # the previous behaviour


@pytest.mark.parametrize("width, outlined", [(3, False), (6, False), (10, True)])
def test_dark_bars_stay_centrelines_longer_than_bright_ones(width, outlined):
    img = _canvas()
    img[120 - width // 2:120 - width // 2 + width, 30:290] = 30
    best = _main(extract_photo(img, MM_PER_PX))
    if outlined:
        assert best.layer == "edge" and best.closed
    else:
        assert best.layer == "line" and best.metadata["polarity"] == "P1-"
        assert np.allclose(best.points[:, 1], 120 - (width % 2 == 0) * 0.5, atol=1.0)


def test_steger_rejects_the_flank_lobes_of_a_step_edge():
    img = _canvas(60)
    img[:, 160:] = 200
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    p1, _ = photo._colour_axes(lab)
    bright, dark = photo._line_filter(np.ascontiguousarray(p1), steger=True)
    kb, kd = photo._line_filter(np.ascontiguousarray(p1), steger=False)
    # beyond 2 px from the edge (x = 159.5) the flank lobes are slopes, not line centres
    far = np.r_[0:157, 163:320]
    assert bright[0][:, far].sum() < 0.3 * kb[0][:, far].sum()
    assert dark[0][:, far].sum() < 0.3 * kd[0][:, far].sum()


def test_marker_width_scales_the_detail():
    """A finer marker resolves smaller detail: 16 mm dashes are under the 25 mm
    minimum stroke of a 2 mm marker but over the 12.5 mm of a 1 mm one."""
    img = np.full((200, 400, 3), 225, np.uint8)
    for x in range(30, 380, 70):
        img[99:102, x:x + 32] = 40                                   # 3 px x 32 px at 0.5 mm/px
    fine = extract_photo(img, 0.5, {"processing": {"marker_mm": 1.0}})
    coarse = extract_photo(img, 0.5, {"processing": {"marker_mm": 2.0}})
    assert len(fine) == 5 and not coarse


@pytest.mark.parametrize("radius", [6, 10, 16])
def test_small_rings_are_kept(radius):
    """A pupil-sized ring turns one way all round: it is a shape, not texture.
    (The old wiggle test dropped every loop of radius under 12.5 mm.)"""
    img = np.full((200, 400, 3), 225, np.uint8)
    for x in range(40, 380, 80):
        cv2.circle(img, (x, 100), radius, (40, 40, 40), 2, cv2.LINE_AA)
    paths = extract_photo(img, 1.0, {"processing": {"marker_mm": 1.0}})
    assert sum(p.closed for p in paths) == 5
    q = np.stack([50 + radius * np.cos(np.linspace(0, 2 * np.pi, 200)),
                  50 + radius * np.sin(np.linspace(0, 2 * np.pi, 200))], 1)
    assert photo._loop_zigzag(q, 3.0) < 0.01


def test_shallow_arc_is_not_straightened():
    t = np.linspace(-1, 1, 201)
    arc = np.stack([100 * t + 100, 50 + 2.0 * (1 - t * t)], 1)        # 2 px sagitta over 200 px
    out, frac = photo._straighten(arc, False, 2.5, 20.0, arc_px=0.4)
    assert frac == 0.0 and len(out) > 100
    out, frac = photo._straighten(arc, False, 2.5, 20.0)               # without the guard: a chord
    assert frac > 0.99


def test_long_wobbly_run_is_drawn_straight():
    pts = np.stack([np.linspace(0, 200, 201), 50 + 0.6 * np.sin(np.linspace(0, 12, 201))], 1)
    out, frac = photo._straighten(pts, False, 1.2, 20.0, arc_px=0.4)
    assert len(out) == 2 and frac > 0.99                              # wobble, not an arc
    ring = np.stack([60 + 20 * np.cos(np.linspace(0, 2 * np.pi, 120)),
                     60 + 20 * np.sin(np.linspace(0, 2 * np.pi, 120))], 1)
    out, frac = photo._straighten(ring, True, 1.2, 20.0)
    assert frac == 0.0 and len(out) > 60


# --- vectoriser options the photo branch uses (defaults keep the graphic branch as is)
def _lens_with_tails():
    img = np.zeros((200, 200), np.uint8)
    cv2.ellipse(img, (100, 140), (60, 60), 0, 180 + 42, 360 - 42, 255, 1)
    cv2.ellipse(img, (100, 60), (60, 60), 0, 42, 180 - 42, 255, 1)
    cv2.line(img, (5, 100), (55, 100), 255, 1)
    cv2.line(img, (145, 100), (195, 100), 255, 1)
    return skeletonize(img > 0)


def test_loops_first_closes_a_lens_crossed_by_a_line():
    sk = _lens_with_tails()
    assert not any(is_closed(p) for p in trace_skeleton(sk))
    paths = trace_skeleton(sk, loops_first=True)
    loops = [p for p in paths if is_closed(p)]
    assert len(loops) == 1 and polyline_length(loops[0]) > 190
    assert len(paths) == 3


def test_gap_map_blocks_bridges_without_evidence():
    img = np.zeros((40, 120), bool)
    img[20, 5:51] = img[20, 62:111] = True
    assert len(trace_skeleton(img, bridge_px=20, join_any_px=3)) == 1
    assert len(trace_skeleton(img, bridge_px=20, join_any_px=3, gap_map=np.zeros(img.shape), gap_min=0.5)) == 2
    assert len(trace_skeleton(img, bridge_px=20, join_any_px=3, gap_map=np.ones(img.shape), gap_min=0.5)) == 1


# ------------------------------------------------ ridges post-passes (merge round)
WORK_MMPP = photo.TARGET_MM_PER_PX


def _st(points, closed=False, strength=2.0, label=0):
    return (np.asarray(points, np.float64), closed, strength, label)


def _road_scene(seed=0):
    """Grey grainy road across the bottom with white dashes, one cut by the
    left border; a flat wall above."""
    rng = np.random.default_rng(seed)
    img = np.full((240, 320, 3), 200, np.uint8)
    road = np.clip(118 + rng.normal(0, 6, (120, 320)), 0, 255).astype(np.uint8)
    img[120:] = cv2.GaussianBlur(road, (0, 0), 0.6)[..., None]
    for x0 in (-10, 60, 140, 220):
        cv2.rectangle(img, (x0, 180), (x0 + 40, 185), (245, 245, 245), -1)
    return img


def test_ground_band_finds_road_and_bars_become_closed_outlines():
    img = _road_scene()
    band = photo._ground_band(img, WORK_MMPP)
    assert band[200:].mean() > 0.6 and band[:100].mean() < 0.05
    bars = photo._road_bars(img, band, WORK_MMPP)
    assert len(bars) == 4 and all(closed for _, closed, *_ in bars)
    assert min(q[:, 0].min() for q, *_ in bars) < 3          # the border-cut dash is kept
    assert photo._road_bars(np.full((240, 320, 3), 200, np.uint8), np.zeros((240, 320), bool), WORK_MMPP) == []


def test_ground_filter_drops_faint_wavy_grain_and_keeps_kerbs():
    band = np.zeros((240, 320), bool)
    band[120:] = True
    x = np.arange(20, 300, 2.0)
    wavy = _st(np.c_[x, 190 + 4 * np.sin(x / 6)], strength=2.0)          # asphalt grain: wavy
    faint = _st(np.c_[x, np.full_like(x, 215.0)], strength=1.0)          # faint, deep in the band
    kerb = _st(np.c_[x, np.full_like(x, 200.0)], strength=2.0)           # straight and clear: stays
    above = _st(np.c_[x, 60 + 4 * np.sin(x / 6)], strength=1.0)          # not on the ground
    loop = _st([[50, 150], [90, 150], [90, 170], [50, 170], [50, 150]], closed=True, strength=1.0)
    out = photo._ground_filter([wavy, faint, kerb, above, loop], band, WORK_MMPP)
    ys = sorted(round(float(np.median(q[:, 1]))) for q, closed, *_ in out if not closed)
    assert ys == [60, 200] and sum(closed for _, closed, *_ in out) == 1


def test_foliage_map_sees_green_texture_not_cyan_glass():
    rng = np.random.default_rng(1)
    img = np.full((240, 320, 3), 200, np.uint8)
    leaves = rng.integers(0, 2, (160, 120)).astype(np.float32)
    leaves = cv2.resize(leaves, None, fx=1, fy=1)
    green = np.stack([60 + 60 * leaves, 140 + 60 * leaves, 110 + 50 * leaves], -1)   # BGR yellow-green
    img[40:200, 20:140] = green.astype(np.uint8)
    img[40:200, 180:300] = (200, 180, 120)                                            # cyan-ish glass
    f = photo._foliage_map(img)
    assert f[80:160, 50:110].mean() > photo.FOLIAGE_T
    assert f[80:160, 200:280].max() < photo.FOLIAGE_T


def test_foliage_trim_keeps_frames_and_drops_squiggles():
    fmap = np.zeros((240, 320), np.float32)
    fmap[20:220, 20:300] = 1.0
    t = np.linspace(0, 1, 200)
    squiggle = _st(np.c_[60 + 80 * t, 60 + 100 * t + 10 * np.sin(t * 25)])
    mullion = _st(np.c_[np.full_like(t, 200.0), 40 + 160 * t])
    pane = _st([[220, 40], [280, 40], [280, 160], [220, 160], [220, 40]], closed=True)
    out = photo._foliage_trim([squiggle, mullion, pane], fmap, WORK_MMPP, photo.MIN_STROKE_MM)
    assert len(out) == 2
    assert any(c for _, c, *_ in out) and any(np.allclose(q[:, 0], 200) for q, c, *_ in out if not c)


def test_collinear_transom_is_bridged_across_foliage():
    img = np.full((240, 320, 3), 230, np.uint8)
    img[120:] = 150                                   # the transom: a strong horizontal edge
    fmap = np.zeros((240, 320), np.float32)
    fmap[90:150, 110:210] = 1.0                       # foliage hides its middle
    left = _st([[20, 119.5], [110, 119.5]])
    right = _st([[210, 119.5], [300, 119.5]])
    out = photo._bridge_collinear([left, right], img, fmap, WORK_MMPP)
    assert len(out) == 3
    bridge = out[2][0]
    assert np.allclose(bridge[:, 1], 119.5, atol=1.0) and bridge[:, 0].min() <= 112 and bridge[:, 0].max() >= 200


def test_open_cell_with_edge_along_its_chord_is_closed():
    mag = np.zeros((240, 320), np.float32)
    mag[:, 98:103] = 5.0                              # the image has the missing side
    u = _st([[100, 60], [60, 60], [60, 100], [100, 100]])          # a U: one cell side missing
    ell = _st([[60, 160], [60, 200], [100, 200]])                  # an L corner is not a cell
    out = photo._close_near_loops([u, ell], mag, WORK_MMPP)
    assert out[0][1] and np.allclose(out[0][0][0], out[0][0][-1])
    assert not out[1][1]
    keep_open = np.ones((240, 320), bool)
    assert not photo._close_near_loops([u], mag, WORK_MMPP, leave_open=[(keep_open, 0.5)])[0][1]


def test_stroke_cutting_across_two_cells_loses_its_in_cell_runs():
    def cell(x, y):
        return _st([[x, y], [x + 30, y], [x + 30, y + 30], [x, y + 30], [x, y]], closed=True)
    cells = [cell(40, 40), cell(80, 80)]
    diag = _st(np.c_[np.linspace(20, 130, 120), np.linspace(20, 130, 120)])    # corner to corner
    rib = _st([[40, 75], [140, 75]])                                           # lattice direction: stays
    out = photo._drop_cell_crossers(cells + [diag, rib], WORK_MMPP, 5.0)
    opened = [q for q, c, *_ in out if not c]
    assert any(np.allclose(q[:, 1], 75) and polyline_length(q) > 99 for q in opened)
    inside = [q for q in opened if not np.allclose(q[:, 1], 75)]
    for q in inside:                                   # no diagonal piece left inside a cell
        mid = q[len(q) // 2]
        assert not (42 < mid[0] < 68 and 42 < mid[1] < 68) and not (82 < mid[0] < 108 and 82 < mid[1] < 108)


def test_sliver_cleanup_collapses_thin_loops_and_closes_near_loops():
    mmpp = 1.0
    thin = _st([[10, 10], [80, 10], [80, 12], [10, 12], [10, 10]], closed=True)    # 2 mm wide joint
    box = _st(photo._densify(np.array([[100, 10], [160, 10], [160, 60], [100, 60], [100, 14]], float)))  # ends 4 mm apart
    doodle = _st(10 * np.c_[np.cos(np.linspace(0, 4 * np.pi, 80)), np.sin(np.linspace(0, 4 * np.pi, 80))]
                 * np.linspace(0.3, 0.8, 80)[:, None] + [200, 100])
    out = photo._sliver_cleanup([thin, box, doodle], mmpp)
    assert len(out) == 2
    mid, closed = out[0][0], out[0][1]
    assert not closed and abs(np.median(mid[:, 1]) - 11) < 0.3 and np.ptp(mid[:, 0]) > 60
    assert out[1][1]


def test_structure_drops_twin_lines_and_joins_hatches():
    mmpp = WORK_MMPP
    a = _st([[20, 100], [300, 100]], strength=3.0)
    twin = _st([[30, 103], [290, 103]], strength=1.0)               # the same line, 3.75 mm off
    out = photo._drop_twins([a, twin], mmpp)
    assert len(out) == 1 and np.allclose(out[0][0][:, 1], 100)
    h1, h2 = _st([[20, 50], [120, 50]]), _st([[127, 50], [300, 50]])  # 8.75 mm gap, collinear
    merged = photo._merge_hatches([h1, h2], mmpp)
    assert len(merged) == 1 and polyline_length(merged[0][0]) > 275

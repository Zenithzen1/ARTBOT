"""Graphic branch: flat logos, seals and printed marks -> outlines + centrelines.

Ink is whatever differs in colour from the border background (a CIELAB
distance, so red-on-white, white-on-red and a logo's negative give the same
mask). Ink thicker than the marker can fill is drawn as closed outlines (letter
holes kept); ink narrower than THIN_MM on the board is drawn once down its
middle, so a thin ring is one stroke and never two lines that blob together.
Sharp boundaries between two ink colours (layer "colour_edge") are drawn too,
so a multi-colour logo keeps its inner shapes.
"""

import cv2
import numpy as np
from skimage.morphology import skeletonize

from artbot.image_processing.vectorize import is_closed, polyline_length, smooth_polyline, trace_skeleton
from artbot.model import VectorPath

WORK_MIN_LONG = 1600        # upscale small graphics to at least this long side...
WORK_MAX_LONG = 4000        # ...and work on huge scans at this long side (~0.4 mm per px on the board)
MEDIAN_BELOW = 1.5          # median-filter JPEG speckle when upscaling more than this
HAIRLINE_MIN_PX = 4         # ...but raw ink runs this long, away from other ink, are lines: kept
MIN_INK_DE = 18.0           # never call something ink below this colour distance
INK_FRAC = 0.62             # threshold as a fraction of the typical ink dE (trims scan bleed)
BORDER_FRAC = 0.01          # border strip (fraction of long side) that defines the background
MIN_AREA_MM2 = 3.0          # specks and pin-holes smaller than this are removed
REFERENCE_MARKER_MM = 2.0   # the mm constants below are for this marker; others scale them
THIN_MM = 5.0              # ink narrower than this on the board becomes a centreline
COMP_THIN_FRAC = 0.6        # a component is a hairline if this much of its axis is thin
SPLIT_FACTOR = 0.8          # mixed components split at THIN_MM * this (hysteresis)
SLIVER_MM = 0.6             # thin leftovers never wider than this are outline rims: re-merged
OUTLINE_SMOOTH_MM = 0.6     # Gaussian sigma along outlines and centrelines...
SRC_SMOOTH_PX = 0.5         # ...but at least this many source pixels (hides upscale staircase)
SPUR_MM = 3.0               # skeleton side branches shorter than this are pruned
BRIDGE_MM = 2.0             # aligned centreline ends this close are joined...
JOIN_ANY_MM = 1.0           # ...and ends this close at any angle
MIN_CENTERLINE_MM = 6.0     # shorter centreline fragments are hairline noise: dropped
MIN_OUTLINE_PTS = 6         # contours with fewer points are specks
COLOUR_EDGES = True         # also draw boundaries BETWEEN ink colours (a red chevron on a blue disc)
COLOUR_EDGE_LOW_DE = 10.0   # a colour boundary is a step of at least this dE (Canny low)...
COLOUR_EDGE_HIGH_DE = 20.0  # ...reaching this somewhere along it (Canny high); gradients stay out
COLOUR_EDGE_CLEAR_MM = 1.5  # boundaries this close to the background are the outlines already...
COLOUR_EDGE_CLEAR_PX = 2    # ...and never closer than this many source px (JPEG ringing on small scans)
COLOUR_EDGE_FAR_DE = 30.0   # a second ink colour: this far (dE) from the ink's median colour...
COLOUR_EDGE_MIN_SHARE = 0.02  # ...on at least this share of the ink (NASA 10 %, JPEG red seal 0.3 %)
COLOUR_EDGE_CONTRAST_REF = 80.0   # a graphic whose lightness spans less than this (Lab L, 1st-99th percentile;
COLOUR_EDGE_MIN_GAIN = 0.4        # a faded print) has its colour-step thresholds lowered in proportion, down to
                                  # this share
COLOUR_EDGE_PALE_LEN = 2.0  # ...those must be this many times graphic_min_stroke_mm long
COLOUR_EDGE_PALE = True     # also outside the ink: a pale fill, or a skin-tone face on a pale backdrop, is
                            # too close to the background to be ink, but its sharp boundary is drawn


def _lab(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def _border(img, t):
    c = img.shape[2]
    return np.concatenate([img[:t].reshape(-1, c), img[-t:].reshape(-1, c),
                           img[:, :t].reshape(-1, c), img[:, -t:].reshape(-1, c)])


def _remove_small(mask, min_px):
    _, lbl, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_px
    keep[0] = False
    return keep[lbl]


def _restore_hairlines(de_med, de_raw):
    """Put back the 1-px lines the 3x3 median erased.

    Raw ink well away from any median ink is either a hairline or JPEG speckle;
    connected runs of at least HAIRLINE_MIN_PX pixels are hairlines. The whole
    raw component containing such a run takes its raw colour distance, so the
    line stays joined where it crosses or touches other ink. Scans with no
    hairlines (only ringing beside real ink) are unchanged.
    """
    near = cv2.dilate((de_med > MIN_INK_DE).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    raw = de_raw > MIN_INK_DE
    lone = raw & ~near
    if not lone.any():
        return de_med
    _, lbl, stats, _ = cv2.connectedComponentsWithStats(lone.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= HAIRLINE_MIN_PX
    keep[0] = False
    lines = keep[lbl]
    if not lines.any():
        return de_med
    _, components = cv2.connectedComponents(raw.astype(np.uint8), connectivity=8)
    hit = np.zeros(components.max() + 1, bool)
    hit[np.unique(components[lines])] = True
    hit[0] = False
    return np.where(hit[components], np.maximum(de_med, de_raw), de_med)


def ink_mask(bgr, scale):
    """Boolean ink mask at `scale` x the source size.

    The continuous dE-from-background field is upscaled (cubic), not the binary
    mask, so small scans get smooth sub-pixel boundaries.
    """
    h, w = bgr.shape[:2]
    den = cv2.medianBlur(bgr, 3) if scale > MEDIAN_BELOW else bgr
    lab = _lab(den)
    bg = np.median(_border(lab, max(2, int(BORDER_FRAC * max(h, w)))), axis=0)
    de = np.linalg.norm(lab - bg, axis=2).astype(np.float32)
    if den is not bgr:
        de = _restore_hairlines(de, np.linalg.norm(_lab(bgr) - bg, axis=2).astype(np.float32))
    if scale > 1:
        de = cv2.resize(de, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)
    de = cv2.GaussianBlur(de, (0, 0), max(0.6, 0.25 * scale))
    top = max(1e-3, float(de.max()))
    otsu, _ = cv2.threshold(np.clip(de * (255.0 / top), 0, 255).astype(np.uint8), 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_de = otsu * top / 255.0
    ink = de > otsu_de
    ink_level = float(np.median(de[ink])) if ink.any() else otsu_de
    thr = max(otsu_de, INK_FRAC * ink_level, MIN_INK_DE)
    return de > thr


def _split_thin_thick(mask, thin_px, min_px):
    """(thick, leftover, whole_thin) masks. Hairline components are whole_thin;
    the rest are split by an opening re-grown into the mask (thick corners stay
    sharp), and what the opening removed is the thin leftover."""
    m8 = mask.astype(np.uint8)
    n_cc, cc = cv2.connectedComponents(m8, connectivity=8)
    dt = cv2.distanceTransform(m8, cv2.DIST_L2, 5)
    axis = skeletonize(mask)
    width = 2.0 * dt[axis]
    tot = np.bincount(cc[axis], minlength=n_cc).astype(float)
    thn = np.bincount(cc[axis], weights=(width < thin_px).astype(float), minlength=n_cc)
    comp_thin = thn / np.maximum(tot, 1) >= COMP_THIN_FRAC
    comp_thin[0] = False
    whole_thin = comp_thin[cc]

    rest = mask & ~whole_thin
    k = int(round(thin_px * SPLIT_FACTOR)) | 1
    opened = cv2.morphologyEx(rest.astype(np.uint8), cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    grown = cv2.dilate(opened, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k + 2, k + 2)))
    thick = _remove_small((grown > 0) & rest, min_px)
    return thick, rest & ~thick, whole_thin


def _settle_leftovers(leftover, thick, sliver_px, short_px, min_px):
    """Sort the thin leftovers of mixed components; returns (thin, thick).

    A leftover that touches thick ink and is either short (a stub of a letter)
    or nowhere wider than a sliver (the rim the re-grown opening missed) is
    part of that shape: it is merged back and outlined with it. Short pieces
    that touch nothing are specks and are dropped.
    """
    n, lbl = cv2.connectedComponents(leftover.astype(np.uint8), connectivity=8)
    if n <= 1:
        return leftover, thick
    dt = cv2.distanceTransform(leftover.astype(np.uint8), cv2.DIST_L2, 5)
    peak = np.zeros(n, np.float32)
    np.maximum.at(peak, lbl.ravel(), dt.ravel())
    axis_len = np.bincount(lbl[skeletonize(leftover)], minlength=n)
    near = cv2.dilate(thick.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    touches = np.bincount(lbl[near & leftover], minlength=n) > 0
    short = axis_len < short_px
    absorb = touches & (short | (2.0 * peak < sliver_px))
    keep = ~absorb & ~short & (np.bincount(lbl.ravel(), minlength=n) >= 0.5 * min_px)
    absorb[0] = keep[0] = False
    return keep[lbl], thick | absorb[lbl]


def _colour_edges(bgr, mask, mm_per_px, k, min_mm):
    """Boundaries between two ink colours, in source pixels.

    The ink mask only knows ink from background, so a red chevron on a blue
    disc or the stripes of a shield vanish into one silhouette. Canny on the
    Lab image (each unit one dE; OpenCV takes the strongest channel) finds the
    sharp colour steps; those within COLOUR_EDGE_CLEAR_MM of the ink outline are
    the outlines already, and smooth gradients (a shaded ring) stay under the
    thresholds. With COLOUR_EDGE_PALE, steps between pale colours outside the
    ink (too close to the background to be ink) are drawn as well. Returns open/closed polylines in source pixel coordinates.
    """
    h, w = bgr.shape[:2]
    s = min(1.0, WORK_MAX_LONG / max(h, w))
    img = bgr if s == 1.0 else cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))),
                                          interpolation=cv2.INTER_AREA)
    lab = _lab(cv2.medianBlur(img, 3))
    lab8 = np.clip(lab + np.array([0.0, 128.0, 128.0], np.float32), 0, 255).astype(np.uint8)
    lo_l, hi_l = np.percentile(lab[:, :, 0], (1, 99))
    gain = float(np.clip((hi_l - lo_l) / COLOUR_EDGE_CONTRAST_REF, COLOUR_EDGE_MIN_GAIN, 1.0))
    # a 3x3 Sobel answers ~4 x the step across a sharp edge
    edges = cv2.Canny(lab8, 4 * gain * COLOUR_EDGE_LOW_DE, 4 * gain * COLOUR_EDGE_HIGH_DE, L2gradient=True) > 0
    ink = cv2.resize(mask.astype(np.uint8) * 255, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA) > 127
    mm_e = mm_per_px / s
    clear = max(COLOUR_EDGE_CLEAR_PX, int(np.ceil(COLOUR_EDGE_CLEAR_MM * k / mm_e)))
    near_bg = cv2.dilate((~ink).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                            (2 * clear + 1, 2 * clear + 1))) > 0
    inner = ink & ~near_bg
    # one ink colour (a red seal, its JPEG shading and ringing included) has no
    # colour boundaries to draw inside it: only multi-colour ink keeps those
    multi = False
    if inner.sum() >= 16:
        inner_lab = lab[inner]
        far = np.linalg.norm(inner_lab - np.median(inner_lab, axis=0), axis=1) > gain * COLOUR_EDGE_FAR_DE
        multi = far.mean() >= COLOUR_EDGE_MIN_SHARE
    keep_inner = inner if multi else np.zeros_like(inner)
    keep_pale = np.zeros_like(inner)
    if COLOUR_EDGE_PALE:    # ...while steps between pale colours outside the ink are always drawn,
        near_ink = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                             (2 * clear + 1, 2 * clear + 1))) > 0
        keep_pale = ~ink & ~near_ink            # away from the ink outlines (drawn already)
    out = []
    sigma = max(OUTLINE_SMOOTH_MM * k / mm_e, SRC_SMOOTH_PX)
    # a short isolated pale step is a JPEG blotch more often than a shape: pale ones must be longer
    for part, min_len in ((edges & keep_inner, min_mm), (edges & keep_pale, COLOUR_EDGE_PALE_LEN * min_mm)):
        if not part.any():
            continue
        for p in trace_skeleton(skeletonize(part), spur_px=SPUR_MM * k / mm_e, bridge_px=BRIDGE_MM * k / mm_e,
                                join_any_px=JOIN_ANY_MM * k / mm_e):
            if polyline_length(p) * mm_e < min_len:
                continue
            closed = is_closed(p)
            out.append(((smooth_polyline(p, sigma, closed=closed) + 0.5) / s - 0.5, closed))
    return out


def _param(config, key, default):
    return float((config or {}).get("processing", {}).get(key, default))


def extract_graphic(bgr, mm_per_px, config=None):
    """Flat graphic -> VectorPaths in SOURCE pixel coordinates.

    Layers: "outline" (closed outlines of ink thicker than THIN_MM, holes kept)
    and "centerline" (thin strokes drawn once down the middle).
    """
    thin_mm = _param(config, "graphic_thin_mm", THIN_MM)
    min_center_mm = _param(config, "graphic_min_stroke_mm", MIN_CENTERLINE_MM)
    # the module's mm constants are for the 2 mm reference marker; a finer
    # marker keeps finer detail (smaller specks, sharper corners, shorter spurs)
    k = _param(config, "marker_mm", REFERENCE_MARKER_MM) / REFERENCE_MARKER_MM
    if k <= 0:
        raise ValueError("processing.marker_mm must be positive")
    h, w = bgr.shape[:2]
    s = max(1.0, WORK_MIN_LONG / max(h, w))
    if max(h, w) > WORK_MAX_LONG:                # bound memory: downscale first, trace at scale s
        s = WORK_MAX_LONG / max(h, w)
        mask = ink_mask(cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))),
                                   interpolation=cv2.INTER_AREA), 1.0)
    else:
        mask = ink_mask(bgr, s)
    mm_wp = mm_per_px / s                        # board mm per working pixel

    min_px = MIN_AREA_MM2 * k * k / mm_wp ** 2
    mask = _remove_small(mask, min_px)
    mask = ~_remove_small(~mask, min_px)         # fill pin-holes the same size
    thick, leftover, whole_thin = _split_thin_thick(mask, thin_mm / mm_wp, min_px)
    leftover, thick = _settle_leftovers(leftover, thick, SLIVER_MM * k / mm_wp, min_center_mm / mm_wp, min_px)
    thin = whole_thin | leftover
    sigma = max(OUTLINE_SMOOTH_MM * k / mm_wp, SRC_SMOOTH_PX * s)

    def to_source(p):
        return (p + 0.5) / s - 0.5

    paths = []
    # RETR_CCOMP: every boundary (outer or hole) is traced exactly once
    field = cv2.GaussianBlur(np.where(thick, 255, 0).astype(np.uint8), (0, 0), 1.0)
    contours, _ = cv2.findContours((field > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    for c in contours:
        c = c.reshape(-1, 2).astype(np.float64)
        if len(c) < MIN_OUTLINE_PTS:
            continue
        p = smooth_polyline(np.vstack([c, c[:1]]), sigma, closed=True)
        paths.append(VectorPath(to_source(p), "outline", "graphic", closed=True,
                                metadata={"strength": 1.0}))

    if thin.any():
        strokes = trace_skeleton(skeletonize(thin), spur_px=SPUR_MM * k / mm_wp,
                                 bridge_px=BRIDGE_MM * k / mm_wp, join_any_px=JOIN_ANY_MM * k / mm_wp)
        for p in strokes:
            if polyline_length(p) * mm_wp < min_center_mm:
                continue
            closed = is_closed(p)
            p = smooth_polyline(p, sigma, closed=closed)
            paths.append(VectorPath(to_source(p), "centerline", "graphic", closed=closed,
                                    metadata={"strength": 1.0}))
    if COLOUR_EDGES:
        for p, closed in _colour_edges(bgr, mask, mm_per_px, k, min_center_mm):
            paths.append(VectorPath(p, "colour_edge", "graphic", closed=closed, metadata={"strength": 1.0}))
    return paths

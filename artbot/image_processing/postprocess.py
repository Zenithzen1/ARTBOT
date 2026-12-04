"""Drawability post-pass: marker-width de-duplication, ink budget, final simplification.

dedupe_marker_width and apply_budget take VectorPaths in SOURCE PIXEL
coordinates (metadata["strength"] = importance); simplify_mm takes paths that
are already in machine millimetres.
"""

import cv2
import numpy as np

from artbot.image_processing.vectorize import is_closed, polyline_length, wiggle

DEDUPE_RES_MM = 0.5         # raster cell of the ink canvas used for overlap tests
WIGGLE_CHORD_MM = 2.0       # chord on which stroke wiggle is measured
STRAIGHT_REF = 0.08         # rad/mm of wiggle at which straightness = 0.5
MIN_SEGMENT_MM = 0.01       # shorter segments are dropped after simplification


def _strength(path):
    return float(path.metadata.get("strength", 1.0))


def dedupe_marker_width(paths, mm_per_px, marker_mm=2.0, max_overlap=0.5):
    """Drop strokes the marker would draw on top of ink that is already there.

    Strokes are inked most-salient first at marker width on a board-scale
    raster; a stroke whose centreline lies more than `max_overlap` inside
    existing ink is dropped. Kept paths stay in their original order.
    """
    if not paths:
        return []
    f = mm_per_px / DEDUPE_RES_MM                      # canvas cells per source px
    allpts = np.vstack([p.points for p in paths])
    lo = np.floor(allpts.min(0) * f) - 2
    hi = np.ceil(allpts.max(0) * f) + 2
    w, h = int(hi[0] - lo[0]) + 1, int(hi[1] - lo[1]) + 1
    ink = np.zeros((h, w), np.uint8)
    thick = max(1, int(round(marker_mm / DEDUPE_RES_MM)))
    order = sorted(range(len(paths)), key=lambda i: (-_strength(paths[i]), -polyline_length(paths[i].points)))
    keep = np.zeros(len(paths), bool)
    for i in order:
        pts = np.round(paths[i].points * f - lo).astype(np.int32)
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        local = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.polylines(local, [(pts - [x0, y0]).reshape(-1, 1, 2)], False, 1, 1)
        on = local > 0
        overlap = float(np.mean(ink[y0:y1 + 1, x0:x1 + 1][on] > 0)) if on.any() else 1.0
        if overlap > max_overlap:
            continue
        keep[i] = True
        cv2.polylines(ink, [pts.reshape(-1, 1, 2)], False, 255, thick)
    return [p for p, k in zip(paths, keep) if k]


def apply_budget(paths, mm_per_px, budget_m, min_length_mm):
    """Keep the best strokes until `budget_m` metres of ink are used.

    Score = strength * sqrt(length) * straightness (wiggly texture strokes rank
    low); strokes shorter than `min_length_mm` on the board are dropped first.
    Kept paths stay in their original order; each is a copy carrying
    metadata["rank"] (0 = best), which the plot-time cap uses later.
    """
    budget_mm = float(budget_m) * 1000.0
    chord_px = WIGGLE_CHORD_MM / mm_per_px
    ranked = []
    for i, path in enumerate(paths):
        length_mm = polyline_length(path.points) * mm_per_px
        if length_mm < min_length_mm:
            continue
        w = wiggle(path.points, chord_px) / mm_per_px      # rad per board mm
        straight = 1.0 / (1.0 + (w / STRAIGHT_REF) ** 2)
        ranked.append((_strength(path) * np.sqrt(length_mm) * straight, i, length_mm))
    ranked.sort(key=lambda t: -t[0])
    keep, total = {}, 0.0
    for rank, (_, i, length_mm) in enumerate(ranked):
        if total + length_mm > budget_mm:
            continue  # a shorter, lower-ranked stroke may still fit
        total += length_mm
        keep[i] = rank
    out = []
    for i, path in enumerate(paths):
        if i in keep:
            kept = path.copy(path.points)
            kept.metadata["rank"] = keep[i]
            out.append(kept)
    return out


def simplify_mm(paths, epsilon_mm):
    """Douglas-Peucker in machine mm without losing the closing span of loops.

    approxPolyDP in open mode drops the closing vertex of a polyline whose ends
    coincide, which leaves a gap at every loop seam; closed paths are simplified
    with closed=True and the first point is re-appended.
    """
    out = []
    for path in paths:
        pts = np.asarray(path.points, np.float64)
        closed = bool(path.closed) or is_closed(pts)
        if closed and len(pts) > 1 and np.allclose(pts[0], pts[-1]):
            pts = pts[:-1]
        if len(pts) < 2:
            continue
        approx = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), float(epsilon_mm), closed)
        q = approx.reshape(-1, 2).astype(np.float64)
        if closed:
            q = np.vstack([q, q[:1]])
        keep = np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > MIN_SEGMENT_MM]
        q = q[keep]
        if len(q) < 2:
            continue
        result = path.copy(q)
        result.closed = closed and len(q) >= 3
        out.append(result)
    return out

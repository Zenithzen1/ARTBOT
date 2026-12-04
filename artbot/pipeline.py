"""Image -> routed stroke extraction -> drawability post-pass -> validated G-code.

load -> classify (graphic | photo) -> extract strokes in source pixels ->
drop frame lines, marker-width duplicates and over-budget strokes -> scale to
the board -> loop-safe simplification -> travel-minimising order -> plot-time
cap (lowest-ranked strokes dropped until the estimate fits max_minutes).

Photos also get a tone layer (image_processing/tone.py, processing.tone):
hatching for the image's darkness, drawn after the outlines in the plot
time they leave (and at most processing.tone_share of max_minutes when the
outlines alone would fill the cap).
"""

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from artbot.gcode_generation.clipping import scale_paths
from artbot.gcode_generation.generator import estimate_minutes, generate_gcode
from artbot.gcode_generation.joining import chain_strokes, join_strokes
from artbot.gcode_generation.path_sorting import sort_paths
from artbot.gcode_generation.validator import assert_valid
from artbot.image_processing.denoise import maybe_denoise
from artbot.image_processing.graphic import extract_graphic
from artbot.image_processing.loading import board_scale, classify, crop_frame, load_image
from artbot.image_processing.photo import extract_photo
from artbot.image_processing.postprocess import apply_budget, dedupe_marker_width, simplify_mm
from artbot.image_processing.regions import detect_faces, person_mask
from artbot.image_processing.tone import Hatcher
from artbot.image_processing.vectorize import polyline_length
from artbot.model import PipelineResult, VectorPath

EDGE_BAND_MM = 6.0          # a photo stroke this close to the image edge...
EDGE_HUG_FRAC = 0.8         # ...for this share of its length is a frame line: dropped
BORDER_BAND_PX = 2.5        # graphic outline points this close to the image edge (px, or BORDER_BAND_MM)...
BORDER_BAND_MM = 1.0
BORDER_RUN_MM = 8.0         # ...for this long are the image border, not a line in it: cut out
MIN_SEGMENT_MM = 0.01       # loop overlap never adds a shorter segment
SHORT_PATH_MARKERS = 2.5    # quality report: strokes shorter than this many marker widths are dots
STROKES_PER_2MM = 400       # photo gate: at most this many strokes for a 2 mm marker (x 2 / marker_mm)
MEAN_STROKE_2MM = 120.0     # photo gate: mean stroke at least this long for a 2 mm marker (x marker_mm / 2)
PREVIEW_HEIGHT = 900        # px height of the original | plot preview
PREVIEW_MAX_WIDTH = 2400    # the original panel is never wider than this (thin strips)
INK_BUDGET_M = {"graphic": 55.0, "photo": 90.0}   # defaults of processing.<mode>_ink_budget_m
MAX_MINUTES = 60.0          # default of processing.max_minutes
FIT_PASSES = 4              # shrink-to-fit: at most this many re-extractions...
FIT_MARGIN = 0.95           # ...each aiming this far under the budget / time cap...
MIN_DRAW_SCALE = 0.5        # ...and never smaller than this share of the board (then the time cap decides)
TONE_MODES = ("off", "photo", "all")    # processing.tone: which branches get a tone layer
TONE_SHARE = 0.4            # default of processing.tone_share
TONE_FACTORS = (1.0, 1.4, 2.0)           # tone settings: spacing x these, with 1..n levels (lightest dropped
                                         # first); sparser hatching reads as noise, not tone
TONE_GRAPHIC_FACTORS = (1.0, 1.4, 2.0, 3.0)  # a flat logo fill hatched 12 mm apart reads as a clean pattern
TONE_SHIFTS = (0.0, 0.12, 0.2)           # ...and every threshold raised by these (a busy scene: darkest areas only)
TONE_OUTLINE_GIVE = 0.1                  # tone may take this share of the outlines' time (their weakest strokes)


def _processing(config):
    return config.get("processing") or {}


def ink_budget_m(config, mode):
    """Ink budget in metres for the graphic or photo branch."""
    return float(_processing(config).get(f"{mode}_ink_budget_m", INK_BUDGET_M[mode]))


# ------------------------------------------------------------------ extraction
def _drop_edge_huggers(paths, width, height, mm_per_px):
    """Drop strokes running along the image edge (a frame the crop missed)."""
    band = EDGE_BAND_MM / mm_per_px
    kept = []
    for path in paths:
        p = path.points
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        mid = 0.5 * (p[1:] + p[:-1])
        near = ((mid[:, 0] < band) | (mid[:, 0] > width - 1 - band)
                | (mid[:, 1] < band) | (mid[:, 1] > height - 1 - band))
        if seg.sum() > 0 and seg[near].sum() / seg.sum() >= EDGE_HUG_FRAC:
            continue
        kept.append(path)
    return kept


def _cut_border_runs(paths, width, height, mm_per_px, min_keep_mm):
    """Cut graphic outline stretches that run along the image's own edge.

    A fill touching the image edge (a table top, a sky band) is outlined
    along the border too, but the border is not a line in the picture. Runs
    of at least BORDER_RUN_MM within BORDER_BAND_PX of an edge are removed;
    the rest of the outline is kept in pieces (at least min_keep_mm long).
    """
    band = max(BORDER_BAND_PX, BORDER_BAND_MM / mm_per_px)
    min_run = BORDER_RUN_MM / mm_per_px
    out = []
    for path in paths:
        p = path.points
        on = ((p[:, 0] < band) | (p[:, 0] > width - 1 - band) | (p[:, 1] < band) | (p[:, 1] > height - 1 - band))
        if not on.any():
            out.append(path)
            continue
        seg = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1)]
        cut = np.zeros(len(p), bool)
        i = 0
        while i < len(p):               # border runs long enough to be the edge, not a touch
            if not on[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(p) and on[j + 1]:
                j += 1
            if seg[i + 1:j + 1].sum() >= min_run:
                cut[i:j + 1] = True
            i = j + 1
        if not cut.any():
            out.append(path)
            continue
        pieces, start = [], None
        for k in range(len(p) + 1):
            if k < len(p) and not cut[k]:
                start = k if start is None else start
            elif start is not None:
                pieces.append(p[max(0, start - 1):min(len(p), k + 1)])   # end on the border, not short of it
                start = None
        if path.closed and len(pieces) > 1 and not cut[0] and not cut[-1]:
            pieces = [np.vstack([pieces[-1], pieces[0][1:]])] + pieces[1:-1]   # the seam is not a cut
        for q in pieces:
            if len(q) >= 2 and polyline_length(q) * mm_per_px >= min_keep_mm:
                piece = path.copy(q)
                piece.closed = False
                out.append(piece)
    return out


def extract_paths(bgr, config):
    """Route and extract strokes; the drawability passes that work in pixels included.

    Returns (paths, box, diagnostics): paths are in pixel coordinates of the
    crop box (x0, y0, width, height) of `bgr`. Photos are drawn from the
    frame-cropped image; graphics always use the whole image, so a cropped
    margin can never cut into the artwork or change its background colour.
    """
    proc = _processing(config)
    h, w = bgr.shape[:2]
    clean, denoise_info = maybe_denoise(bgr, config)
    crop, (x0, y0) = crop_frame(bgr)
    kind, stats = classify(crop)            # routed on the original: denoising flattens shading (ramps)
    bgr = clean                             # ...and traced from the denoised image
    crop = bgr[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]]
    requested = proc.get("mode", "auto")
    mode = kind if requested == "auto" else requested
    if mode not in ("graphic", "photo"):
        raise ValueError(f"unknown processing.mode: {requested!r}")
    if mode == "graphic":
        crop, x0, y0 = bgr, 0, 0
    ch, cw = crop.shape[:2]
    mm_per_px = board_scale(cw, ch, config)

    started = time.perf_counter()
    counts = {}
    faces = []
    if mode == "graphic":
        min_stroke = float(proc.get("graphic_min_stroke_mm", 6.0))
        paths = _cut_border_runs(extract_graphic(crop, mm_per_px, config), cw, ch, mm_per_px, min_stroke)
        method = None
    else:
        method = proc.get("photo_method", "ridges")
        faces = detect_faces(crop) if proc.get("photo_regions", True) else []
        paths = extract_photo(crop, mm_per_px, config, method=method, faces=faces)
        counts["extracted"] = len(paths)
        paths = _drop_edge_huggers(paths, cw, ch, mm_per_px)
        min_stroke = float(proc.get("photo_min_stroke_mm", 12.0))
    counts.setdefault("extracted", len(paths))
    counts["after_edge_filter"] = len(paths)
    extract_s = time.perf_counter() - started

    paths = dedupe_marker_width(paths, mm_per_px, float(proc.get("marker_mm", 2.0)),
                                float(proc.get("dedupe_overlap", 0.5)))
    counts["after_dedupe"] = len(paths)
    wanted_m = sum(polyline_length(p.points) for p in paths) * mm_per_px / 1000.0
    budget_m = ink_budget_m(config, mode)
    paths = apply_budget(paths, mm_per_px, budget_m, min_stroke)
    counts["after_budget"] = len(paths)

    diagnostics = {
        "mode": mode,
        "mode_source": "auto" if requested == "auto" else "forced",
        "classifier": {"kind": kind, **stats},
        "photo_method": method,
        "denoise": denoise_info,
        "scene": paths[0].metadata.get("scene") if mode == "photo" and paths else None,
        "faces": [[round(float(v), 1) for v in f] for f in faces],
        "image_px": [w, h],
        "crop": {"applied": (cw, ch) != (w, h), "x0": x0, "y0": y0, "width": cw, "height": ch},
        "mm_per_px": round(mm_per_px, 4),
        "ink_budget_m": budget_m,
        "ink_wanted_m": round(wanted_m, 2),
        "counts": counts,
        "seconds": {"extract": round(extract_s, 2)},
    }
    return paths, (x0, y0, cw, ch), diagnostics


# ------------------------------------------------------------------ machine side
def _overlap_loops(paths, overlap_mm):
    """Re-draw the first `overlap_mm` of every closed loop so its seam is inked twice."""
    out = []
    for path in paths:
        p = path.points
        if not path.closed or overlap_mm <= 0 or len(p) < 3:
            out.append(path)
            continue
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if s[-1] <= 2 * overlap_mm:
            out.append(path)
            continue
        k = int(np.searchsorted(s, overlap_mm))       # s[k-1] < overlap <= s[k]
        t = (overlap_mm - s[k - 1]) / max(s[k] - s[k - 1], 1e-12)
        end = p[k - 1] + t * (p[k] - p[k - 1])
        extra = p[1:k]
        last = extra[-1] if len(extra) else p[-1]
        if np.linalg.norm(end - last) > MIN_SEGMENT_MM:
            extra = np.vstack([extra, end])
        out.append(path.copy(np.vstack([p, extra])))
    return out


def quality_metrics(paths, config):
    """Plot-quality numbers (the harness gates) for machine-mm paths.

    coverage_efficiency: inked area at a band 1.75 marker widths wide around
    every stroke (3.5 mm for a 2 mm marker) over the area the strokes would
    cover if none ran alongside another (1.0 = no doubled strokes);
    short_paths: strokes shorter than short_path_mm (2.5 marker widths, 5 mm
    for a 2 mm marker), which plot as dots. Tone hatching crosses itself on
    purpose (darker greys) and is left out of these numbers.
    """
    paths = [p for p in paths if p.layer != "tone"]
    lengths = np.array([polyline_length(p.points) for p in paths]) if paths else np.zeros(0)
    connectors = sum(float(p.metadata.get("connector_mm", 0.0)) for p in paths)   # retraced on purpose
    machine = config.get("machine", {})
    marker = float(_processing(config).get("marker_mm", 2.0))
    ppm = min(8.0, 4.0 / max(marker, 1e-3))         # canvas px per mm: the 7 px band is 1.75 markers
    board_w = int(float(machine.get("work_area_width_mm", 1700)) * ppm)
    board_h = int(float(machine.get("work_area_height_mm", 1100)) * ppm)
    canvas = np.zeros((board_h, board_w), np.uint8)
    for path in paths:
        cv2.polylines(canvas, [np.round(path.points * ppm).astype(np.int32).reshape(-1, 1, 2)], False, 255, 1)
    covered = cv2.dilate(canvas, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return {
        "short_path_mm": round(SHORT_PATH_MARKERS * marker, 2),
        "short_paths": int(np.sum(lengths < SHORT_PATH_MARKERS * marker)),
        "mean_stroke_mm": round(float(lengths.mean()), 1) if len(lengths) else 0.0,
        "coverage_efficiency": round(float(np.count_nonzero(covered))
                                     / max(1.0, (lengths.sum() - connectors) * ppm * 7), 3),
    }


def _polarity_share(paths):
    """Share of drawn ink per photo detector channel (P1+, P1-, P2+, P2-, edge)."""
    ink = defaultdict(float)
    for path in paths:
        if "polarity" in path.metadata:
            ink[path.metadata["polarity"]] += polyline_length(path.points)
    total = sum(ink.values())
    return {k: round(v / total, 3) for k, v in sorted(ink.items())} if total else {}


def cap_minutes(paths, config, max_minutes, two_opt_passes=2, prepare=None):
    """Drop the lowest-ranked strokes until the plot-time estimate fits.

    `paths` are machine-mm paths in drawing order whose metadata["rank"]
    (0 = best, from apply_budget) says which to keep. A binary search over the
    ranked prefix finds the most strokes whose estimate (in the current order)
    fits; that subset is re-sorted and checked again. Deterministic; the best
    stroke is always kept. `prepare` (stroke joining) is applied to every
    candidate subset before it is timed, and to the result, so joins buy
    strokes back and connectors are checked against the ink that is kept.
    Returns (paths, info).
    """
    prep = prepare or (lambda p: p)
    minutes = estimate_minutes(prep(paths), config)[2]
    info = {"max_minutes": max_minutes, "applied": False, "dropped": 0,
            "minutes_before": round(minutes, 1)}
    if minutes <= max_minutes or len(paths) <= 1:
        return prep(paths), info
    n = len(paths)
    order = sorted(range(n), key=lambda i: (paths[i].metadata.get("rank", n + i), i))
    position = np.empty(n, int)
    position[order] = np.arange(n)

    def subset(k):  # the k best strokes, in the current drawing order
        return [path for path, pos in zip(paths, position) if pos < k]

    hi = n - 1
    while True:
        lo = 1
        while lo < hi:      # largest k in [1, hi] whose estimate fits
            mid = (lo + hi + 1) // 2
            if estimate_minutes(prep(subset(mid)), config)[2] <= max_minutes:
                lo = mid
            else:
                hi = mid - 1
        kept = sort_paths(subset(lo), preserve_layers=False, two_opt_passes=two_opt_passes)
        if lo == 1 or estimate_minutes(prep(kept), config)[2] <= max_minutes:
            break
        hi = lo - 1         # re-sorting did not help: search below
    info.update(applied=True, dropped=n - len(kept))
    return prep(kept), info


def _tone_hatcher(bgr, box, diagnostics, config):
    """The tone layer of this drawing, or None (processing.tone, the branch, nothing dark).

    In a portrait only the people are shaded (the backdrop stays white), as
    a portrait sketch would be.
    """
    proc = _processing(config)
    which = proc.get("tone", "all")
    if isinstance(which, bool):     # YAML reads a bare off / on as a boolean
        which = "all" if which else "off"
    which = str(which)
    if which not in TONE_MODES:
        raise ValueError(f"unknown processing.tone: {which!r}")
    if which == "off" or (which == "photo" and diagnostics["mode"] != "photo"):
        return None
    if diagnostics["mode"] == "graphic" and diagnostics["classifier"].get("lineart", False):
        return None                 # an engraving's darkness is its own hatching: it is drawn line by line
    x0, y0, w, h = box
    crop = bgr[y0:y0 + h, x0:x0 + w]
    region = None
    if diagnostics.get("scene") == "portrait" and diagnostics.get("faces"):
        region = np.zeros(crop.shape[:2], bool)
        for face in diagnostics["faces"][:2]:
            region |= person_mask(crop, face)
    return Hatcher(crop, diagnostics["mm_per_px"], config, region, fills_only=diagnostics["mode"] == "graphic")


def _tone_plot(hatcher, width, height, config, setting, two_opt=None):
    """(source-px tone paths, machine-mm tone paths in drawing order) for one tone setting."""
    src = hatcher.paths(*setting)
    passes = int(_processing(config).get("two_opt_passes", 2)) if two_opt is None else two_opt
    return src, sort_paths(scale_paths(src, width, height, config), preserve_layers=False, two_opt_passes=passes)


def _tone_settings(n_levels, regions=(True,), factors=TONE_FACTORS):
    """Every tone setting (spacing factor, first level drawn, threshold shift, inside the region)."""
    return [(f, lv, sh, r) for r in regions for sh in TONE_SHIFTS for lv in range(n_levels) for f in factors]


def _choose_tone(hatcher, outline_src, width, height, config, budget_minutes, factors=TONE_FACTORS):
    """The tone setting that best matches the image's darkness within `budget_minutes`.

    Every setting is hatched and timed on its own (greedy order: travel is
    re-optimised for the one chosen; a setting whose ink alone cannot be drawn
    in time is not ordered at all); among those that fit, the one with the
    highest fidelity (plot + outline ink vs the image, seen from afar) wins.
    Returns (setting, minutes, fidelity) or None.
    """
    proc = _processing(config)
    marker = float(proc.get("marker_mm", 2.0))
    feed = float(config.get("motion", {}).get("draw_feed_rate", 3000))
    outline_ink = hatcher.ink_grid(outline_src, marker)
    s = scale_paths([VectorPath(np.array([[0.0, 0.0], [1.0, 0.0]]), "x")], width, height, config)[0].points
    mm_per_px = float(np.linalg.norm(s[1] - s[0]))
    best = None
    regions = (True, False) if hatcher.region is not None else (True,)
    for setting in _tone_settings(len(hatcher.levels), regions, factors):
        src = hatcher.paths(*setting)
        if not src:
            continue
        ink_mm = sum(polyline_length(p.points) for p in src) * mm_per_px
        if ink_mm / feed > budget_minutes:          # at full speed all the way: still too long
            continue
        tone = sort_paths(scale_paths(src, width, height, config), preserve_layers=False, two_opt_passes=0)
        minutes = estimate_minutes(tone, config)[2]
        if minutes > budget_minutes:
            continue
        fid = hatcher.fidelity(src, marker, outline_ink)
        if best is None or fid > best[2]:
            best = (setting, minutes, fid)
    return best


def _plot(bgr, config):
    """One extraction at the config's draw_scale: (ordered machine-mm paths, diagnostics).

    With a tone layer, a photo's outlines keep the time they need up to
    (1 - tone_share) x max_minutes (less TONE_OUTLINE_GIVE); a graphic's keep
    all they need. The tone setting that best matches the image within the
    rest is drawn after them, and the outlines are capped to what that leaves.
    """
    proc = _processing(config)
    source_paths, box, diagnostics = extract_paths(bgr, config)
    width, height = box[2], box[3]
    paths = scale_paths(source_paths, width, height, config)
    paths = simplify_mm(paths, float(proc.get("simplify_mm", 0.3)))
    paths = _overlap_loops(paths, float(proc.get("loop_overlap_mm", 1.5)))
    two_opt = int(proc.get("two_opt_passes", 2))
    paths = sort_paths(paths, preserve_layers=False, two_opt_passes=two_opt)
    joiner = None
    if proc.get("join_strokes", True):
        marker = float(proc.get("marker_mm", 2.0))
        max_gap, visible = float(proc.get("join_max_mm", 10.0)), float(proc.get("join_visible_mm", 0.5))

        def joiner(ps):  # chain at hidden connectors, order the chains, join what ends up adjacent
            chains = chain_strokes(ps, marker, max_gap, visible)
            return join_strokes(sort_paths(chains, preserve_layers=False, two_opt_passes=two_opt),
                                marker, max_gap, visible)
    max_minutes = float(proc.get("max_minutes", MAX_MINUTES))
    hatcher = _tone_hatcher(bgr, box, diagnostics, config)
    outline, tone, info = paths, [], {"applied": False}
    choice = None
    if hatcher is not None:
        share = float(proc.get("tone_share", TONE_SHARE))
        if not 0.0 <= share < 1.0:
            raise ValueError("processing.tone_share must be in [0, 1)")
        wanted = estimate_minutes((joiner or (lambda p: p))(outline), config)[2] if outline else 0.0
        if diagnostics["mode"] == "photo":
            keep = (1.0 - TONE_OUTLINE_GIVE) * min(wanted, (1.0 - share) * max_minutes)
        else:                   # a graphic's lines are its content: its fills get only the time left over
            keep = min(wanted, max_minutes)
        choice = _choose_tone(hatcher, source_paths, width, height, config, max_minutes - keep,
                              TONE_FACTORS if diagnostics["mode"] == "photo" else TONE_GRAPHIC_FACTORS)
    if choice is None:
        paths, diagnostics["time_cap"] = cap_minutes(outline, config, max_minutes, two_opt, prepare=joiner)
    else:
        (factor, first, shift, in_region), tone_minutes, fid = choice
        tone = _tone_plot(hatcher, width, height, config, (factor, first, shift, in_region))[1]
        tone_minutes = estimate_minutes(tone, config)[2]
        cap = max_minutes - tone_minutes
        while True:     # the hop between the two parts can tip the total over: trim the outlines a little more
            paths, diagnostics["time_cap"] = cap_minutes(outline, config, cap, two_opt, prepare=joiner)
            over = estimate_minutes(paths + tone, config)[2] - max_minutes
            if over <= 0 or cap <= 0:
                break
            cap -= over + 0.05
        info = {"applied": True, "factor": factor, "levels": len(hatcher.levels) - first,
                "spacing_mm": round(hatcher.spacing_mm * factor, 2), "shift": shift,
                "minutes": round(tone_minutes, 1),
                "fidelity": round(fid, 3)}
    if hatcher is not None:
        info.update(paths=len(tone), ink_m=round(sum(polyline_length(p.points) for p in tone) / 1000, 2),
                    region="person" if choice and hatcher.region is not None and choice[0][3] else "image")
    kept = len(outline) - diagnostics["time_cap"]["dropped"]
    diagnostics["joins"] = {"strokes": kept, "pen_downs": len(paths), "saved_lifts": kept - len(paths)}
    diagnostics["tone"] = info
    return paths + tone, diagnostics


def _shrinks(config, diagnostics):
    """Whether this drawing shrinks to fit instead of losing strokes (processing.shrink_to_fit)."""
    mode = str(_processing(config).get("shrink_to_fit", "lineart"))
    if mode not in ("lineart", "always", "never"):
        raise ValueError(f"unknown processing.shrink_to_fit: {mode!r}")
    return mode == "always" or (mode == "lineart" and diagnostics["classifier"].get("lineart", False)
                                and diagnostics["mode"] == "graphic")


def process_image(image_path, config, bgr=None):
    """Convert one image into ordered machine-mm paths plus diagnostics.

    `bgr` is the already-loaded image, when the caller has one. Line art (an
    engraving: every line matters) is never thinned to fit: when the ink
    budget or the plot-time cap would drop strokes, the drawing is extracted
    again smaller (processing.shrink_to_fit, draw_scale), up to FIT_PASSES times.
    """
    proc = _processing(config)
    started = time.perf_counter()
    if bgr is None:
        bgr = load_image(image_path)
    paths, diagnostics = _plot(bgr, config)
    scale = float(proc.get("draw_scale", 1.0))
    fit = {"draw_scale": scale, "passes": 1}
    if _shrinks(config, diagnostics):
        max_minutes = float(proc.get("max_minutes", MAX_MINUTES))
        for _ in range(FIT_PASSES - 1):
            c, cap = diagnostics["counts"], diagnostics["time_cap"]
            if c["after_budget"] == c["after_dedupe"] and not cap["applied"]:
                break
            factor = min(1.0, diagnostics["ink_budget_m"] / max(diagnostics["ink_wanted_m"], 1e-6),
                         max_minutes / max(cap["minutes_before"], 1e-6))
            new_scale = max(MIN_DRAW_SCALE, scale * factor * FIT_MARGIN)
            if new_scale >= scale - 1e-3:
                break
            scale = new_scale
            config = {**config, "processing": {**proc, "draw_scale": scale}}
            paths, diagnostics = _plot(bgr, config)
            fit = {"draw_scale": round(scale, 3), "passes": fit["passes"] + 1}
    diagnostics["fit"] = fit

    draw_mm, travel_mm, minutes = estimate_minutes(paths, config)
    diagnostics["source"] = Path(image_path).name
    diagnostics["counts"]["final"] = len(paths)
    diagnostics["layers"] = dict(Counter(path.layer for path in paths))
    if diagnostics["mode"] == "photo":
        diagnostics["polarity_share"] = _polarity_share(paths)
    tone_m = float(diagnostics.get("tone", {}).get("ink_m", 0.0))
    diagnostics.update(ink_m=round(draw_mm / 1000, 2), outline_ink_m=round(draw_mm / 1000 - tone_m, 2),
                       travel_m=round(travel_mm / 1000, 2),
                       est_minutes=round(minutes, 1), **quality_metrics(paths, config))
    diagnostics["seconds"]["total"] = round(time.perf_counter() - started, 2)
    return PipelineResult(paths, diagnostics)


# ------------------------------------------------------------------ outputs
def render_preview(bgr, paths, config, crop=None):
    """Original image | plotted strokes on the board, side by side (BGR uint8)."""
    machine = config.get("machine", {})
    board_w = float(machine.get("work_area_width_mm", 1700))
    board_h = float(machine.get("work_area_height_mm", 1100))
    f = PREVIEW_HEIGHT / board_h
    plot = np.full((PREVIEW_HEIGHT, int(round(board_w * f)), 3), 255, np.uint8)
    flip = machine.get("origin", "top-left") == "bottom-left"
    for path in paths:
        p = path.points.copy()
        if flip:
            p[:, 1] = board_h - p[:, 1]
        cv2.polylines(plot, [np.round(p * f).astype(np.int32).reshape(-1, 1, 2)], False, (0, 0, 0), 1, cv2.LINE_AA)
    h, w = bgr.shape[:2]
    s = min(PREVIEW_HEIGHT / h, PREVIEW_MAX_WIDTH / w)
    small = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    original = np.full((PREVIEW_HEIGHT, small.shape[1], 3), 255, np.uint8)
    top = (PREVIEW_HEIGHT - small.shape[0]) // 2  # a wide strip is centred vertically
    original[top:top + small.shape[0]] = small
    if crop and crop.get("applied"):
        x0, y0 = crop["x0"] * s, crop["y0"] * s + top
        cv2.rectangle(original, (int(x0), int(y0)),
                      (int(x0 + crop["width"] * s), int(y0 + crop["height"] * s)), (0, 0, 255), 1)
    gap = np.full((PREVIEW_HEIGHT, 12, 3), 200, np.uint8)
    return np.hstack([original, gap, plot])


def build_outputs(image_path, output_dir, config):
    """Write <stem>.gcode (validated), <stem>_report.json and <stem>_preview.png."""
    bgr = load_image(image_path)
    result = process_image(image_path, config, bgr)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(image_path).stem
    gcode = generate_gcode(result.paths, config, Path(image_path).name, result.mode)
    assert_valid(result.paths, gcode, config)
    outputs = {
        "gcode": output_dir / f"{stem}.gcode",
        "report": output_dir / f"{stem}_report.json",
        "preview": output_dir / f"{stem}_preview.png",
    }
    outputs["gcode"].write_text(gcode, encoding="utf-8")
    preview = render_preview(bgr, result.paths, config, result.diagnostics["crop"])
    ok, png = cv2.imencode(".png", preview)
    if ok:  # imencode + write_bytes so non-ASCII Windows paths work
        outputs["preview"].write_bytes(png.tobytes())
    report = {
        "diagnostics": result.diagnostics,
        "processing": _processing(config),
        "outputs": {name: str(path) for name, path in outputs.items()},
    }
    outputs["report"].write_text(json.dumps(report, indent=2), encoding="utf-8")
    return result, outputs

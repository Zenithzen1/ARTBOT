"""Tone layer: light and dark drawn as hatching, under the outline strokes.

The outline engines draw where an image has lines and edges. A photo is mostly
shading, so on its own an outline drawing of a suit, a beard or a shadowed
street is empty. The tone layer draws darkness as hatching:

1. darkness map on a board-scale grid (TONE_RES_MM per cell): Lab L,
   edge-preserving smoothing (so tone areas end on the image's edges),
   contrast stretched;
2. one hatch layer per darkness level (processing.tone_levels), each at its own
   angle (processing.tone_angles_deg): parallel lines tone_spacing_mm apart,
   kept where the image is at least that dark. One layer inks about
   marker / spacing of the paper, crossing layers build up darker greys;
3. zigzag chaining: a hatch run is joined to the run on the next line when the
   short connector between their ends stays inside the hatched area, so a
   tone patch plots as a few long zigzags instead of one pen lift per line.
   Straight runs with few corners also suit the firmware, which slows to a
   stop at every corner.

The pipeline fits the layer to the plot-time cap: of the settings (spacing
factor x levels dropped from the lightest) whose plot fits, it takes the one
whose hatching, seen from a few metres (blurred), best matches the image's
darkness (Hatcher.fidelity).

Classical only: OpenCV and NumPy.
"""

import cv2
import numpy as np

from artbot.model import VectorPath

TONE_RES_MM = 1.0           # board mm per darkness-grid cell
SMOOTH_SIGMA_L = 7.0        # bilateral range sigma (Lab L units): steps above this are kept as edges...
SMOOTH_PASSES = 2           # ...over this many passes, spatial sigma = the hatch spacing
STRETCH_PCT = (1.0, 99.0)   # darkness percentiles mapped to 0 and 1...
STRETCH_MIN_RANGE = 0.5     # ...but never stretched more than 1 / this (a flat, grey photo stays grey)
SAMPLE_PX = 0.5             # step along a hatch line (grid cells)
MIN_AREA_SPACINGS = 2.0     # tone patches smaller than (this x spacing)^2 are dropped
GAP_MM = 2.0                # gaps this short inside a hatch run are inked through
MIN_RUN_MM = 4.0            # shorter hatch runs are dots: dropped
LINK_SPACINGS = 2.0         # zigzag connectors at most this many spacings long...
LINK_INSIDE = 0.8           # ...with this share inside the (slightly grown) hatched area
PERSON_GROW_MM = 6.0        # portrait tone mask: the person, grown by this much
VIEW_SIGMA_MM = 6.0         # fidelity: plot and image compared blurred by this much (seen from a few metres)
FIDELITY_CELL_MM = 2.0      # ...on a grid this coarse
FILL_MIN_MM = 5.0           # graphics: dark ink narrower than this is a line (drawn by the outlines), not a fill
FLAT_EDGE_DE = (6.0, 12.0)  # graphics: colour steps (Canny low / high, dE) that bound a flat region...
FLAT_MIN_CELLS = 400        # ...regions of at least this many grid cells (20 x 20 mm)...
FLAT_MAX_STD = 0.06         # ...whose darkness varies this little (uneven light, not shading) take their mean

DEFAULTS = {
    "tone_spacing_mm": 4.0,
    "tone_levels": [0.40, 0.58, 0.76],
    "tone_angles_deg": [135.0, 45.0, 0.0],
    "tone_zigzag": True,
}


def setting(proc, key):
    return proc.get(key, DEFAULTS[key])


def darkness_map(bgr, mm_per_px, spacing_mm):
    """Smoothed, contrast-stretched darkness (0 white .. 1 black) on the TONE_RES_MM grid.

    Returns (dark, f): f = grid cells per source pixel.
    """
    h, w = bgr.shape[:2]
    f = mm_per_px / TONE_RES_MM
    gw, gh = max(2, int(round(w * f))), max(2, int(round(h * f)))
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    light = cv2.resize(lab[:, :, 0], (gw, gh),
                       interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    space = max(1.0, spacing_mm / TONE_RES_MM)
    for _ in range(SMOOTH_PASSES):
        light = cv2.bilateralFilter(light, -1, SMOOTH_SIGMA_L, space)
    dark = 1.0 - light / 100.0
    lo, hi = np.percentile(dark, STRETCH_PCT)
    if hi - lo < STRETCH_MIN_RANGE:     # flat or low-contrast: keep its darkness, stretch at most 1 / range
        lo = float(np.clip(0.5 * (lo + hi) - 0.5 * STRETCH_MIN_RANGE, 0.0, 1.0 - STRETCH_MIN_RANGE))
        hi = lo + STRETCH_MIN_RANGE
    span = hi - lo
    return np.clip((dark - lo) / span, 0.0, 1.0).astype(np.float32), f


def flat_regions(bgr, dark):
    """`dark` with every flat colour region set to its mean darkness.

    Uneven light (a photo of a print, a vignette) makes one flat fill darker
    at one end, and a threshold then cuts its hatching off along a ragged
    line. Regions are bounded by colour steps (Canny on the Lab image at the
    grid's size, FLAT_EDGE_DE); each region of at least FLAT_MIN_CELLS whose
    darkness varies by at most FLAT_MAX_STD (light falling off, not shading)
    takes its mean darkness, so a fill is hatched evenly or not at all.
    """
    gh, gw = dark.shape
    small = cv2.resize(bgr, (gw, gh), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.medianBlur(small, 3).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    lab8 = np.clip(lab + np.array([0.0, 128.0, 128.0], np.float32), 0, 255).astype(np.uint8)
    edges = cv2.Canny(lab8, 4 * FLAT_EDGE_DE[0], 4 * FLAT_EDGE_DE[1], L2gradient=True)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8)) > 0
    n, lbl = cv2.connectedComponents((~edges).astype(np.uint8), connectivity=4)
    if n <= 1:
        return dark
    area = np.bincount(lbl.ravel(), minlength=n)
    mean = np.bincount(lbl.ravel(), weights=dark.ravel().astype(np.float64), minlength=n) / np.maximum(area, 1)
    sq = np.bincount(lbl.ravel(), weights=dark.ravel().astype(np.float64) ** 2, minlength=n) / np.maximum(area, 1)
    std = np.sqrt(np.maximum(sq - mean ** 2, 0.0))
    use = (area >= FLAT_MIN_CELLS) & (std <= FLAT_MAX_STD)   # a ramp or a lit sphere keeps its shading
    use[0] = False                       # label 0: the edges themselves keep their own darkness
    out = dark.copy()
    sel = use[lbl]
    out[sel] = mean[lbl][sel].astype(np.float32)
    return out


def _clean(mask, spacing_px):
    """Drop specks and fill pinholes smaller than a tone patch can show."""
    m = mask.astype(np.uint8)
    k = max(1, int(round(spacing_px / 2)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
    min_area = (MIN_AREA_SPACINGS * spacing_px) ** 2
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    small = np.where(stats[:, cv2.CC_STAT_AREA] < min_area)[0]
    small = small[small > 0]
    if len(small):
        m[np.isin(lbl, small)] = 0
    return m > 0


def _runs(row, gap, min_len):
    """(start, end) index pairs of True runs in `row`, gaps <= gap bridged, runs >= min_len."""
    padded = np.r_[False, row, False].astype(np.int8)
    d = np.diff(padded)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    if not len(starts):
        return []
    merged = [[starts[0], ends[0]]]
    for s, e in zip(starts[1:], ends[1:]):
        if s - merged[-1][1] - 1 <= gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if e - s >= min_len]


def _inside(mask, a, b):
    """Share of the segment a -> b (grid x, y) lying on `mask`."""
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / SAMPLE_PX)) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    q = np.round(a + t * (b - a)).astype(int)
    q[:, 0] = q[:, 0].clip(0, mask.shape[1] - 1)
    q[:, 1] = q[:, 1].clip(0, mask.shape[0] - 1)
    return float(mask[q[:, 1], q[:, 0]].mean())


def hatch(mask, angle_deg, spacing_px, phase=0.0, zigzag=True, gap_px=2.0, min_run_px=4.0):
    """Hatch lines filling `mask` (grid bool) as polylines in grid (x, y) coordinates."""
    gh, gw = mask.shape
    theta = np.radians(angle_deg)
    u = np.array([np.cos(theta), np.sin(theta)])
    n = np.array([-u[1], u[0]])
    corners = np.array([[0, 0], [gw - 1, 0], [0, gh - 1], [gw - 1, gh - 1]], float)
    cn, cu = corners @ n, corners @ u
    offsets = np.arange(cn.min() + (phase % 1.0) * spacing_px, cn.max() + 1e-9, spacing_px)
    ts = np.arange(cu.min(), cu.max() + SAMPLE_PX, SAMPLE_PX)
    if not len(offsets) or not len(ts):
        return []
    xs = offsets[:, None] * n[0] + ts[None, :] * u[0]
    ys = offsets[:, None] * n[1] + ts[None, :] * u[1]
    xi, yi = np.round(xs).astype(int), np.round(ys).astype(int)
    valid = (xi >= 0) & (xi < gw) & (yi >= 0) & (yi < gh)
    on = np.zeros(xs.shape, bool)
    on[valid] = mask[yi[valid], xi[valid]]
    gap = int(round(gap_px / SAMPLE_PX))
    min_len = int(round(min_run_px / SAMPLE_PX))
    link_px = LINK_SPACINGS * spacing_px
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 if zigzag else None

    chains = []          # each: list of points (grid x, y)
    open_ends = []       # (chain index, end point) of chains that ended on the previous line
    for k in range(len(offsets)):
        runs = _runs(on[k], gap, min_len)
        flip = k % 2 == 1
        new_ends = []
        used = set()
        for s, e in (reversed(runs) if flip else runs):
            a = offsets[k] * n + ts[s] * u
            b = offsets[k] * n + ts[e] * u
            if flip:
                a, b = b, a
            best, best_d = None, link_px
            if zigzag:
                for ci, end in open_ends:
                    d = float(np.linalg.norm(a - end))
                    if ci not in used and d <= best_d and _inside(grown, end, a) >= LINK_INSIDE:
                        best, best_d = ci, d
            if best is None:
                chains.append([a, b])
                best = len(chains) - 1
            else:
                chains[best].extend([a, b])
            used.add(best)
            new_ends.append((best, b))
        open_ends = new_ends
    return [np.array(c) for c in chains]


class Hatcher:
    """The tone layer of one image, at any spacing factor and number of levels."""

    def __init__(self, bgr, mm_per_px, config, region=None, fills_only=False):
        proc = (config or {}).get("processing", {}) or {}
        self.spacing_mm = float(setting(proc, "tone_spacing_mm"))
        self.levels = [float(v) for v in setting(proc, "tone_levels")]
        self.angles = [float(v) for v in setting(proc, "tone_angles_deg")]
        self.zigzag = bool(setting(proc, "tone_zigzag"))
        if self.spacing_mm <= 0 or not self.levels:
            raise ValueError("tone needs tone_spacing_mm > 0 and at least one tone level")
        if len(self.angles) < len(self.levels):
            raise ValueError("tone_angles_deg needs one angle per tone level")
        self.dark, self.f = darkness_map(bgr, mm_per_px, self.spacing_mm)
        self.dark = flat_regions(bgr, self.dark)            # each flat fill hatched evenly
        if fills_only:      # a drawing's lines are its outlines' job: hatch only areas wider than FILL_MIN_MM
            k = max(1, int(round(FILL_MIN_MM / TONE_RES_MM)))
            self.dark = cv2.morphologyEx(self.dark, cv2.MORPH_OPEN,
                                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k | 1, k | 1)))
        self.region = None
        if region is not None:
            gh, gw = self.dark.shape
            r = cv2.resize(region.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST)
            k = max(1, int(round(PERSON_GROW_MM / TONE_RES_MM)))
            self.region = cv2.dilate(r, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0

    def paths(self, factor=1.0, first_level=0, shift=0.0, in_region=True):
        """VectorPaths in source pixels: spacing x factor, levels from `first_level` on,
        every level's darkness threshold raised by `shift` (only the darkest areas),
        inside the region (when there is one and `in_region`) or everywhere."""
        spacing_px = self.spacing_mm * factor / TONE_RES_MM
        out = []
        for i in range(first_level, len(self.levels)):
            mask = self.dark >= min(0.98, self.levels[i] + shift)
            if self.region is not None and in_region:
                mask &= self.region
            mask = _clean(mask, spacing_px)
            if not mask.any():
                continue
            j = i - first_level             # the lightest layer drawn always takes the first angle
            for pts in hatch(mask, self.angles[j], spacing_px, phase=j / max(1, len(self.levels)),
                             zigzag=self.zigzag, gap_px=GAP_MM / TONE_RES_MM,
                             min_run_px=MIN_RUN_MM / TONE_RES_MM):
                out.append(VectorPath(pts / self.f, "tone", source="tone",
                                      metadata={"tone_level": i, "strength": 0.0}))
        return out

    def target(self):
        """The darkness the tone layer aims at: the whole image's, seen from afar.

        A portrait's region is a choice the fit makes against this target: a
        white backdrop scores the same either way, a black one (Curie: the coat
        merges with it and the person mask misses the body) favours shading all.
        """
        if not hasattr(self, "_target"):
            self._target = self._view(self.dark)
        return self._target

    def _view(self, grid):
        """`grid` seen from afar: reduced to FIDELITY_CELL_MM cells and blurred by VIEW_SIGMA_MM."""
        cell = FIDELITY_CELL_MM / TONE_RES_MM
        gh, gw = grid.shape
        small = cv2.resize(grid.astype(np.float32), (max(2, int(gw / cell)), max(2, int(gh / cell))),
                           interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (0, 0), VIEW_SIGMA_MM / FIDELITY_CELL_MM)

    def fidelity(self, paths, marker_mm, extra=None):
        """Correlation of the plotted ink (tone `paths` in source px, plus `extra` ink on the
        same grid) with the target darkness, both seen from afar: 1 = same light and dark."""
        ink = np.zeros(self.dark.shape, np.uint8) if extra is None else extra.copy()
        t = max(1, int(round(marker_mm / TONE_RES_MM)))
        for p in paths:
            cv2.polylines(ink, [np.round(p.points * self.f * 16).astype(np.int32).reshape(-1, 1, 2)], False, 255,
                          t, cv2.LINE_AA, 4)
        a, b = self._view(ink / 255.0).ravel(), self.target().ravel()
        if a.std() < 1e-9 or b.std() < 1e-9:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    def ink_grid(self, paths, marker_mm):
        """Ink of other strokes (source px) on this layer's grid, for fidelity(extra=...)."""
        ink = np.zeros(self.dark.shape, np.uint8)
        t = max(1, int(round(marker_mm / TONE_RES_MM)))
        for p in paths:
            cv2.polylines(ink, [np.round(p.points * self.f * 16).astype(np.int32).reshape(-1, 1, 2)], False, 255,
                          t, cv2.LINE_AA, 4)
        return ink

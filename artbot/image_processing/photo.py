"""Photo branch: colour photograph -> single-stroke polylines for the plotter.

Two engines share one vectoriser (skeleton graph -> small cycles closed ->
junction pairing -> gap bridging where the image supports it -> arc-length
smoothing -> zigzag stretches cut out -> length test that grows with the
texture energy under the curved part of a stroke and with faintness ->
long nearly-straight runs drawn as exact chords):

method="ridges" (default, from dual_polarity_ridges)
    PCA of the Lab pixels gives P1 (dominant contrast axis, ~lightness) and P2
    (next opponent axis, ~yellow-blue). An oriented line detector runs on each
    channel AND on its negative (P1+ bright lines, P1- dark lines, P2+/P2-
    colour lines); a Di Zenzo gradient on (P1, P2) gives polarity-free step
    edges. A ridge is kept only where it dominates its flank edges (thin bars
    -> one centreline, wide bands -> two outlines) and the flanks of every
    accepted line are removed, so nothing is drawn twice. Iso-orientation
    surround inhibition damps repeated parallel marks (paving, foliage) and a
    local contrast gain lifts faint structure in quiet areas; a bar must also
    show its profile locally, so a dashed line is not drawn across its gaps.
    A DETAIL source (graphic_router's photo branch: rolling-guidance filter,
    chroma-boosted Di Zenzo tensor, locally normalised strength damped where
    fine edges are dense, Canny at percentile hysteresis) adds the faint
    architectural grids (canopy coffers, transoms, clerestory panes). Fusion
    order: closed detail outlines, ridge centrelines, open detail edges, the
    ridge engine's own edges; each later stroke keeps only what does not run
    beside an earlier one, so nothing is drawn twice.

method="structure" (from structure_saliency)
    Reflect-padded L0 smoothing, Di Zenzo Lab tensor x coherence saliency,
    Canny NMS + hysteresis, plus FastLineDetector straight lines where no
    stroke exists yet and the ink density is low.

Paths come back in SOURCE pixel coordinates with layer "edge" or "line",
metadata["strength"] (1.0 = at the detection threshold) and
metadata["polarity"] ("P1+", "P1-", "P2+", "P2-" for ridge centrelines,
"edge" for step edges).
"""

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from artbot.image_processing.regions import detect_faces, grow, person_mask, share_in_boxes
from artbot.image_processing.vectorize import (is_closed, polyline_length, smooth_polyline,
                                               trace_skeleton, wiggle)
from artbot.model import VectorPath

# --- marker scale ---------------------------------------------------------------
# Every length below is in "reference millimetres": board mm for the 2 mm
# reference marker the engine was tuned with. A marker of m mm scales them all
# by m / REFERENCE_MARKER_MM (extract_photo divides the board scale by it), so
# a 1 mm marker resolves detail half as large. The drawing is the one the
# reference marker would make on a board twice the size.
REFERENCE_MARKER_MM = 2.0

# --- ridges: working resolution and detectors --------------------------------
TARGET_MM_PER_PX = 1.25           # working pixel ~ marker width on the board
LINE_DETECTOR = "steger"          # "steger": centre-line test + polarity-aware widths; "kernel": as before
STEGER_T_MAX = 0.75               # a line point's cross-section extremum lies within this (px) of it
                                  # (Steger uses 0.5; an even-width bar centres on a pixel boundary)
WIDTH_REACH_K, WIDTH_REACH_C = 2.0, 2.0   # bar edges are searched within K * sigma + C px of the centre
W_OUTLINE_BRIGHT_MM = 5.0         # a bright (or colour) bar at least this wide is drawn as its two
W_OUTLINE_DARK_MM = 10.0          # outlines, a dark bar from this width: ink reads as a dark line
BORDER_PX = 4                     # never draw this close to the image edge
RIDGE_SIGMAS = (1.0, 1.5, 2.2, 3.2, 4.5)   # line half-widths ~2-20 mm
EDGE_SIGMAS = (1.5, 2.5)
ELONGATION = 2.5                  # line kernel length / width (rejects blobs)
N_ORIENT = 12
EDGE_DISCOUNT = 1.0               # subtract step-edge energy from the line response
LOCAL_RATIO = 0.5                 # the bar must be there locally: its profile across (centre
LOCAL_FLANK = 2.0                 # minus flanks this many sigmas away) >= this x the response

# --- ridges: fusion weights (Delta-E contrast units) -------------------------
W_RIDGE_BRIGHT = 1.0
W_RIDGE_DARK = 1.0
CHROMA_WEIGHT = 1.0               # P2 relative to P1
W_EDGE = 0.85
RIDGE_DOMINANCE = 0.6             # ridge must reach 0.6 x its flank edges
FLANK_RATIO = 0.5                 # an edge is a flank if ridge >= 0.5 x edge
FLANK_K, FLANK_C = 2.0, 2.0       # flank radius = K * sigma + C (px)
FLANK_LINE_MM = 25.0              # only lines this long veto their flanks

# --- ridges: texture control --------------------------------------------------
SURROUND_SIGMAS = (1.5, 7.0)      # annulus inner / outer (px)
SURROUND_BINS = 8
SURROUND_GAIN = 4.0
LOCAL_GAIN_GAMMA = 0.5
LOCAL_GAIN_SIGMA = 20.0
LOCAL_GAIN_FLOOR = 4.0
LOCAL_GAIN_MAX = 2.0

# --- ridges: thresholds -------------------------------------------------------
T_HIGH = 9.0                      # a stroke needs one pixel this strong...
T_LOW = 2.0                       # ...and continues while above this

# --- ridges: detail source (graphic_router's photo branch) ---------------------
D_RGF_SIGMA_SPACE = 3.0           # rolling guidance filter: removes texture, keeps edges
D_RGF_SIGMA_COLOR = 18.0
D_RGF_ITERS = 4
D_CHROMA = 1.6                    # Lab a/b weight relative to L
D_NORM_MM = 12.0                  # local-mean contrast normalisation window
D_DENSITY_MM = 8.0                # fine-edge density window...
D_DENSITY_REF = 0.12              # ...density at which detail strength halves
D_HIGH_PCT = 93.0                 # Canny hysteresis percentiles of the strength
D_LOW_PCT = 82.0
D_MAG_FLOOR = 2.3                 # min median colour gradient (dE/px) along a stroke...
D_MAG_REF = 4.0                   # ...open strokes fainter than this need (ref/mag)^2 x the length
D_MIN_STROKE_MM = 22.0
D_MAX_ZIGZAG = 0.08               # detail edges may zigzag a little more (coffer corners)
D_SMOOTH_MM = 3.0                 # detail smoothing (zigzag splitting needs the staircase gone)
D_DUP_MM = 3.5                    # a stroke closer than this to an earlier one is a duplicate...
D_KEEP_WHOLE = 0.75               # ...unless this share of it is free (crossings, T-joints)
D_LINE_DUP_MM = 5.0               # a ridge centreline this close to a detail outline is that bar's middle
D_HOLE_MM = 15.0                  # shorter duplicate stretches inside a stroke are kept (no dashes)
D_BAR_MM = 12.0                   # a closed loop this narrow is a solid bar: nothing inside it

# --- ridges: ground band (asphalt / paving) and painted road bars ---------------
GROUND_GRAIN = (0.3, 2.5)         # median fine-grain |L - blur(L)| of a road surface (Lab L)...
GROUND_CHROMA = 8.0               # ...which is grey (mean Lab chroma below this)...
GROUND_STRUCT = 1.2               # ...and carries no structure (median smoothed L gradient, /px)
GROUND_WIN_MM = 19.0              # window of those medians
GROUND_SPAN = 0.5                 # the band touches the bottom edge and spans this share of the width
GROUND_SHARE = 0.5                # open strokes with this share in the band must be straight:
GROUND_STRAIGHT_TOL_MM = 1.5      # runs within this of a chord...
GROUND_STRAIGHT_MIN_MM = 40.0     # ...at least this long are kerbs / joints; the rest is asphalt grain
GROUND_KEEP_WHOLE = 0.8           # a stroke this straight overall is kept as it is
GROUND_MIN_STRENGTH = 1.45        # ...and inside the band needs this contrast (x threshold): grain is faint
GROUND_ERODE_MM = 8.0             # lines on the band's rim (wall bases, kerb tops) are not grain
BAR_BG_MM = 20.0                  # painted bar: brighter (P1) than the local background (this sigma)...
BAR_DELTA = 12.0                  # ...by this many Lab units...
BAR_K = 1.6                       # ...and by this many local standard deviations
BAR_WIDTH_MM = (3.0, 14.0)        # bar width range...
BAR_LEN_MM = (18.0, 160.0)        # ...length range...
BAR_ELONGATION = 2.5              # ...length / width at least...
BAR_FILL = 0.6                    # ...and it fills its rotated box (a compact bar, not a blob)
BAR_GROUND_SHARE = 0.6            # its surroundings lie in the ground band...
BAR_GROUND_REACH_MM = 12.0        # ...grown by this much (the band has holes around the bars)
BAR_STRENGTH = 3.0                # bars are certain: strength as if 3x the threshold

# --- structure engine ---------------------------------------------------------
S_WORK_LONG = 1200                # long side of the working image (px)
S_L0_LAMBDA = 0.02                # L0 smoothing strength (texture removal)
S_SIGMA = 2.0                     # gradient scale (px)
S_RHO = 4.0                       # tensor integration scale for coherence
S_CHROMA = 1.5                    # Lab a/b weight relative to L
S_HIGH_PCT = 92.0                 # hysteresis high = this percentile of saliency
S_LOW_RATIO = 0.4
S_FINE_LINES = True               # FastLineDetector layer
S_FINE_LAMBDA = 0.003
S_FLD_MIN_PX = 12
S_FLD_CHROMA_GAIN = 3.0
S_FLD_MERGE_DEG = 3.0
S_FLD_MERGE_OFFSET_PX = 1.5
S_FLD_GAP_MM = 12.0
S_FINE_MIN_MM = 22.0
S_DUP_PX = 3                      # fine line closer than this to a stroke = duplicate
S_DENSITY_WIN_MM = 40.0
S_DENSITY_MAX = 0.045             # max local ink fraction before fine lines stop
S_MIN_STROKE_MM = 15.0            # structure_saliency's base stroke length
S_TWIN_MM = 6.0                   # a parallel stroke this close is the same line drawn twice...
S_TWIN_DEG = 20.0                 # ...when within this angle of it...
S_TWIN_SHARE = 0.7                # ...over this share of its length: the stronger one stays
S_TWIN_HOLE_MM = 10.0             # a stroke's own folded-back stretch shorter than this stays
S_TWIN_MIN_MM = 15.0              # pieces left after cutting a fold-back must be this long
S_HATCH_DEG = 5.0                 # open stroke ends this aligned...
S_HATCH_OFFSET_PX = 1.5           # ...this close to each other's line...
S_HATCH_GAP_MM = 12.0             # ...and this close together are one line: joined
S_HATCH_TAN_MM = 6.0              # end direction measured over this much stroke
S_HATCH_CROSS_GAP_MM = 26.0       # a longer gap is joined only where another stroke crosses it,
S_HATCH_SUPPORT = 0.4             # its mean saliency (x threshold) is this high, or both
S_HATCH_GAP_FRAC = 0.5            # strokes are this many times longer than the gap

# --- shared vectoriser --------------------------------------------------------
SPUR_MM = 10.0
BRIDGE_MM = 28.0                  # aligned stroke ends this close are joined
BRIDGE_ANGLE_DEG = 40.0
JOIN_ANY_MM = 5.0
SMOOTH_MM = 3.0                   # arc-length Gaussian sigma
MIN_STROKE_MM = 25.0              # base length; grows with the texture under the stroke
TEXTURE_REF = 4.0                 # texture energy at which the required length doubles
WEAK_REF = 1.5                    # open strokes fainter than this (x threshold) need more length
LOOP_TEXTURE_RELIEF = 2.0         # closed loops tolerate this much more texture
WIGGLE_CHORD_MM = 3.0
MAX_WIGGLE = 0.08                 # rad per board mm on WIGGLE_CHORD_MM chords (loops)
LOOP_ZIGZAG_ONLY = True           # ...counting only back-and-forth turning (a circle passes at any size)
LOOP_CALM_FLOOR = 0.5             # a loop that turns one way still pays this share of its texture
                                  # (eyes: texture 0.5-5; knitwear loops: 7-27, measured on einstein)
LOOP_STRENGTH_REF = 2.0           # ...divided by strength / this when stronger (knitwear loops: 1-2.9)
MAX_ZIGZAG = 0.05                 # back-and-forth rad per board mm (open strokes)...
WIGGLE_WINDOW_MM = 15.0           # ...averaged over this much stroke
GAP_SUPPORT = 0.12                # long bridges need this mean support (x threshold) in the gap
STRAIGHT_TOL_MM = 1.5             # stroke runs within this of a chord...
STRAIGHT_MIN_MM = 25.0            # ...at least this long are drawn dead straight,
ARC_MIN_MM = 0.4                  # ...unless they bulge to one side by this much on average
ARC_SHARE = 0.5                   # ...and that bulge is this share of their largest deviation (an arc)

# texture ceiling (processing.photo_regions): water, foliage, knitwear, hair
# and gravel come out as many short strokes packed close together. On
# portraits and textured scenes (scene_kind) no cell may hold more than
# TEX_CELL_INK_MM of short-stroke ink; structured scenes keep every stroke.
TEX_CELL_MM = 30.0                # cell side
TEX_SHORT_MM = 150.0              # strokes shorter than this can be texture
TEX_CELL_INK_MM = 12.0            # a cell keeps at most this much of them (strongest first)
TEX_SCENE_SHARE = 0.15            # a scene with this share of its ink in short curved strokes is textured
TEX_PORTRAIT_SHARE = 0.25         # a portrait is thinned from this share (hair, beard, tweed: Einstein 0.32,
                                  # Curie 0.44); clean portraits (Glover 0.19, Ride 0.21) keep their folds
SIL_EDGE_DE = 1.5                 # portrait silhouette: drawn only where the image shows an edge
                                  # (median dE/px over SIL_RUN_MM) - GrabCut can wander in flat areas
SIL_RUN_MM = 15.0
SIL_MIN_MM = 40.0                 # silhouette runs shorter than this are dropped
SIL_STRENGTH = 2.0                # silhouette strength (x threshold): it outranks texture in every cap
FACE_PROTECT_PAD = 0.25           # a portrait face, grown by this share, is never thinned
MAX_STROKES = 380                 # pen lifts are plot time: past this, the weakest
LOOP_BONUS = 1.5                  # strength x sqrt(length) go first (closed shapes x this)
# lattice repair (open coffer fragments -> closed cells; strokes cutting across cells)
LOOP_GAP_MM = 5.5                 # open stroke ends this close and not pointing apart: close it
LOOP_FACE_MIN = 0.0               # min sum of cos(each end direction, way to the other end)
LOOP_END_MM = 3.0                 # end direction measured over this much stroke
CELL_GAP_MM = 65.0                # a U / C (one cell side missing) is closed by its chord...
CELL_GAP_FRAC = 0.75              # ...if the gap is at most this share of its length,
CELL_FACE_MIN = -0.35             # ...its ends do not point apart,
CELL_CHORD_MAG = 1.4              # ...and the image has an edge (median dE/px) along the chord
CELL_CHORD_DRAWN = 0.5            # ...that is not mostly drawn by another stroke already
CELL_CHORD_DUP_MM = 1.5           # ...(within this distance)
CELL_SOLIDITY = 0.85              # a cell is convex-ish,
CELL_MIN_WIDTH_MM = 7.0           # not a sliver (a 2 mm marker would fill it)
CELL_MAX_MM = 110.0               # and not a whole facade
CROSS_MIN_CELLS = 2               # an open stroke cutting through this many closed cells...
CROSS_ANGLE_DEG = 15.0            # ...off both of each cell's edge directions by more than this...
CROSS_MIN_RUN_MM = 4.0            # ...for at least this long inside each, loses those runs
CROSS_INSET_MM = 2.0              # the cell outline band (this wide) does not count as inside

# --- ridges: foliage / reflection gate and collinear bridging ----------------
FOLIAGE_GATE = True               # trim curved strokes in green, textured regions
FOLIAGE_GREEN_A = 3.0             # Lab -a (green) above this counts...
FOLIAGE_GREEN_SPAN = 4.0          # ...fully green this much higher
FOLIAGE_YELLOW_B = 0.5            # leaves are yellow-green (b > 0); tinted glass is cyan (b < 0)
FOLIAGE_TEX_REF = 6.0             # texture energy at which a green area is surely foliage
FOLIAGE_TEX_FLOOR = 0.0           # share of the likelihood a smooth green area still gets
FOLIAGE_SIGMA_PX = 4.0            # spread of the green evidence (crown, not single leaves)
FOLIAGE_MIN_AREA_MM2 = 5000.0     # foliage patches smaller than this are glints / reflections
FOLIAGE_T = 0.3                   # likelihood above which a stroke stretch is in foliage
FOLIAGE_AXIS_DEG = 8.0            # straight runs this close to horizontal / vertical are frames
FOLIAGE_RUN_MM = 40.0             # ...and at least this long (stems and twigs are shorter)
FOLIAGE_RUN_TOL_MM = 2.0          # (straightness tolerance of such a run)
FOLIAGE_MIN_SHARE = 0.15          # strokes with less than this in foliage are left alone
FOLIAGE_FRAME_SIDE_MM = 12.0      # closed loops whose sides (this long) are H/V...
FOLIAGE_FRAME_TOL_MM = 2.5        # (side straightness tolerance)
FOLIAGE_FRAME_TILT_DEG = 15.0     # (perspective of a receding face)
FOLIAGE_FRAME_SHARE = 0.6         # ...for this share of their length are frames: kept whole
FOLIAGE_HOLE_MM = 12.0            # shorter dropped stretches between kept runs stay (corners)
BRIDGE_COLLINEAR = True           # join collinear H/V segments across occluded gaps
BRIDGE_SEG_MM = 12.0              # segments at least this long take part
BRIDGE_GAP_MIN_MM = 6.0
BRIDGE_GAP_MAX_MM = 150.0
BRIDGE_HIT_MM = 3.5               # the bridge ends at a stroke this close to its line
BRIDGE_PARTNER_MM = 12.0          # a stroke along the line for this long ends the bridge (crossings do not)
BRIDGE_MAX_TILT_DEG = 12.0        # only near-horizontal segments are carried on (stems are vertical)
BRIDGE_EDGE_MIN = 4.0             # gradient across the line (dE/px) that counts as evidence
BRIDGE_SUPPORT = 0.7              # share of the gap that must show it
BRIDGE_MAX_MISS_MM = 15.0         # longest stretch of the gap without that evidence
BRIDGE_OPEN_MIN_MM = 25.0         # a bridge with no stroke at its far end must be this long...
BRIDGE_OPEN_SUPPORT = 0.75        # ...and this well supported
BRIDGE_FREE = 0.7                 # share of the gap not drawn yet
BRIDGE_FOLIAGE_SHARE = 0.3        # share of the gap that must be foliage / reflection (the occluder)
# sliver cleanup (ridges, after the stroke cap): a 2 mm marker fills anything narrower
SLIVER_MM = 3.5                   # closed loops / folded-back stroke parts narrower than this...
SLIVER_ELONG = 3.0                # ...(loops: half-perimeter >= this x width) become one centreline
SLIVER_KEEP_MM = 8.0              # pieces left over after removing a fold shorter than this go
SLIVER_FOLD_DOT = -0.8            # tangents this antiparallel count as a fold
CURL_CHORD_MM = 6.0               # open strokes, turning measured on chords this long...
CURL_BOX_MM = 21.0                # ...in a box smaller than this, turning > CURL_TURN: a doodle
CURL_TURN = np.pi
CLOSE_GAP_MM = 6.0                # an open stroke whose ends are this close, one facing the other, is closed
CLOSE_FACING_DOT = 0.0

LABELS = ("P1+", "P1-", "P2+", "P2-", "edge")


# ------------------------------------------------------------------ helpers
def _resize(img, f):
    h, w = img.shape[:2]
    size = (max(8, round(w * f)), max(8, round(h * f)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)


def _sample(img, p):
    ip = np.round(p).astype(int)
    return img[ip[:, 1].clip(0, img.shape[0] - 1), ip[:, 0].clip(0, img.shape[1] - 1)]


def _hysteresis(mask_lo, mask_hi):
    """8-connected components of mask_lo that contain a mask_hi pixel."""
    lbl, n = ndi.label(mask_lo, structure=np.ones((3, 3)))
    if not n:
        return mask_lo
    hit = np.zeros(n + 1, bool)
    hit[np.unique(lbl[mask_hi & mask_lo])] = True
    hit[0] = False
    return hit[lbl]


def _drop_small(mask, min_px):
    lbl, n = ndi.label(mask, structure=np.ones((3, 3)))
    if not n:
        return mask
    size = ndi.sum(mask, lbl, range(1, n + 1))
    return np.r_[False, np.asarray(size) >= min_px][lbl]


def _nms(strength, theta):
    """Keep pixels that are maxima across the stroke (theta = normal angle)."""
    ang = (np.rad2deg(theta) + 180.0) % 180.0
    q = ((ang + 22.5) // 45).astype(int) % 4
    p = np.pad(strength, 1)
    c = p[1:-1, 1:-1]
    h, w = strength.shape
    keep = np.zeros(strength.shape, bool)
    for k, ((dy1, dx1), (dy2, dx2)) in enumerate((((0, 1), (0, -1)), ((1, 1), (-1, -1)),
                                                   ((1, 0), (-1, 0)), ((1, -1), (-1, 1)))):
        a = p[1 + dy1:1 + dy1 + h, 1 + dx1:1 + dx1 + w]
        b = p[1 + dy2:1 + dy2 + h, 1 + dx2:1 + dx2 + w]
        keep |= (q == k) & (c >= a) & (c >= b)
    return keep & (strength > 0)


def _texture_energy(work):
    """Isotropic band-pass energy x (1 - coherence): high on foliage, gravel and
    reflections, low on walls, sky and straight structural edges."""
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2Lab).astype(np.float32)
    hp = lab - cv2.GaussianBlur(lab, (0, 0), 2.0)
    energy = np.sqrt(cv2.GaussianBlur((hp ** 2).sum(2), (0, 0), 8))
    _, _, coh = _tensor(cv2.GaussianBlur(lab, (0, 0), 0.7), 0.7, 6.0)
    return energy * (1 - coh)


def _tensor(img, sigma, rho):
    """Di Zenzo colour tensor: magnitude, normal angle, coherence."""
    sm = cv2.GaussianBlur(img, (0, 0), sigma)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = (gx * gx).sum(2), (gy * gy).sum(2), (gx * gy).sum(2)
    disc = np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy)
    mag = np.sqrt(np.maximum(0.5 * (jxx + jyy + disc), 0))
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    sxx, syy, sxy = (cv2.GaussianBlur(j, (0, 0), rho) for j in (jxx, jyy, jxy))
    coh = np.sqrt((sxx - syy) ** 2 + 4 * sxy * sxy) / (sxx + syy + 1e-3)
    return mag, theta, coh


def _to_source(strokes, src_shape, work_shape):
    """Work-pixel strokes -> source pixels (pixel centres line up: (q + 0.5) * s - 0.5)."""
    scale = np.array([src_shape[1] / work_shape[1], src_shape[0] / work_shape[0]])
    return [((q + 0.5) * scale - 0.5, closed, s, label) for q, closed, s, label in strokes]


# ------------------------------------------------------------- shared vectoriser
def _arc(p):
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]


def _cut(p, s, a, b):
    """Part of polyline p (arc lengths s) between arc lengths a and b."""
    inside = (s > a) & (s < b)
    ends = [np.array([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]) for t in (a, b)]
    return np.vstack([ends[0], p[inside], ends[1]])


def _calm_parts(q, chord_px, window, limit):
    """Split an open stroke where it zigzags (back-and-forth turning per px
    over `window` chords above `limit`); a structural edge that runs into
    foliage keeps its clean part instead of being rejected whole."""
    s = _arc(q)
    n = int(s[-1] // chord_px)
    if n < 3:
        return [q]
    t = np.arange(n + 1) * chord_px
    r = np.stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], 1)
    a = np.arctan2(*np.diff(r, axis=0).T[::-1])
    turn = (np.diff(a) + np.pi) % (2 * np.pi) - np.pi                 # at chord vertices 1..n-1
    # back-and-forth turning: |turn| that cancels out within the window. A
    # corner or an arc turns one way (0); a zigzag or a scribble does not.
    total = ndi.uniform_filter1d(np.abs(turn), size=window, mode="nearest")
    net = np.abs(ndi.uniform_filter1d(turn, size=window, mode="nearest"))
    local = (total - net) / chord_px
    good = np.r_[local[0], local, local[-1]] <= limit                   # per vertex 0..n
    parts, i = [], 0
    while i <= n:
        if not good[i]:
            i += 1
            continue
        j = i
        while j + 1 <= n and good[j + 1]:
            j += 1
        hi = s[-1] if j == n else t[j]
        if hi - t[i] > 0:
            parts.append(_cut(q, s, t[i], hi))
        i = j + 1
    return parts


def _loop_zigzag(q, chord_px):
    """Back-and-forth turning of a closed loop per px, on chords of chord_px.

    A circle, an eye, a coffer or a window turns one way all round (the net
    turning is the whole 2 pi): 0. A foliage or gravel loop also turns back
    and forth: what it turns beyond its net is the score. (wiggle() counts all
    turning, so it rejected every circle of radius under 1 / MAX_WIGGLE.)
    """
    s = _arc(q)
    if chord_px <= 0 or s[-1] < 3 * chord_px:
        return 0.0
    t = np.arange(0.0, s[-1] + 1e-9, chord_px)
    r = np.stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], 1)
    a = np.arctan2(*np.diff(r, axis=0).T[::-1])
    turn = (np.diff(np.r_[a, a[:1]]) + np.pi) % (2 * np.pi) - np.pi   # wraps round the loop
    return float(np.abs(turn).sum() - abs(turn.sum())) / (len(turn) * chord_px)


def _is_arc(run, arc_px):
    """A run bulges to one side of its chord (an arc: a jaw, a dome, a lens-bent
    edge), as opposed to wobbling about it (pixel noise on a straight edge)."""
    a, b = run[0], run[-1]
    d = b - a
    n = np.hypot(*d)
    if n < 1e-9 or len(run) < 3:
        return False
    dev = ((run[:, 0] - a[0]) * d[1] - (run[:, 1] - a[1]) * d[0]) / n
    bulge = abs(float(np.mean(dev)))
    return bulge >= arc_px and bulge >= ARC_SHARE * float(np.max(np.abs(dev)))


def _straighten(q, closed, tol_px, min_px, arc_px=None):
    """Replace every run that stays within tol_px of a chord of min_px or more
    by the chord itself (columns, fascias and mullions lose their wobble);
    curves, whose chords are short at this tolerance, keep their points, and
    so do long shallow arcs (arc_px: see _is_arc) such as a jaw or a cheek.
    Returns (points, share of the length that is straight runs)."""
    if len(q) < 3:
        return q, 1.0
    pts = q[:-1] if closed else q
    if len(pts) < 3:
        return q, 1.0
    approx = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), float(tol_px), closed).reshape(-1, 2)
    # indices of the DP vertices in the original (DP keeps original points)
    d = np.linalg.norm(pts[None, :, :].astype(np.float32) - approx[:, None, :], axis=2)
    idx = np.sort(np.unique(np.argmin(d, axis=1)))
    if closed:
        idx = np.r_[idx, idx[0] + len(pts)]
        pts = np.vstack([pts, pts])
    out = [pts[idx[0]][None]]
    straight = 0.0
    for i, j in zip(idx[:-1], idx[1:]):
        chord = float(np.linalg.norm(pts[j] - pts[i]))
        if chord >= min_px and not (arc_px and _is_arc(pts[i:j + 1], arc_px)):
            out.append(pts[j][None])
            straight += chord
        else:
            out.append(pts[i + 1:j + 1])
    r = np.vstack(out)
    if closed:
        r[-1] = r[0]
    elif idx[-1] < len(pts) - 1:
        r = np.vstack([r, pts[idx[-1] + 1:]])
    elif idx[0] > 0:
        r = np.vstack([pts[:idx[0]], r])
    return r, min(1.0, straight / max(polyline_length(q), 1e-9))


def _vectorise(mask, strength, source, tex, mmpp, min_mm, support=None, smooth_mm=SMOOTH_MM,
               max_zigzag=MAX_ZIGZAG):
    """Binary stroke mask -> [(points, closed, strength, label)] in work pixels.

    Zigzag stretches are cut out of open strokes; a remaining piece must be
    longer than min_mm x (1 + (texture/TEXTURE_REF)^2), longer still when it
    is faint (x WEAK_REF/strength). Smooth closed loops are coherent shapes:
    no faintness penalty and LOOP_TEXTURE_RELIEF x the texture tolerance.
    Straight runs are architecture, not texture: only the curved share of a
    piece counts toward its texture. Straight runs are drawn as chords.
    strength is the mean of `strength` along the piece and label the
    length-weighted majority of `source` (an index into LABELS).
    """
    polys = trace_skeleton(skeletonize(mask), spur_px=SPUR_MM / mmpp, bridge_px=BRIDGE_MM / mmpp,
                           bridge_angle_deg=BRIDGE_ANGLE_DEG, join_any_px=JOIN_ANY_MM / mmpp,
                           gap_map=support, gap_min=GAP_SUPPORT, loops_first=True)
    sdil = ndi.grey_dilation(strength, size=3)
    chord = WIGGLE_CHORD_MM / mmpp
    window = max(1, int(round(WIGGLE_WINDOW_MM / WIGGLE_CHORD_MM)))
    out = []
    for p in polys:
        closed = is_closed(p)
        q = smooth_polyline(p, smooth_mm / mmpp, closed)
        calm = 1.0
        if closed:
            score = _loop_zigzag(q, chord) if LOOP_ZIGZAG_ONLY else wiggle(q, chord)
            parts = [q] if score <= MAX_WIGGLE * mmpp else []
            if LOOP_ZIGZAG_ONLY:
                # the texture map is high on any small curved mark, the loop itself
                # included; a loop that turns one way all round is a shape (an eye,
                # a button), so the texture counts only as far as the loop zigzags
                calm = max(LOOP_CALM_FLOOR, min(1.0, score / (MAX_WIGGLE * mmpp)))
        else:
            parts = _calm_parts(q, chord, window, max_zigzag * mmpp)
        for part in parts:
            straight, frac = _straighten(part, closed, STRAIGHT_TOL_MM / mmpp, STRAIGHT_MIN_MM / mmpp,
                                         ARC_MIN_MM / mmpp)
            t = float(np.median(_sample(tex, part))) * (1.0 - frac) * calm
            s = float(np.mean(_sample(sdil, part)))
            if closed:  # a smooth closed loop (coffer, window, logo ring) is a coherent shape
                if LOOP_ZIGZAG_ONLY:  # texture scales with contrast: a strong loop is surer than its texture
                    t /= max(1.0, s / LOOP_STRENGTH_REF)
                need = min_mm * (1.0 + (t / (LOOP_TEXTURE_RELIEF * TEXTURE_REF)) ** 2)
            else:
                need = min_mm * (1.0 + (t / TEXTURE_REF) ** 2) * max(1.0, WEAK_REF / max(s, 1e-3))
            if polyline_length(part) * mmpp < need:
                continue
            step = np.r_[np.hypot(*np.diff(part, axis=0).T), 0.0]
            votes = np.bincount(_sample(source, part), weights=step, minlength=len(LABELS))
            out.append((straight, closed, s, int(np.argmax(votes))))
    return out


# ------------------------------------------------------------------- ridges
def _colour_axes(lab):
    """PCA of Lab colours -> P1, P2 in Lab units; P1 brighter = +, P2 yellower = +."""
    x = lab.reshape(-1, 3).astype(np.float64)
    mu = x.mean(0)
    _, v = np.linalg.eigh(np.cov((x - mu).T))
    v1, v2 = v[:, -1], v[:, -2]
    if v1[0] < 0:
        v1 = -v1
    if v2[2] + v2[1] < 0:
        v2 = -v2
    return ((lab - mu) @ v1).astype(np.float32), ((lab - mu) @ v2).astype(np.float32)


_KERNELS = {}


def _line_kernels(s, phi):
    """2nd and 1st derivative ACROSS a line of an elongated Gaussian (axis phi)."""
    su, sv = s * ELONGATION, s
    r = int(np.ceil(3 * su))
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    u = x * np.cos(phi) + y * np.sin(phi)
    v = -x * np.sin(phi) + y * np.cos(phi)
    g = np.exp(-u * u / (2 * su * su) - v * v / (2 * sv * sv))
    g /= g.sum()
    d2 = g * (v * v / sv ** 4 - 1 / sv ** 2)
    d2 -= d2.mean()                              # flat areas give exactly 0
    d1 = g * (-v / sv ** 2)
    return (s * s * d2).astype(np.float32), (s * d1).astype(np.float32)


def _line_filter(ch, steger=True):
    """Oriented multi-scale line detector on ch and on NEG(ch).

    Polarity-sensitive: a bright bar answers on ch, a dark bar on its negative
    (the negative is the other sign of the same second derivative, no second
    pass). The step-edge energy at the same scale is subtracted so the flanks
    of an ordinary edge are not mistaken for lines.

    steger=True adds Steger's (1998) line-point test on the same oriented
    derivatives: a pixel answers only if the extremum of the cross-section,
    t = -f'/f'' along the normal, lies inside it (|t n_x|, |t n_y| <= 0.5).
    A bar answers on its centre line only; the flank lobes a step edge throws
    on either side (a bright one on its bright side, a dark one on its dark
    side) are slopes, not extrema, and are rejected.

    Returns two (strength, normal angle, sigma) triples: bright, dark.
    """
    out = [[np.zeros(ch.shape, np.float32) for _ in range(3)] for _ in range(2)]
    for s in RIDGE_SIGMAS:
        for k in range(N_ORIENT):
            phi = np.pi * k / N_ORIENT
            if (s, k) not in _KERNELS:
                _KERNELS[(s, k)] = _line_kernels(s, phi)
            k2, k1 = _KERNELS[(s, k)]
            r2 = cv2.filter2D(ch, cv2.CV_32F, k2, borderType=cv2.BORDER_REFLECT)
            r1 = cv2.filter2D(ch, cv2.CV_32F, k1, borderType=cv2.BORDER_REFLECT)
            e1 = np.abs(r1)
            if steger:
                # kernels are s^2 f'' and s f': t = -f'/f'' = -s r1 / r2 (px along the normal)
                t = np.abs(s * r1) / np.maximum(np.abs(r2), 1e-6)
                centre = t * max(abs(np.cos(phi)), abs(np.sin(phi))) <= STEGER_T_MAX
            for (best, th, sg), resp in zip(out, (-r2, r2)):
                r = (resp - EDGE_DISCOUNT * e1) / 0.484
                if steger:
                    r = np.where(centre, r, 0)
                m = r > best
                best[m] = r[m]
                th[m] = phi + np.pi / 2
                sg[m] = s
    return out


def _bar_widths(chans, src, th, sig, ys, xs, chunk=100_000):
    """Full width (px) of the bar centred at each (ys, xs) pixel.

    Steger measures a line's width from the edges on either side of it: here,
    the strongest gradient of the bar's own channel within WIDTH_REACH_K *
    sigma + WIDTH_REACH_C px along each side of the normal.
    """
    width = np.zeros(len(ys), np.float32)
    nx, ny = np.cos(th[ys, xs]).astype(np.float32), np.sin(th[ys, xs]).astype(np.float32)
    reach = (WIDTH_REACH_K * sig[ys, xs] + WIDTH_REACH_C).astype(np.float32)
    steps = np.arange(0.5, float(reach.max(initial=1.0)) + 0.5, 0.5, dtype=np.float32)
    chan = src[ys, xs] // 2
    for c, (ch, _) in enumerate(chans):
        idx = np.nonzero(chan == c)[0]
        if not len(idx):
            continue
        sm = cv2.GaussianBlur(ch, (0, 0), 1.0)
        gmag = np.hypot(cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3))
        for lo in range(0, len(idx), chunk):
            i = idx[lo:lo + chunk]
            beyond = steps[None, :] > reach[i, None]
            total = np.zeros(len(i), np.float32)
            for sgn in (1.0, -1.0):
                px = xs[i, None] + sgn * steps[None, :] * nx[i, None]
                py = ys[i, None] + sgn * steps[None, :] * ny[i, None]
                g = ndi.map_coordinates(gmag, [py.ravel(), px.ravel()], order=1, mode="nearest").reshape(px.shape)
                g[beyond] = -1.0
                j = np.argmax(g, axis=1)
                # parabolic sub-sample peak (a sharp edge's gradient ties between two samples)
                rows = np.arange(len(j))
                a = g[rows, np.maximum(j - 1, 0)]
                c = g[rows, np.minimum(j + 1, len(steps) - 1)]
                b = g[rows, j]
                den = a - 2 * b + c
                ok = (j > 0) & (j < len(steps) - 1) & (a >= 0) & (c >= 0) & (den < -1e-9)
                off = np.where(ok, 0.5 * (a - c) / np.where(ok, den, -1.0), 0.0)
                total += steps[j] + 0.5 * np.clip(off, -0.5, 0.5)
            width[i] = total
    return width


def _polarity_outlines(ridge, chans, src, th, sig):
    """Wide bars become outlines, sooner when bright than when dark.

    A drawn line reads as a dark valley (Pearson & Robinson 1985; Hertzmann
    2020): a dark bar is faithfully one centreline up to W_OUTLINE_DARK_MM,
    but a bright one drawn so is its own negative, so from W_OUTLINE_BRIGHT_MM
    (about 2.5 marker widths, the narrowest bar whose two outlines stay apart
    under the marker) the ridge is dropped and the bar's step edges draw it.
    Colour bars (P2+-) follow the bright rule.
    """
    cand = ridge > T_LOW
    centre = cand & _nms(ridge, th)
    ys, xs = np.nonzero(centre)
    if not len(ys):
        return ridge
    width = np.zeros(ridge.shape, np.float32)
    width[ys, xs] = _bar_widths(chans, src, th, sig, ys, xs)
    # every candidate pixel takes the width measured on its nearest centre pixel
    _, (iy, ix) = ndi.distance_transform_edt(~centre, return_indices=True)
    width = width[iy, ix]
    limit = np.where(src == 1, W_OUTLINE_DARK_MM, W_OUTLINE_BRIGHT_MM) / TARGET_MM_PER_PX
    return np.where(cand & (width >= limit), 0, ridge).astype(np.float32)


def _step_edges(chs):
    """Di Zenzo multichannel gradient magnitude (polarity-free) and normal angle."""
    best = np.zeros(chs[0].shape, np.float32)
    theta = np.zeros_like(best)
    for s in EDGE_SIGMAS:
        jxx = jyy = jxy = 0
        for ch in chs:
            gx = ndi.gaussian_filter(ch, s, order=(0, 1)) * s
            gy = ndi.gaussian_filter(ch, s, order=(1, 0)) * s
            jxx, jyy, jxy = jxx + gx * gx, jyy + gy * gy, jxy + gx * gy
        disc = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
        mag = np.sqrt(np.maximum(0.5 * (jxx + jyy + disc), 0)) / 0.399
        m = mag > best
        best[m] = mag[m]
        theta[m] = (0.5 * np.arctan2(2 * jxy, jxx - jyy))[m]
    return best, theta


def _surround(thin, theta):
    """Iso-orientation surround inhibition: a stroke pixel is weakened by the
    strokes of SIMILAR orientation in an annulus around it, so repeated
    parallel marks cancel while isolated contours and crossing grids survive."""
    s_in, s_out = SURROUND_SIGMAS
    k = s_out ** 2 / (s_out ** 2 - s_in ** 2)
    inhib = np.zeros_like(thin)
    for b in range(SURROUND_BINS):
        w = np.cos(theta - np.pi * b / SURROUND_BINS) ** 4
        part = (thin * w).astype(np.float32)
        ring = np.maximum(0, k * cv2.GaussianBlur(part, (0, 0), s_out)
                          - (k - 1) * cv2.GaussianBlur(part, (0, 0), s_in))
        inhib += w * ring
    inhib *= 128.0 / (35.0 * SURROUND_BINS)      # unit gain over the orientation bins
    return np.where(thin > 0, np.maximum(0, thin - SURROUND_GAIN * inhib), 0).astype(np.float32)


def _ridge_maps(work, detector=LINE_DETECTOR):
    """Work image -> (stroke mask, strength map, source label map, gap support map)."""
    if detector not in ("steger", "kernel"):
        raise ValueError(f"unknown photo line detector: {detector!r}")
    steger = detector == "steger"
    lab = cv2.cvtColor(work.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    p1, p2 = _colour_axes(lab)
    chans = ((p1, 1.0), (p2, CHROMA_WEIGHT))
    maps, weights = [], []
    for ch, cw in chans:
        bright, dark = _line_filter(np.ascontiguousarray(ch), steger)
        maps += [bright, dark]
        weights += [cw * W_RIDGE_BRIGHT, cw * W_RIDGE_DARK]
    stack = np.stack([m[0] * wt for m, wt in zip(maps, weights)])
    src = np.argmax(stack, 0)
    ridge = np.take_along_axis(stack, src[None], 0)[0]
    th_r = np.take_along_axis(np.stack([m[1] for m in maps]), src[None], 0)[0]
    sig_r = np.take_along_axis(np.stack([m[2] for m in maps]), src[None], 0)[0]
    # the elongated kernels smear a bar along its axis (a dashed road line
    # answers in its gaps): cap the response by the bar's actual profile here,
    # centre minus the mean of both flanks LOCAL_FLANK sigmas away
    local = np.zeros_like(ridge)
    cand = np.nonzero(ridge > T_LOW)
    if len(cand[0]):
        nx, ny = np.cos(th_r[cand]), np.sin(th_r[cand])
        off = LOCAL_FLANK * sig_r[cand]
        sgn = np.where(src[cand] % 2 == 0, 1.0, -1.0)
        for c, (ch, cw) in enumerate(chans):
            m = src[cand] // 2 == c
            if not m.any():
                continue
            chs = cv2.GaussianBlur(ch, (0, 0), 1.0)
            yy, xx = cand[0][m].astype(np.float32), cand[1][m].astype(np.float32)
            dx, dy = (nx * off)[m], (ny * off)[m]
            at = lambda x, y: ndi.map_coordinates(chs, [y, x], order=1, mode="nearest")
            prof = at(xx, yy) - 0.5 * (at(xx + dx, yy + dy) + at(xx - dx, yy - dy))
            local[cand[0][m], cand[1][m]] = sgn[m] * prof * cw
    ridge = np.minimum(ridge, np.maximum(local, 0) / LOCAL_RATIO)
    if steger:
        ridge = _polarity_outlines(ridge, chans, src, th_r, sig_r)
    edge, th_e = _step_edges([c * cw for c, cw in chans])
    edge = edge * W_EDGE

    # local contrast gain: faint structure in a quiet area counts like strong
    # structure in a busy one
    act = np.sqrt(cv2.GaussianBlur(np.maximum(ridge, edge) ** 2, (0, 0), LOCAL_GAIN_SIGMA))
    ref = float(np.percentile(act, 75))
    gain = np.clip((ref / np.maximum(act, LOCAL_GAIN_FLOOR)) ** LOCAL_GAIN_GAMMA, 0.7, LOCAL_GAIN_MAX)
    ridge, edge = ridge * gain, edge * gain

    # width arbitration: a ridge counts only where it dominates its flank edges
    emax = np.zeros_like(edge)
    for sg in RIDGE_SIGMAS:
        m = sig_r == sg
        emax[m] = ndi.maximum_filter(edge, size=2 * int(np.ceil(1.8 * sg + 1.5)) + 1)[m]
    dom = (cv2.GaussianBlur(ndi.maximum_filter(ridge, size=5), (0, 0), 2.0)
           >= RIDGE_DOMINANCE * cv2.GaussianBlur(emax, (0, 0), 2.0))
    r_thin = _surround(np.where(_nms(ridge, th_r) & dom, ridge, 0).astype(np.float32), th_r)
    e_thin = _surround(np.where(_nms(edge, th_e), edge, 0).astype(np.float32), th_e)

    # edge-side removal: the two flank edges of every established line go, if
    # close, not much stronger and of the right polarity (walking from the
    # edge toward the line goes INTO it: darker for a dark line)
    ridge_line = _hysteresis(r_thin > T_LOW, r_thin > T_HIGH)
    veto = _drop_small(ridge_line, FLANK_LINE_MM / TARGET_MM_PER_PX)
    if veto.any():  # with no background pixel the EDT indices would be -1 (wrap)
        dist, (iy, ix) = ndi.distance_transform_edt(~veto, return_indices=True)
        flank = (dist < FLANK_K * sig_r[iy, ix] + FLANK_C) & (ridge[iy, ix] >= FLANK_RATIO * edge)
        yy, xx = np.mgrid[:ridge.shape[0], :ridge.shape[1]]
        dx, dy = ix - xx, iy - yy
        into = dist < 1.0
        s_near = src[iy, ix]
        for c, (ch, _) in enumerate(chans):
            gx = ndi.gaussian_filter(ch, 1.5, order=(0, 1))
            gy = ndi.gaussian_filter(ch, 1.5, order=(1, 0))
            toward = gx * dx + gy * dy
            into |= (s_near == 2 * c) & (toward > 0) | (s_near == 2 * c + 1) & (toward < 0)
        e_thin[flank & into] = 0

    # one hysteresis over the union; connectivity is judged after a 3x3 closing
    # so a stroke that changes source (ridge -> edge) or has a one-pixel NMS
    # break is kept whole (the vectoriser bridges the break), but the closing
    # itself is not drawn (it would fill blobs between parallel responses)
    lo = (r_thin > T_LOW) | (e_thin > T_LOW * W_EDGE)
    hi = (r_thin > T_HIGH) | (e_thin > T_HIGH * W_EDGE)
    joined = cv2.morphologyEx(lo.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    mask = lo & _hysteresis(joined, hi)
    mask[:BORDER_PX] = mask[-BORDER_PX:] = False
    mask[:, :BORDER_PX] = mask[:, -BORDER_PX:] = False

    strength = np.maximum(r_thin, e_thin / W_EDGE) / T_HIGH
    source = np.where(r_thin >= e_thin, src, len(LABELS) - 1)
    cand = (r_thin > T_LOW) | (e_thin > T_LOW * W_EDGE)
    if cand.any():  # spread labels to the nearest candidate (skeletons wander a pixel)
        _, (ny, nx) = ndi.distance_transform_edt(~cand, return_indices=True)
        source = source[ny, nx]
    support = ndi.grey_dilation(np.maximum(r_thin, e_thin / W_EDGE) / T_HIGH, size=3)
    return mask, strength.astype(np.float32), source, support.astype(np.float32)


def _detail_maps(work, mmpp):
    """graphic_router's detail edges: rolling-guidance smoothing, Di Zenzo tensor
    with boosted chroma, strength normalised by its local mean (faint grids in
    quiet areas count) and damped where fine edges are dense (foliage), Canny
    hysteresis at strength percentiles. Returns (mask, strength, gradient)."""
    sm = cv2.ximgproc.rollingGuidanceFilter(work, d=-1, sigmaColor=D_RGF_SIGMA_COLOR,
                                            sigmaSpace=D_RGF_SIGMA_SPACE, numOfIter=D_RGF_ITERS)
    lab = cv2.cvtColor(sm.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    lab[:, :, 1:] *= D_CHROMA
    gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    jxx, jyy, jxy = (gx * gx).sum(2), (gy * gy).sum(2), (gx * gy).sum(2)
    mag = np.sqrt(np.maximum(0, 0.5 * (jxx + jyy + np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy))))
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    local = cv2.GaussianBlur(mag, (0, 0), D_NORM_MM / mmpp)
    strength = mag / (local + float(np.median(mag)) + 0.5) * np.sqrt(mag / (mag.mean() + 1e-6))
    fine = cv2.Canny(cv2.cvtColor(work, cv2.COLOR_BGR2GRAY), 40, 90) > 0
    density = cv2.GaussianBlur(fine.astype(np.float32), (0, 0), D_DENSITY_MM / mmpp)
    strength = (strength / (1.0 + (density / D_DENSITY_REF) ** 2)).astype(np.float32)
    hi = float(np.percentile(strength, D_HIGH_PCT))
    if hi <= 1e-6:
        return np.zeros(mag.shape, bool), strength, mag
    k = 4000.0 / max(1e-6, float(np.percentile(strength, 99.9)))
    dx = np.clip(strength * np.cos(theta) * k, -32000, 32000).astype(np.int16)
    dy = np.clip(strength * np.sin(theta) * k, -32000, 32000).astype(np.int16)
    mask = cv2.Canny(dx, dy, float(np.percentile(strength, D_LOW_PCT)) * k, hi * k, L2gradient=True) > 0
    mask[:BORDER_PX] = mask[-BORDER_PX:] = False
    mask[:, :BORDER_PX] = mask[:, -BORDER_PX:] = False
    return mask, strength / hi, mag


def _densify(q, step=1.0):
    """Polyline with extra points so no segment is longer than `step`."""
    seg = np.hypot(*np.diff(q, axis=0).T)
    n = np.maximum(1, np.ceil(seg / step).astype(int))
    if (n == 1).all():
        return q
    parts = [q[i] + (q[i + 1] - q[i]) * (np.arange(k) / k)[:, None] for i, k in enumerate(n.tolist())]
    return np.vstack(parts + [q[-1:]])


def _free_runs(strokes, extra, dup_px, mmpp, min_mm):
    """`extra` strokes (strongest first) minus what duplicates `strokes` or an
    extra already accepted: a stroke that is mostly free is kept whole (it
    merely crosses or touches others), otherwise only its free runs that are
    still min_mm long: new detail, never a second line beside an old one."""
    if not extra:
        return []
    size = np.ceil(np.max([q.max(0) for q, *_ in strokes + extra], 0)).astype(int) + 2
    occ = np.zeros((size[1], size[0]), np.uint8)
    k = 2 * int(round(dup_px)) + 1
    bar_px = D_BAR_MM / mmpp

    def occupy(q, closed):
        pts = np.round(q).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(occ, [pts], closed, 255, k)
        if closed and len(q) >= 4 and min(cv2.minAreaRect(q.astype(np.float32))[1]) <= bar_px:
            cv2.fillPoly(occ, [pts], 255)          # a dash / bar outline: its inside is drawn

    for q, closed, *_ in strokes:
        occupy(q, closed)
    out = []
    for q, closed, s, label in sorted(extra, key=lambda e: -e[2] * polyline_length(e[0])):
        q = _densify(q)                        # straightened chords: test every pixel
        free = _sample(occ, q) == 0
        step = np.r_[np.hypot(*np.diff(q, axis=0).T), 0.0]
        runs = np.split(np.arange(len(q)), np.nonzero(np.diff(free.astype(int)))[0] + 1)
        for r in runs:  # duplicate stretches too short to matter (a crossing, a T-joint)
            if not free[r[0]] and np.sum(step[max(r[0] - 1, 0):r[-1] + 1]) * mmpp < D_HOLE_MM:
                free[r] = True
        if free.all():
            pieces = [(q, closed)]
        elif not free.any():
            pieces = []
        elif np.sum(step[free]) >= D_KEEP_WHOLE * max(np.sum(step), 1e-9):
            on = np.flatnonzero(free)          # mostly new: keep it, minus duplicate ends
            pieces = [(q[on[0]:on[-1] + 1], False)]
        else:
            pieces = [(q[r], False) for r in np.split(np.arange(len(q)), np.nonzero(np.diff(free.astype(int)))[0] + 1)
                      if free[r[0]] and len(r) >= 2]
        for p, c in pieces:
            if polyline_length(p) * mmpp < min_mm:
                continue
            out.append((p, c, s, label))
            occupy(p, c)
    return out


def _ground_band(work, mmpp):
    """Road surface band by texture statistics: fine grey grain (asphalt,
    paving) without structure, as one region that touches the bottom edge and
    spans most of the width. Returns a bool mask (all False when there is none)."""
    lab = cv2.cvtColor(work.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    L = lab[:, :, 0]
    k = 2 * int(round(GROUND_WIN_MM / mmpp / 2)) + 1
    q = 40.0                                   # medians on uint8 (cv2.medianBlur is fast)
    grain = cv2.medianBlur(np.clip(np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.0)) * q, 0, 255).astype(np.uint8), k) / q
    sm = cv2.GaussianBlur(L, (0, 0), 3.0)
    grad = np.hypot(cv2.Sobel(sm, cv2.CV_32F, 1, 0), cv2.Sobel(sm, cv2.CV_32F, 0, 1)) / 8.0
    struct = cv2.medianBlur(np.clip(grad * q, 0, 255).astype(np.uint8), k) / q
    chroma = cv2.GaussianBlur(np.hypot(lab[:, :, 1], lab[:, :, 2]), (0, 0), 6.0)
    m = ((grain >= GROUND_GRAIN[0]) & (grain <= GROUND_GRAIN[1]) & (chroma <= GROUND_CHROMA)
         & (struct <= GROUND_STRUCT)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    lbl, n = ndi.label(m)
    band = np.zeros(m.shape, bool)
    for i in np.unique(lbl[-1][lbl[-1] > 0]).tolist():
        cols = np.flatnonzero((lbl == i).any(0))
        if len(cols) and cols[-1] - cols[0] + 1 >= GROUND_SPAN * m.shape[1]:
            band |= lbl == i
    return band


def _road_bars(work, band, mmpp):
    """Painted bars (lane dashes) on the ground band as closed outlines:
    components of P1 locally brighter than the road (adaptive threshold) that
    are compact, elongated and bar-wide. Bars cut by the image edge stay."""
    if not band.any():
        return []
    r = int(round(BAR_GROUND_REACH_MM / mmpp))
    band = cv2.dilate(band.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
    lab = cv2.cvtColor(work.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    p1, _ = _colour_axes(lab)
    p1 = cv2.GaussianBlur(p1, (0, 0), 0.7)
    s = BAR_BG_MM / mmpp
    mu = cv2.GaussianBlur(p1, (0, 0), s)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur(p1 * p1, (0, 0), s) - mu * mu, 0))
    d = p1 - mu
    bright = (d > np.maximum(BAR_DELTA, BAR_K * sd)).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    ring_k = np.ones((2 * int(round(4.0 / mmpp)) + 1,) * 2, np.uint8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if max(w, h) * mmpp < BAR_LEN_MM[0] * 0.7 or max(w, h) * mmpp > BAR_LEN_MM[1] * 1.2:
            continue
        sub = (lbl[y:y + h, x:x + w] == i).astype(np.uint8)
        cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        (_, _), (rw, rh), _ = cv2.minAreaRect(c.astype(np.float32))
        wid, ln = min(rw, rh) * mmpp, max(rw, rh) * mmpp
        if not (BAR_WIDTH_MM[0] <= wid <= BAR_WIDTH_MM[1] and BAR_LEN_MM[0] <= ln <= BAR_LEN_MM[1]):
            continue
        if ln < BAR_ELONGATION * wid or area < BAR_FILL * rw * rh:
            continue
        pad = ring_k.shape[0]
        y0, y1, x0, x1 = max(0, y - pad), min(work.shape[0], y + h + pad), max(0, x - pad), min(work.shape[1], x + w + pad)
        comp = (lbl[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = (cv2.dilate(comp, ring_k) > 0) & (comp == 0)
        if not ring.any() or band[y0:y1, x0:x1][ring].mean() < BAR_GROUND_SHARE:
            continue
        q = cv2.convexHull(c.astype(np.float32)).reshape(-1, 2).astype(np.float64) + [x, y]
        q = smooth_polyline(_densify(np.vstack([q, q[:1]])), 1.0, True)   # a clean bar, dirt ignored
        out.append((q, True, BAR_STRENGTH, 0))          # P1+: a bright bar
    return out


def _ground_filter(strokes, band, mmpp):
    """Open strokes lying mostly in the ground band keep only their straight
    runs (kerbs, joints, shadow lines); asphalt and paving grain is wavy."""
    if not band.any():
        return strokes
    tol, min_px = GROUND_STRAIGHT_TOL_MM / mmpp, GROUND_STRAIGHT_MIN_MM / mmpp
    r = int(round(GROUND_ERODE_MM / mmpp))
    inner = cv2.erode(band.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    out = []
    for q, closed, s, label in strokes:
        if closed:
            out.append((q, closed, s, label))
            continue
        dq = _densify(q)
        if _sample(band, dq).mean() < GROUND_SHARE:
            out.append((q, closed, s, label))
            continue
        if s < GROUND_MIN_STRENGTH and _sample(inner, dq).mean() >= GROUND_SHARE:
            continue
        approx = cv2.approxPolyDP(dq.astype(np.float32).reshape(-1, 1, 2), float(tol), False).reshape(-1, 2)
        seg = np.hypot(*np.diff(approx, axis=0).T)
        good = seg >= min_px
        if seg[good].sum() >= GROUND_KEEP_WHOLE * max(polyline_length(q), 1e-9):
            out.append((q, closed, s, label))
            continue
        for r in np.split(np.arange(len(seg)), np.nonzero(np.diff(good.astype(int)))[0] + 1):
            if good[r[0]]:  # consecutive straight runs stay one stroke
                out.append((approx[r[0]:r[-1] + 2].astype(np.float64), False, s, label))
    return out


# ------------------------------------------------- lattice repair (coffers)
def _end_dir(q, back_px, at_end):
    """Unit direction in which open stroke q leaves through its first / last point."""
    s = _arc(q)
    t = max(0.0, s[-1] - back_px) if at_end else min(s[-1], back_px)
    ref = np.array([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])])
    d = (q[-1] if at_end else q[0]) - ref
    return d / (np.linalg.norm(d) + 1e-9)


def _cell_shape_ok(q, mmpp):
    """A closed polygon that looks like a coffer / pane: convex-ish, neither a
    sliver nor a huge region."""
    c = q.astype(np.float32)
    area = abs(cv2.contourArea(c))
    hull = abs(cv2.contourArea(cv2.convexHull(c)))
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    return (hull > 0 and area / hull >= CELL_SOLIDITY and min(w, h) * mmpp >= CELL_MIN_WIDTH_MM
            and max(w, h) * mmpp <= CELL_MAX_MM)


def _near_cell(q, mmpp, back):
    """(gap_mm, face, is_cell_shaped) of open stroke q closed by its end chord."""
    a, b = q[0], q[-1]
    gap = float(np.linalg.norm(b - a))
    u = (b - a) / max(gap, 1e-9)
    face = float(_end_dir(q, back, False) @ u) + float(_end_dir(q, back, True) @ -u)
    shaped = (gap * mmpp <= CELL_GAP_MM and gap <= CELL_GAP_FRAC * polyline_length(q)
              and face >= CELL_FACE_MIN and _cell_shape_ok(np.vstack([q, q[:1]]), mmpp))
    return gap * mmpp, face, shaped


def _close_near_loops(strokes, mag, mmpp, others=(), leave_open=()):
    """Open strokes that are a cell outline with a few pixels or one side
    missing are closed by the chord between their ends: ends within
    LOOP_GAP_MM that do not point apart, or (a U / C missing one side) a
    _near_cell whose chord has image evidence (median gradient >= CELL_CHORD_MAG).
    The closed result must pass _cell_shape_ok. A chord another stroke
    (of `strokes` or `others`) already draws is not added again. Strokes
    with at least `share` of their length in any (mask, share) pair of
    `leave_open` (ground band, foliage) stay open: there an end gap is texture,
    not a missing cell side, and a closed outline would escape those filters.
    """
    out = []
    back = LOOP_END_MM / mmpp
    every = [st for st in list(strokes) + list(others)]
    size = np.ceil(np.max([st[0].max(0) for st in every], 0)).astype(int) + 2 if every else (1, 1)
    k = 2 * int(round(CELL_CHORD_DUP_MM / mmpp)) + 1
    owner = np.full((size[1], size[0]), -1, np.int32)
    for i, st in enumerate(every):
        cv2.polylines(owner, [np.round(st[0]).astype(np.int32).reshape(-1, 1, 2)], bool(st[1]), i, k)
    for st in strokes:
        q, closed = st[0], st[1]
        if closed or len(q) < 4 or any(_sample(m, _densify(q)).mean() >= share for m, share in leave_open):
            out.append(st)
            continue
        gap_mm, face, shaped = _near_cell(q, mmpp, back)
        if gap_mm <= LOOP_GAP_MM:
            ok = face >= LOOP_FACE_MIN and _cell_shape_ok(np.vstack([q, q[:1]]), mmpp)
        else:
            ok = shaped and float(np.median(_sample(mag, _densify(np.vstack([q[-1], q[0]]))))) >= CELL_CHORD_MAG
        if ok and gap_mm > LOOP_GAP_MM:
            hit = _sample(owner, _densify(np.vstack([q[-1], q[0]])))
            ok = np.mean((hit >= 0) & (hit != len(out))) < CELL_CHORD_DRAWN
        out.append((np.vstack([q, q[:1]]), True) + tuple(st[2:]) if ok else st)
    return out


def _cell_axes(q):
    """The two dominant edge directions (rad, mod pi) of a closed cell outline."""
    d = np.diff(q, axis=0)
    w = np.hypot(*d.T)
    ang = np.mod(np.arctan2(d[:, 1], d[:, 0]), np.pi)
    bins = np.bincount(np.minimum((ang / np.pi * 36).astype(int), 35), weights=w, minlength=36)
    sm = bins + 0.5 * (np.roll(bins, 1) + np.roll(bins, -1))
    i = int(np.argmax(sm))
    far = np.abs(((np.arange(36) - i + 18) % 36) - 18) >= 6          # >= 30 deg away
    j = int(np.argmax(np.where(far, sm, -1.0)))
    return (i + 0.5) * np.pi / 36, (j + 0.5) * np.pi / 36


def _drop_cell_crossers(strokes, mmpp, min_mm):
    """Open strokes that run through the inside of CROSS_MIN_CELLS or more
    closed cells, each time at an angle matching neither of that cell's two
    lattice directions, are not lattice ribs but strokes cutting across the
    cells: their in-cell runs are removed and what is left is kept only if
    still min_mm long."""
    back = LOOP_END_MM / mmpp
    cells, owner = [], []           # drawn closed cells, and open U / C strokes as virtual cells
    for i, st in enumerate(strokes):
        if st[1] and _cell_shape_ok(st[0], mmpp):
            cells.append(st[0])
            owner.append(i)
        elif not st[1] and len(st[0]) >= 4 and _near_cell(st[0], mmpp, back)[2]:
            cells.append(np.vstack([st[0], st[0][:1]]))
            owner.append(i)
    if not cells:
        return strokes
    size = np.ceil(np.max([st[0].max(0) for st in strokes], 0)).astype(int) + 2
    lab = np.zeros((size[1], size[0]), np.int32)
    for i, q in enumerate(cells):
        cv2.fillPoly(lab, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], i + 1)
    k = 2 * int(round(CROSS_INSET_MM / mmpp)) + 1
    for q in cells:                                   # the outline band itself is not "inside"
        cv2.polylines(lab, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], True, 0, k)
    axes = [_cell_axes(q) for q in cells]
    tol = np.deg2rad(CROSS_ANGLE_DEG)
    out = []
    for n, st in enumerate(strokes):
        if st[1]:
            out.append(st)
            continue
        q = _densify(st[0])
        ids = _sample(lab, q)
        step = np.r_[np.hypot(*np.diff(q, axis=0).T), 0.0]
        bad = np.zeros(len(q), bool)
        crossed = 0
        for r in np.split(np.arange(len(q)), np.nonzero(np.diff(ids))[0] + 1):
            c = int(ids[r[0]])
            if c == 0 or owner[c - 1] == n or np.sum(step[r[:-1]]) * mmpp < CROSS_MIN_RUN_MM:
                continue
            d = q[r[-1]] - q[r[0]]
            ang = np.mod(np.arctan2(d[1], d[0]), np.pi)
            off = min(abs((ang - x + np.pi / 2) % np.pi - np.pi / 2) for x in axes[c - 1])
            if off > tol:
                crossed += 1
                bad[r] = True
        if crossed < CROSS_MIN_CELLS:
            out.append(st)
            continue
        for r in np.split(np.arange(len(q)), np.nonzero(np.diff(bad.astype(int)))[0] + 1):
            if not bad[r[0]] and len(r) >= 2 and polyline_length(q[r]) * mmpp >= min_mm:
                out.append((q[r], False) + tuple(st[2:]))
    return out


def _extract_ridges(bgr, mm_per_px, detector=LINE_DETECTOR):
    f = mm_per_px / TARGET_MM_PER_PX
    work = _resize(bgr, f)
    mmpp = TARGET_MM_PER_PX
    mask, strength, source, support = _ridge_maps(work, detector)
    tex = _texture_energy(work)
    found = _vectorise(mask, strength, source, tex, mmpp, MIN_STROKE_MM, support)
    edge = len(LABELS) - 1
    lines = [st for st in found if st[3] != edge]
    d_mask, d_strength, d_mag = _detail_maps(work, mmpp)
    edge_label = np.full(d_mask.shape, edge, np.int64)
    d_support = ndi.grey_dilation(d_strength, size=3)
    detail = []
    for st in _vectorise(d_mask, d_strength, edge_label, tex, mmpp, D_MIN_STROKE_MM, d_support, D_SMOOTH_MM,
                         D_MAX_ZIGZAG):
        g = float(np.median(_sample(d_mag, st[0])))
        need = D_MIN_STROKE_MM * (1.0 if st[1] else max(1.0, D_MAG_REF / max(g, 1e-3)) ** 2)
        if g >= D_MAG_FLOOR and polyline_length(st[0]) * mmpp >= need:
            detail.append(st)
    band = _ground_band(work, mmpp)
    fmap = _foliage_map(work) if FOLIAGE_GATE or BRIDGE_COLLINEAR else None
    leave_open = [(band, GROUND_SHARE)] + ([(fmap > FOLIAGE_T, FOLIAGE_MIN_SHARE)] if fmap is not None else [])
    detail = _close_near_loops(detail, d_mag, mmpp, lines, leave_open)
    # closed detail outlines first (coffers, dashes, windows, posts: whole
    # shapes), then ridge centrelines (one stroke per bar), the open detail
    # edges, and whatever the ridge engine's own edges still add
    strokes = _free_runs([], _road_bars(work, band, mmpp) + [st for st in detail if st[1]], D_DUP_MM / mmpp, mmpp,
                         D_MIN_STROKE_MM)
    for extra, min_mm, dup_mm in ((lines, MIN_STROKE_MM, D_LINE_DUP_MM),
                                  ([st for st in detail if not st[1]], D_MIN_STROKE_MM, D_DUP_MM),
                                  ([st for st in found if st[3] == edge], MIN_STROKE_MM, D_DUP_MM)):
        strokes += _free_runs(strokes, extra, dup_mm / mmpp, mmpp, min_mm)
    strokes = _drop_cell_crossers(strokes, mmpp, D_MIN_STROKE_MM)
    if FOLIAGE_GATE:
        strokes = _foliage_trim(strokes, fmap, mmpp, MIN_STROKE_MM)
    if BRIDGE_COLLINEAR:
        strokes = _bridge_collinear(strokes, work, fmap, mmpp)
    strokes = _ground_filter(strokes, band, mmpp)
    return _to_source(strokes, bgr.shape, work.shape)


def _foliage_map(work):
    """Foliage / reflection likelihood (0..1): yellow-green chroma (Lab -a with
    b > 0, which tinted cyan glass lacks) spread over the crown, weighted by
    the band-pass texture x (1 - coherence) energy."""
    lab = cv2.cvtColor(work.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    a, b = lab[:, :, 1], lab[:, :, 2]
    green = (np.clip((-a - FOLIAGE_GREEN_A) / FOLIAGE_GREEN_SPAN, 0, 1)
             * np.clip((b - FOLIAGE_YELLOW_B) / 2.0, 0, 1))
    green = cv2.GaussianBlur(green, (0, 0), FOLIAGE_SIGMA_PX)
    tex = np.clip(_texture_energy(work) / FOLIAGE_TEX_REF, 0, 1)
    f = np.clip(1.5 * green, 0, 1) * (FOLIAGE_TEX_FLOOR + (1.0 - FOLIAGE_TEX_FLOOR) * tex)
    f = cv2.GaussianBlur(f.astype(np.float32), (0, 0), 3.0)
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats((f > FOLIAGE_T).astype(np.uint8), connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] * TARGET_MM_PER_PX ** 2 < FOLIAGE_MIN_AREA_MM2
    small[0] = False
    f[small[lab_cc]] = 0.0                # isolated green glints are not a crown
    return f


def _hv_runs(q, mmpp, min_mm, tol_px=1.0, tilt_deg=None):
    """DP (tol_px) runs of q at least min_mm long within tilt_deg (default
    FOLIAGE_AXIS_DEG) of horizontal or vertical: [(i, j)] index pairs into q."""
    tilt_deg = FOLIAGE_AXIS_DEG if tilt_deg is None else tilt_deg
    if len(q) < 2:
        return []
    approx = cv2.approxPolyDP(q.astype(np.float32).reshape(-1, 1, 2), float(tol_px), False).reshape(-1, 2)
    d = np.linalg.norm(q[None, :, :].astype(np.float32) - approx[:, None, :], axis=2)
    idx = np.unique(np.r_[0, np.argmin(d, axis=1), len(q) - 1])   # a closed loop's last side too
    runs = []
    for i, j in zip(idx[:-1], idx[1:]):
        v = q[j] - q[i]
        if float(np.hypot(*v)) * mmpp < min_mm:
            continue
        ang = np.degrees(np.arctan2(abs(v[1]), abs(v[0])))
        if min(ang, 90.0 - ang) <= tilt_deg:
            runs.append((int(i), int(j)))
    return runs


def _loop_is_frame(d, step, mmpp):
    """A closed loop made mostly of straight horizontal / vertical sides (a
    pane, a door leaf) is a frame even where foliage shows through it."""
    hv = np.zeros(len(step), bool)
    for i, j in _hv_runs(d, mmpp, FOLIAGE_FRAME_SIDE_MM, FOLIAGE_FRAME_TOL_MM / mmpp, FOLIAGE_FRAME_TILT_DEG):
        hv[i:j] = True
    return float(step[hv].sum()) >= FOLIAGE_FRAME_SHARE * max(float(step.sum()), 1e-9)


def _foliage_trim(strokes, fmap, mmpp, min_mm):
    """Drop the curved / slanted stretches of strokes that run through foliage
    or reflections (fmap > FOLIAGE_T); straight horizontal / vertical runs
    there (mullions, transoms, door frames) stay, and so do short stretches
    between kept runs (rounded corners), so a frame stays one closed shape."""
    out = []
    hole = FOLIAGE_HOLE_MM / mmpp
    for q, closed, s, label in strokes:
        d = _densify(q)
        step = np.hypot(*np.diff(d, axis=0).T)
        mid = 0.5 * (d[1:] + d[:-1])
        fol = _sample(fmap, mid) > FOLIAGE_T
        total = max(float(step.sum()), 1e-9)
        if float(step[fol].sum()) < FOLIAGE_MIN_SHARE * total:
            out.append((q, closed, s, label))
            continue
        keep = ~fol
        for i, j in _hv_runs(d, mmpp, FOLIAGE_RUN_MM, FOLIAGE_RUN_TOL_MM / mmpp):
            keep[i:j] = True
        if closed and _loop_is_frame(d, step, mmpp):
            out.append((q, closed, s, label))
            continue
        if closed and not keep.all() and keep.any():
            roll = int(np.flatnonzero(keep)[0])       # start the loop on a kept stretch
            keep, step, d = np.roll(keep, -roll), np.roll(step, -roll), np.vstack([d[roll:-1], d[:roll + 1]])
        cuts = np.nonzero(np.diff(keep.astype(int)))[0] + 1
        runs = np.split(np.arange(len(keep)), cuts)
        for n, r in enumerate(runs):  # a short drop between two kept runs (a corner) stays
            inner = 0 < n < len(runs) - 1 or (closed and len(runs) > 1)
            if not keep[r[0]] and inner and float(step[r].sum()) < hole:
                keep[r] = True
        if keep.all():
            out.append((d if closed else q, closed, s, label))
            continue
        cuts = np.nonzero(np.diff(keep.astype(int)))[0] + 1
        for r in np.split(np.arange(len(keep)), cuts):
            if not keep[r[0]]:
                continue
            piece = d[r[0]:r[-1] + 2]
            if polyline_length(piece) * mmpp >= min_mm:
                out.append((piece, False, s, label))
    return out


def _bridge_collinear(strokes, work, fmap, mmpp):
    """Carry straight horizontal / vertical segments on along their own line
    across a gap (a transom behind a tree) until they meet another stroke
    (the far piece of the same line, a mullion, a corner), when the image
    shows an edge along that line over most of the gap and the gap runs
    through foliage / reflections (what hid the line). Never draws beside an
    existing stroke and never ends in the open."""
    if not strokes:
        return strokes
    lab = cv2.cvtColor(cv2.GaussianBlur(work, (0, 0), 0.8).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    lab[:, :, 1:] *= D_CHROMA
    gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    h, w = work.shape[:2]
    occ = np.zeros((h, w), np.uint8)
    hit_w = 2 * int(round(BRIDGE_HIT_MM / mmpp)) + 1
    own_px = hit_w / 2.0 + 0.5
    for q, closed, *_rest in strokes:
        cv2.polylines(occ, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], closed, 255, hit_w)
    gap_min, gap_max = BRIDGE_GAP_MIN_MM / mmpp, BRIDGE_GAP_MAX_MM / mmpp
    segs = []
    for k, (q, *_rest) in enumerate(strokes):
        for i, j in _hv_runs(q, mmpp, BRIDGE_SEG_MM):
            v = np.abs(q[j] - q[i])
            if np.degrees(np.arctan2(v[1], v[0])) > BRIDGE_MAX_TILT_DEG:
                continue
            segs.append((float(np.hypot(*(q[j] - q[i]))), k, q[i].astype(np.float64), q[j].astype(np.float64)))
    added = []
    for _len, k, p0, p1 in sorted(segs, key=lambda e: -e[0]):
        own = _densify(strokes[k][0])
        for a, b in ((p0, p1), (p1, p0)):
            u = (b - a) / np.linalg.norm(b - a)
            nrm = np.array([-u[1], u[0]])
            t = np.arange(1.0, gap_max + own_px + 1.0)
            line = b + t[:, None] * u
            inside = (line[:, 0] >= 0) & (line[:, 0] <= w - 1) & (line[:, 1] >= 0) & (line[:, 1] <= h - 1)
            line, t = line[inside], t[inside]
            if len(line) < 2:
                continue
            dist = np.min(np.linalg.norm(line[:, None, :] - own[None, ::2, :], axis=2), axis=1)
            near_own = dist <= own_px
            first = int(np.argmax(~near_own)) if (~near_own).any() else len(line)
            if first >= len(line) or first > own_px + 1:      # own stroke runs on along the line
                continue
            occd = (_sample(occ, line) > 0) & ~near_own
            back = np.flatnonzero(near_own[first:])
            last = first + int(back[0]) if len(back) else len(line)   # never run back into itself
            best = np.zeros(len(line))
            for o in (-1.5, -0.75, 0.0, 0.75, 1.5):
                pp = line + o * nrm
                g = _sample(gx, pp) * nrm[0] + _sample(gy, pp) * nrm[1]
                best = np.maximum(best, np.linalg.norm(g, axis=1))
            ok = (best >= BRIDGE_EDGE_MIN) | occd
            end, miss, n_ok, n_all = -1, 0.0, 0, 0
            long_run = max(3, int(round(BRIDGE_PARTNER_MM / mmpp)))
            for e in range(first, last):
                if occd[e] and not occd[e - 1] and e > first:
                    # a stroke on the line: crossing (short) or the far piece (long)
                    if t[e] - t[first] >= gap_min and n_ok >= BRIDGE_SUPPORT * n_all:
                        end = e
                    if occd[e:e + long_run].all():
                        break
                if not occd[e]:
                    n_all += 1
                    n_ok += int(ok[e])
                miss = 0.0 if ok[e] else miss + 1.0
                if miss * mmpp > BRIDGE_MAX_MISS_MM:
                    # the line's evidence ends here: a long, well supported
                    # run may still end in the open (a transom to its corner)
                    stop = e - int(miss)
                    if (end < 0 and (t[stop] - t[first]) * mmpp >= BRIDGE_OPEN_MIN_MM
                            and n_ok >= BRIDGE_OPEN_SUPPORT * (n_all - miss)):
                        end = stop
                    break
            if end < 0 or np.mean(_sample(fmap, line[first:end]) > FOLIAGE_T) < BRIDGE_FOLIAGE_SHARE:
                continue
            if np.mean(occd[first:end]) > 1.0 - BRIDGE_FREE:      # mostly drawn already
                continue
            seg = np.array([b, line[end]])
            added.append((seg, False, strokes[k][2], strokes[k][3]))
            cv2.polylines(occ, [np.round(seg).astype(np.int32).reshape(-1, 1, 2)], False, 255, hit_w)
    return strokes + added


# ---------------------------------------------------------------- structure
def _l0(img, lam):
    """L0 gradient smoothing, reflect-padded: cv2's solver is FFT based and
    would otherwise wrap the image and invent edges along its border."""
    pad = 32
    p = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    return cv2.ximgproc.l0Smooth(p, None, lam, 2.0)[pad:-pad, pad:-pad]


def _fld_segments(work):
    """FastLineDetector segments on L and on amplified a/b channels."""
    lab = cv2.cvtColor(_l0(work, S_FINE_LAMBDA), cv2.COLOR_BGR2Lab).astype(np.float32)
    segs = []
    for ch, gain in ((0, 1.0), (1, S_FLD_CHROMA_GAIN), (2, S_FLD_CHROMA_GAIN)):
        c = lab[:, :, ch]
        c = np.clip((c - c.mean()) * gain + 128, 0, 255).astype(np.uint8)
        found = cv2.ximgproc.createFastLineDetector(S_FLD_MIN_PX, 1.414, 30, 60, 3, False).detect(c)
        if found is not None:
            segs.append(found.reshape(-1, 4))
    return np.vstack(segs).astype(np.float64) if segs else np.zeros((0, 4))


def _merge_collinear(segs, gap_px):
    """Longest first, absorb every segment on the same line (angle, offset)
    that overlaps it or lies within gap_px along it."""
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    order = np.argsort(-lens)
    segs = segs[order][lens[order] > 1]
    alive = np.ones(len(segs), bool)
    cos_lim = np.cos(np.radians(S_FLD_MERGE_DEG))
    out = []
    for i in range(len(segs)):
        if not alive[i]:
            continue
        alive[i] = False
        p0, p1 = segs[i, :2].copy(), segs[i, 2:].copy()
        while True:
            u = (p1 - p0) / np.linalg.norm(p1 - p0)
            length = np.linalg.norm(p1 - p0)
            nrm = np.array([-u[1], u[0]])
            idx = np.nonzero(alive)[0]
            if len(idx) == 0:
                break
            q0, q1 = segs[idx, :2], segs[idx, 2:]
            dq = q1 - q0
            cosang = np.abs(dq @ u) / np.maximum(1e-9, np.linalg.norm(dq, axis=1))
            off = np.maximum(np.abs((q0 - p0) @ nrm), np.abs((q1 - p0) @ nrm))
            ta, tb = (q0 - p0) @ u, (q1 - p0) @ u
            t0, t1 = np.minimum(ta, tb), np.maximum(ta, tb)
            ok = (cosang >= cos_lim) & (off <= S_FLD_MERGE_OFFSET_PX) & (t0 <= length + gap_px) & (t1 >= -gap_px)
            if not ok.any():
                break
            lo, hi = min(0.0, t0[ok].min()), max(length, t1[ok].max())
            p0, p1 = p0 + lo * u, p0 + hi * u
            alive[idx[ok]] = False
        out.append(np.concatenate([p0, p1]))
    return out


def _fine_lines(work, strokes, sal, tex, mmpp):
    """Straight detail (canopy grid, mullions) where no stroke exists yet,
    kept only if long for the local texture and while local ink is sparse."""
    occ = np.zeros(work.shape[:2], np.uint8)
    ink = np.zeros(work.shape[:2], np.uint8)
    for q, *_ in strokes:
        pts = np.round(q).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(occ, [pts], False, 255, 1)
        cv2.polylines(ink, [pts], False, 1, 1)
    occ = cv2.dilate(occ, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * S_DUP_PX + 1,) * 2))
    win = max(4, int(round(S_DENSITY_WIN_MM / mmpp / 2)))
    max_ink = S_DENSITY_MAX * (2 * win + 1) ** 2

    def crowded(p):
        pts = np.round(p[np.linspace(0, len(p) - 1, 5).astype(int)]).astype(int)
        return np.mean([ink[max(0, y - win):y + win + 1, max(0, x - win):x + win + 1].sum()
                        for x, y in pts]) > max_ink

    segs = _fld_segments(work)
    if not len(segs):
        return []
    segs = _merge_collinear(segs, S_FLD_GAP_MM / mmpp)
    segs.sort(key=lambda sg: -np.hypot(sg[2] - sg[0], sg[3] - sg[1]))
    out = []
    for sg in segs:
        p = np.linspace(sg[:2], sg[2:], max(2, int(np.hypot(sg[2] - sg[0], sg[3] - sg[1]))))
        free = _sample(occ, p) == 0
        for r in np.split(np.arange(len(p)), np.nonzero(np.diff(free.astype(int)))[0] + 1):
            if not free[r[0]] or len(r) < 2:
                continue
            seg = p[r]
            t = float(np.median(_sample(tex, seg)))
            if polyline_length(seg) * mmpp < S_FINE_MIN_MM * (1.0 + (t / TEXTURE_REF) ** 2) or crowded(seg):
                continue
            a, b = tuple(np.round(seg[0]).astype(int)), tuple(np.round(seg[-1]).astype(int))
            out.append((seg[[0, -1]], False, float(np.mean(_sample(sal, seg))), len(LABELS) - 1))
            cv2.line(occ, a, b, 255, 2 * S_DUP_PX + 1)
            cv2.line(ink, a, b, 1, 1)
    return out


def _tangents(q, k):
    """Unit tangents of a densified polyline from +-k point differences."""
    n = len(q)
    i = np.arange(n)
    d = q[np.minimum(i + k, n - 1)] - q[np.maximum(i - k, 0)]
    return d / np.maximum(1e-9, np.hypot(d[:, 0], d[:, 1]))[:, None]


def _fold_backs(q, closed, twin_px, cos_lim):
    """Points of a densified stroke that retrace an earlier stretch of the
    same stroke (both sides of a thin line, a hairpin) within twin_px."""
    n = len(q)
    red = np.zeros(n, bool)
    mate = np.full(n, -1)
    if n < 4:
        return red, mate
    tan = _tangents(q, max(1, int(round(twin_px / 2))))
    arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    total = arc[-1] + (np.hypot(*(q[0] - q[-1])) if closed else 0.0)
    for i, js in enumerate(cKDTree(q).query_ball_point(q, twin_px)):
        js = np.asarray([j for j in js if j < i], int)
        if not len(js):
            continue
        sep = np.abs(arc[i] - arc[js])
        if closed:
            sep = np.minimum(sep, total - sep)
        js = js[sep > 3.0 * twin_px]
        js = js[np.abs(tan[js] @ tan[i]) >= cos_lim]
        if len(js):
            red[i] = True
            j = int(js[np.argmin(np.hypot(*(q[js] - q[i]).T))])
            if mate[j] < 0:
                mate[j] = i
    return red, mate


def _runs(flags):
    return np.split(np.arange(len(flags)), np.nonzero(np.diff(flags.astype(int)))[0] + 1)


def _drop_twins(strokes, mmpp):
    """Strongest first: a stroke parallel to accepted ones within S_TWIN_MM
    over S_TWIN_SHARE of its length is dropped (the same line found twice),
    and a stroke's own fold-backs (both sides of a line thinner than
    S_TWIN_MM) are cut out so that line is drawn once."""
    if not strokes:
        return strokes
    twin_px = S_TWIN_MM / mmpp
    cos_lim = np.cos(np.radians(S_TWIN_DEG))
    size = np.ceil(np.max([q.max(0) for q, *_ in strokes], 0)).astype(int) + 2
    occ = np.zeros((size[1], size[0]), np.uint8)
    ang = np.zeros((size[1], size[0]), np.float32)
    width = 2 * int(round(twin_px)) + 1
    out = []
    for q, closed, s, label in sorted(strokes, key=lambda e: -e[2] * polyline_length(e[0])):
        d = _densify(np.vstack([q, q[:1]]) if closed else q)
        if closed:
            d = d[:-1]
            far = int(np.argmax(np.hypot(*(d - d.mean(0)).T)))   # start at a tip
            d = np.roll(d, -far, axis=0)
        tan = _tangents(d, max(1, int(round(twin_px / 2))))
        theta = np.arctan2(tan[:, 1], tan[:, 0])
        step = np.r_[np.hypot(*np.diff(d, axis=0).T), 0.0]
        near = _sample(occ, d) > 0
        par = near & (np.abs(np.sin(theta - _sample(ang, d))) <= np.sin(np.radians(S_TWIN_DEG)))
        if np.sum(step[par]) >= S_TWIN_SHARE * max(np.sum(step), 1e-9):
            continue
        red, mate = _fold_backs(d, closed, twin_px, cos_lim)
        for r in _runs(red):
            if red[r[0]] and np.sum(step[max(r[0] - 1, 0):r[-1] + 1]) * mmpp < S_TWIN_HOLE_MM:
                red[r] = False
        if not red.any():
            pieces = [(q, closed)]
        else:
            on = (mate >= 0) & ~red & red[np.maximum(mate, 0)]    # kept side of a fold: onto the middle
            d = d.copy()
            d[on] = 0.5 * (d[on] + d[mate[on]])
            ext = np.vstack([d, d[:1]]) if closed else d
            keep = np.r_[~red, ~red[0]] if closed else ~red
            pieces = [(ext[r], False) for r in _runs(keep) if keep[r[0]] and len(r) >= 2]
            pieces = [(p, c) for p, c in pieces if polyline_length(p) * mmpp >= S_TWIN_MIN_MM]
        for p, c in pieces:
            out.append((p, c, s, label))
            seg = np.vstack([p, p[:1]]) if c else p
            for a, b in zip(seg[:-1], seg[1:]):
                pa, pb = tuple(np.round(a).astype(int).tolist()), tuple(np.round(b).astype(int).tolist())
                cv2.line(occ, pa, pb, 255, width)
                cv2.line(ang, pa, pb, float(np.arctan2(b[1] - a[1], b[0] - a[0])), width)
    return out


def _end_dirs(q, tan_px):
    """Outward unit directions at the start and the end of a polyline."""
    arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    if arc[-1] <= 1e-9:
        return None
    t0, t1 = min(tan_px, arc[-1]), max(0.0, arc[-1] - tan_px)
    a = np.array([np.interp(t0, arc, q[:, 0]), np.interp(t0, arc, q[:, 1])])
    b = np.array([np.interp(t1, arc, q[:, 0]), np.interp(t1, arc, q[:, 1])])
    u0, u1 = q[0] - a, q[-1] - b
    return u0 / max(1e-9, np.hypot(*u0)), u1 / max(1e-9, np.hypot(*u1))


def _stroke_owner(strokes):
    """Raster of stroke index + 1 (0 = empty), lines 3 px wide."""
    size = np.ceil(np.max([q.max(0) for q, *_ in strokes], 0)).astype(int) + 2
    owner = np.zeros((size[1], size[0]), np.int32)
    for k, (q, closed, *_) in enumerate(strokes):
        cv2.polylines(owner, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], closed, k + 1, 3)
    return owner


def _gap_support(support, a, b):
    """Mean of `support` along the segment a-b (0 without a map)."""
    if support is None:
        return 0.0
    return float(np.mean(_sample(support, np.linspace(a, b, max(2, int(np.hypot(*(b - a))) + 1)))))


def _crossed(owner, a, b, own):
    """Does another stroke than `own` cross the open segment a-b?"""
    n = max(2, int(np.hypot(*(b - a))) + 1)
    p = np.linspace(a, b, n)[1:-1]
    if not len(p):
        return False
    hit = owner[np.round(p[:, 1]).astype(int), np.round(p[:, 0]).astype(int)] - 1
    return bool(np.any((hit >= 0) & (hit != own[0]) & (hit != own[1])))


def _merge_hatches(strokes, mmpp, support=None):
    """Join open strokes whose ends continue each other's line (angle
    <= S_HATCH_DEG, lateral offset <= S_HATCH_OFFSET_PX, gap <= S_HATCH_GAP_MM):
    one line broken into hatches by crossings or faint stretches."""
    gap_px = S_HATCH_GAP_MM / mmpp
    cross_px = S_HATCH_CROSS_GAP_MM / mmpp
    tan_px = S_HATCH_TAN_MM / mmpp
    cos_lim = np.cos(np.radians(S_HATCH_DEG))
    strokes = list(strokes)
    for _ in range(20):
        ends, dirs, idx = [], [], []
        for k, (q, closed, *_) in enumerate(strokes):
            ed = None if closed else _end_dirs(q, tan_px)
            if ed is None:
                continue
            ends += [q[0], q[-1]]
            dirs += list(ed)
            idx += [(k, 0), (k, 1)]
        if len(ends) < 2:
            break
        ends, dirs = np.array(ends), np.array(dirs)
        owner = _stroke_owner(strokes)
        lens = [polyline_length(q) for q, *_ in strokes]
        cand = []
        for i, j in cKDTree(ends).query_pairs(max(gap_px, cross_px)):
            (k, e), (m, f) = idx[i], idx[j]
            if k == m or dirs[i] @ dirs[j] > -cos_lim:
                continue
            v = ends[j] - ends[i]
            if v @ dirs[i] < -S_HATCH_OFFSET_PX:                   # overlapping, not continuing
                continue
            lat = max(abs(dirs[i][0] * v[1] - dirs[i][1] * v[0]), abs(dirs[j][0] * v[1] - dirs[j][1] * v[0]))
            gap = float(np.hypot(*v))
            if lat <= S_HATCH_OFFSET_PX and (gap <= gap_px or gap <= cross_px and (
                    gap <= S_HATCH_GAP_FRAC * min(lens[k], lens[m]) or _crossed(owner, ends[i], ends[j], (k, m))
                    or _gap_support(support, ends[i], ends[j]) >= S_HATCH_SUPPORT)):
                cand.append((gap, k, e, m, f))
        if not cand:
            break
        used, merged = set(), []
        for _, k, e, m, f in sorted(cand):
            if k in used or m in used:
                continue
            used.update((k, m))
            qa, qb = strokes[k][0], strokes[m][0]
            qa = qa[::-1] if e == 0 else qa                     # joined end last
            qb = qb[::-1] if f == 1 else qb                     # joined end first
            la, lb = polyline_length(qa), polyline_length(qb)
            s = (strokes[k][2] * la + strokes[m][2] * lb) / max(1e-9, la + lb)
            merged.append((np.vstack([qa, qb]), False, s, strokes[k][3]))
        strokes = [st for i, st in enumerate(strokes) if i not in used] + merged
    return strokes


def _extract_structure(bgr, mm_per_px):
    f = S_WORK_LONG / max(bgr.shape[:2])
    work = _resize(bgr, f)
    mmpp = mm_per_px / f
    lab = cv2.cvtColor(_l0(work, S_L0_LAMBDA), cv2.COLOR_BGR2Lab).astype(np.float32)
    lab[:, :, 1:] *= S_CHROMA
    mag, theta, coh = _tensor(lab, S_SIGMA, S_RHO)
    sal = mag * coh
    if not np.any(sal > 0):
        return []
    high = float(np.percentile(sal[sal > 0], S_HIGH_PCT))
    k = 4000.0 / max(1e-6, float(sal.max()))       # Canny's int16 dx/dy entry point
    dx = np.clip(sal * np.cos(theta) * k, -32767, 32767).astype(np.int16)
    dy = np.clip(sal * np.sin(theta) * k, -32767, 32767).astype(np.int16)
    mask = cv2.Canny(dx, dy, high * S_LOW_RATIO * k, high * k, L2gradient=True) > 0
    tex = _texture_energy(work)
    strength = (sal / high).astype(np.float32)
    source = np.full(mask.shape, len(LABELS) - 1, np.int64)
    strokes = _vectorise(mask, strength, source, tex, mmpp, S_MIN_STROKE_MM)
    if S_FINE_LINES:
        strokes += _fine_lines(work, strokes, strength, tex, mmpp)
    strokes = _merge_hatches(_drop_twins(strokes, mmpp), mmpp, strength)
    return _to_source(strokes, bgr.shape, work.shape)


# ---------------------------------------------------------------- slivers
def _sliver_tangents(p, k=3):
    idx = np.arange(len(p))
    d = p[np.minimum(idx + k, len(p) - 1)] - p[np.maximum(idx - k, 0)]
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


def _sliver_loop_width(q):
    """Twice the largest inscribed radius of a closed stroke (px)."""
    z = 4.0
    o = q.min(0) - 2
    w, h = np.ceil((q.max(0) - o + 2) * z).astype(int)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round((q - o) * z).astype(np.int32)], 1)
    return 2.0 * float(cv2.distanceTransform(m, cv2.DIST_L2, 5).max()) / z


def _sliver_midline(q):
    """Centreline of a thin closed loop: split it at its two farthest points
    and average the two sides at equal arc-length fractions."""
    p = _densify(np.vstack([q, q[:1]]), 0.5)[:-1]
    d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
    i, j = sorted(np.unravel_index(int(np.argmax(d)), d.shape))
    a, b = p[i:j + 1], np.vstack([p[j:], p[:i + 1]])[::-1]
    m = max(len(a), len(b))
    res = []
    for side in (a, b):
        s = _arc(side)
        t = np.linspace(0.0, s[-1], m)
        res.append(np.stack([np.interp(t, s, side[:, 0]), np.interp(t, s, side[:, 1])], 1))
    return 0.5 * (res[0] + res[1])


def _sliver_unfold(q, w, keep_px):
    """An open stroke that folds back on itself closer than w (a hairpin, a
    hooked end): the fold's shorter-tailed side goes, the other moves onto
    the middle. Returns the remaining pieces (unchanged stroke: [q])."""
    from scipy.spatial import cKDTree
    p = _densify(q, 0.5)
    s, t = _arc(p), _sliver_tangents(p)
    pairs = cKDTree(p).query_pairs(w, output_type="ndarray")
    if not len(pairs):
        return [q]
    i, j = pairs[:, 0], pairs[:, 1]
    ok = (np.abs(s[j] - s[i]) > 2 * w) & (np.einsum("ij,ij->i", t[i], t[j]) < SLIVER_FOLD_DOT)
    if not ok.any():
        return [q]
    i, j = np.minimum(i[ok], j[ok]), np.maximum(i[ok], j[ok])
    late = np.unique(j)
    runs = np.split(late, np.nonzero(np.diff(late) > 4)[0] + 1)
    orig = p.copy()
    gone = np.zeros(len(p), bool)
    for r in runs:
        b0, b1 = r[0], r[-1]
        mate = i[(j >= b0) & (j <= b1)]
        a0, a1 = mate.min(), mate.max()
        if a1 >= b0:
            continue
        if s[-1] - s[b1] < keep_px or s[a0] < keep_px:   # a hooked end: the tail goes
            if s[-1] - s[b1] <= s[a0]:
                drop, keep = np.arange(b0, b1 + 1), np.arange(a0, a1 + 1)
            else:
                drop, keep = np.arange(a0, a1 + 1), np.arange(b0, b1 + 1)
        else:                                  # a spur mid-stroke: retrace it on its centreline
            drop, keep = None, np.r_[np.arange(a0, a1 + 1), np.arange(b0, b1 + 1)]
        keep = keep[~gone[keep]]
        for side, other in ((keep, drop),) if drop is not None else (
                (keep[keep <= a1], np.arange(b0, b1 + 1)), (keep[keep >= b0], np.arange(a0, a1 + 1))):
            if len(side):
                dist, k = cKDTree(orig[other]).query(orig[side])
                near = dist <= 1.5 * w
                p[side[near]] = 0.5 * (orig[side[near]] + orig[other][k[near]])
        if drop is None:
            p[a1 + 1:b0] = np.linspace(p[a1], p[b0], b0 - a1 + 1)[1:-1]
            continue
        gone[drop] = True
        gone[a1 + 1:b0] = True                 # and the hairpin's tip
    pieces = np.split(np.arange(len(p)), np.nonzero(np.diff(gone.astype(int)))[0] + 1)
    return [p[r] for r in pieces if not gone[r[0]] and len(r) >= 2 and polyline_length(p[r]) >= keep_px]


def _sliver_turning(q, chord):
    s = _arc(q)
    n = int(s[-1] // chord)
    if n < 2:
        return 0.0
    t = np.arange(n + 1) * chord
    r = np.stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], 1)
    a = np.arctan2(*np.diff(r, axis=0).T[::-1])
    return float(np.abs((np.diff(a) + np.pi) % (2 * np.pi) - np.pi).sum())


def _sliver_facing(q, gap):
    """Open stroke whose two ends are within `gap`, one pointing at the other."""
    e = q[-1] - q[0]
    d = float(np.linalg.norm(e))
    if d > gap or polyline_length(q) < 4 * max(d, 1.0):
        return False
    if d < 1e-6:
        return True
    t = _sliver_tangents(q)
    return max(float(-t[0] @ e), float(t[-1] @ -e)) / d > CLOSE_FACING_DOT


def _sliver_cleanup(strokes, mmpp):
    """Post-vectorisation drawability pass: thin closed loops -> centreline,
    folded-back stroke parts removed, small doodles dropped, nearly closed
    loops closed."""
    w = SLIVER_MM / mmpp
    keep_px = SLIVER_KEEP_MM / mmpp
    out = []
    for q, closed, st, label in strokes:
        if closed:
            width = _sliver_loop_width(q)
            if width < w and 0.5 * polyline_length(np.vstack([q, q[:1]])) >= SLIVER_ELONG * width:
                mid = _sliver_midline(q)
                if polyline_length(mid) >= keep_px:
                    out.append((mid, False, st, label))
                continue
            out.append((q, closed, st, label))
            continue
        for p in _sliver_unfold(q, w, keep_px):
            box = float((p.max(0) - p.min(0)).max()) * mmpp
            turn = _sliver_turning(p, CURL_CHORD_MM / mmpp)
            if box < CURL_BOX_MM and turn > CURL_TURN:
                continue
            out.append((p, _sliver_facing(p, CLOSE_GAP_MM / mmpp), st, label))
    return out


# --------------------------------------------------------------- regions
def _stroke_score(st):
    return st[2] * np.sqrt(polyline_length(st[0])) * (LOOP_BONUS if st[1] else 1.0)


def _straight_len(q, tol_px, min_px):
    """Length of q's Douglas-Peucker segments at least min_px long (its straight runs)."""
    a = cv2.approxPolyDP(q.astype(np.float32).reshape(-1, 1, 2), float(tol_px), False).reshape(-1, 2)
    seg = np.hypot(*np.diff(a, axis=0).T)
    return float(seg[seg >= min_px].sum())


def _is_texture_like(st, length, mmpp):
    """Short and curved: under TEX_SHORT_MM, and less than half of it in straight runs."""
    return (length * mmpp < TEX_SHORT_MM
            and _straight_len(st[0], STRAIGHT_TOL_MM / mmpp, STRAIGHT_MIN_MM / mmpp) < 0.5 * length)


def scene_kind(strokes, mmpp, faces=()):
    """'portrait' (a portrait-sized face), 'textured' or 'structured', and the textured share.

    The share is the ink in short, curved, open strokes. Water, foliage, hair
    and knitwear raise it; facades, interiors and streets are mostly long or
    straight lines. On the evaluation set: structured scenes 0.04-0.125, the
    bridge over rough water 0.17, portraits 0.14-0.44.
    """
    lengths = [polyline_length(st[0]) for st in strokes]
    total = sum(lengths)
    curvy = sum(L for st, L in zip(strokes, lengths) if not st[1] and _is_texture_like(st, L, mmpp))
    share = curvy / total if total else 0.0
    if faces:
        return "portrait", share
    return ("textured" if share >= TEX_SCENE_SHARE else "structured"), share


def _thin_texture(strokes, shape, mmpp, protect=()):
    """Cap the short-stroke ink of every TEX_CELL_MM cell at TEX_CELL_INK_MM.

    An artist suggests water, leaves or a tweed jacket with a few marks; the
    detectors find every ripple. Candidates are strokes shorter than
    TEX_SHORT_MM outside protected boxes (portrait faces); they are taken
    strongest first, and one is kept only while every crowded cell it runs
    through still has room. Long strokes and cells that are not crowded are
    never touched. Used on portraits and textured scenes only (scene_kind):
    on facades the short strokes are windows and coffers.
    strokes: [(points, closed, strength, label)] in pixels of `shape`.
    """
    h, w = shape[:2]
    cell = TEX_CELL_MM / mmpp
    gw = int(np.ceil(w / cell))
    cap = TEX_CELL_INK_MM / mmpp
    lengths = [polyline_length(st[0]) for st in strokes]
    cand = [i for i, st in enumerate(strokes) if lengths[i] * mmpp < TEX_SHORT_MM
            and share_in_boxes(st[0], protect) < 0.5]
    if not cand:
        return strokes
    ink = {}                                     # stroke -> {cell: px of ink}
    total = np.zeros(int(np.ceil(h / cell)) * gw)
    for i in cand:
        d = _densify(strokes[i][0], 1.0)
        c = (np.clip(d[:, 1], 0, h - 1) // cell).astype(int) * gw + (np.clip(d[:, 0], 0, w - 1) // cell).astype(int)
        cells, n = np.unique(c, return_counts=True)
        ink[i] = dict(zip(cells.tolist(), n.astype(float).tolist()))
        np.add.at(total, cells, n)
    crowded = total > cap
    if not crowded.any():
        return strokes
    used = np.zeros_like(total)
    drop = set()
    for i in sorted(cand, key=lambda i: -_stroke_score(strokes[i])):
        mine = [(c, a) for c, a in ink[i].items() if crowded[c]]
        if any(used[c] + a > cap for c, a in mine):
            drop.add(i)
            continue
        for c, a in mine:
            used[c] += a
    return [st for i, st in enumerate(strokes) if i not in drop]


def _silhouette(bgr, faces, mmpp, drawn=()):
    """Outline of the person each portrait face belongs to (regions.person_mask).

    A dark coat on a dark backdrop or a soft-lit shoulder has too little
    contrast for the line detectors, but the person is one region. Runs along
    the image border are dropped, so are runs where the image shows no edge
    (median gradient under SIL_EDGE_DE over SIL_RUN_MM), and so is every part
    within D_DUP_MM of a stroke already `drawn`: the outline only fills gaps.
    Returns strokes (points, closed, strength, label) in source pixels.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (0, 0), 1.0).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.sqrt((gx * gx + gy * gy).sum(2))
    h, w = bgr.shape[:2]
    border = max(2.0, 4.0 * 1.25 / mmpp)
    win = max(3, int(round(SIL_RUN_MM / mmpp)))
    ink = np.zeros((h, w), np.uint8)
    for q, *_ in drawn:
        cv2.polylines(ink, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], False, 255, 1)
    free = ndi.distance_transform_edt(ink == 0) > D_DUP_MM / mmpp if len(drawn) else np.ones((h, w), bool)
    out = []
    for face in faces[:2]:
        mask = person_mask(bgr, face).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            q = _densify(c.reshape(-1, 2).astype(np.float64), 1.0)
            if len(q) < win:
                continue
            g = ndi.median_filter(_sample(grad, q), size=win, mode="wrap")
            inner = ((q[:, 0] > border) & (q[:, 0] < w - 1 - border)
                     & (q[:, 1] > border) & (q[:, 1] < h - 1 - border))
            good = inner & (g >= SIL_EDGE_DE) & _sample(free, q)
            for idx in _runs(good):
                if not good[idx[0]] or len(idx) < 2:
                    continue
                run = smooth_polyline(q[idx], SMOOTH_MM / mmpp, False)
                if polyline_length(run) * mmpp >= SIL_MIN_MM:
                    out.append((run, False, SIL_STRENGTH, len(LABELS) - 1))
    return out


# ------------------------------------------------------------------- entry
def extract_photo(bgr, mm_per_px, config=None, method="ridges", faces=None):
    """Photo -> VectorPaths in source pixels (layers "edge" / "line").

    mm_per_px is the board scale of one source pixel (loading.board_scale).
    The tuning constants at module top are reference millimetres (see
    REFERENCE_MARKER_MM): with processing.marker_mm = m every length rule
    scales by m / 2, and the stroke cap by 2 / m (finer marker, more strokes;
    the ink budget and the plot-time cap still bound the plot).
    processing.photo_line_detector picks "steger" (default) or "kernel".
    processing.photo_regions (default on) applies the region rules: the
    texture ceiling (_thin_texture), with portrait faces protected. `faces`
    are regions.detect_faces boxes; None detects them here.
    """
    proc = (config or {}).get("processing", {}) or {}
    k = float(proc.get("marker_mm", REFERENCE_MARKER_MM)) / REFERENCE_MARKER_MM
    if k <= 0:
        raise ValueError("processing.marker_mm must be positive")
    ref_mm_per_px = mm_per_px / k                # reference mm per source pixel
    detector = proc.get("photo_line_detector", LINE_DETECTOR)
    regions = bool(proc.get("photo_regions", True))
    if method == "ridges":
        strokes = _extract_ridges(bgr, ref_mm_per_px, detector)
    elif method == "structure":
        strokes = _extract_structure(bgr, ref_mm_per_px)
    else:
        raise ValueError(f"unknown photo method: {method!r}")
    if regions:
        if faces is None:
            faces = detect_faces(bgr)
        protect = [grow(f, FACE_PROTECT_PAD) for f in faces]
        kind, share = scene_kind(strokes, ref_mm_per_px, faces)
        if share >= (TEX_PORTRAIT_SHARE if kind == "portrait" else TEX_SCENE_SHARE):
            strokes = _thin_texture(strokes, bgr.shape, ref_mm_per_px, protect)
        if kind == "portrait":
            strokes = strokes + _silhouette(bgr, faces, ref_mm_per_px, strokes)
    else:
        kind, share = "structured", None
    max_strokes = int(round(MAX_STROKES / k))
    if len(strokes) > max_strokes:   # a busy scene: short faint fragments go first
        score = [_stroke_score(st) for st in strokes]
        keep = set(np.argsort(score)[::-1][:max_strokes].tolist())
        strokes = [st for i, st in enumerate(strokes) if i in keep]
    if method == "ridges":
        strokes = _sliver_cleanup(strokes, ref_mm_per_px)
    paths = []
    for q, closed, strength, label in strokes:
        name = LABELS[label]
        paths.append(VectorPath(q, "edge" if name == "edge" else "line", source="photo", closed=closed,
                                metadata={"strength": strength, "polarity": name, "method": method,
                                          "scene": kind, "faces": len(faces or ())}))
    return paths

"""Regions of a photo that are drawn by their own rules.

Classical detectors only (OpenCV ships everything used here):

- faces: the Haar frontal-face cascade. A face big enough to be the subject
  (FACE_MIN_FRAC of the image's short side) turns on the portrait rules in
  the photo branch; small crowd faces do not.
- the person around a face: GrabCut seeded from the face box, so a dark coat
  on a dark backdrop still gets its outline.

Boxes are (x0, y0, x1, y1) in source pixels.
"""

import cv2
import numpy as np

FACE_CASCADE = "haarcascade_frontalface_default.xml"
FACE_DETECT_LONG = 800      # detect on a copy with this long side
FACE_MIN_FRAC = 0.10        # a face smaller than this share of the short side is a crowd face
FACE_NEIGHBOURS = 6         # Haar minNeighbors: higher = fewer false faces
FACE_MAX = 4                # at most this many portrait faces (largest first)
FACE_OVERLAP = 0.3          # a box overlapping a larger one by this share of its own area is the same face
EYE_CASCADES = ("haarcascade_eye.xml", "haarcascade_lefteye_2splits.xml", "haarcascade_righteye_2splits.xml")
EYE_NEIGHBOURS = 4          # a face is kept only if one of these cascades finds an eye in its upper part
EYE_REGION = 0.6            # (the top 60 % of the box)

PERSON_LONG = 500           # GrabCut runs on a copy with this long side
PERSON_ITERS = 4
PERSON_BODY_W = 3.2         # the probable-person box: this many face widths wide...
PERSON_HEAD_UP = 0.6        # ...from this many face heights above the face down to the image bottom
PERSON_BORDER = 0.03        # the top, left and right image border strips (this share) are background

_cascades = {}


def _cascade(name):
    if name not in _cascades:
        _cascades[name] = cv2.CascadeClassifier(cv2.data.haarcascades + name)
    return _cascades[name]


def _has_eye(grey, box):
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    top = grey[max(0, y0):max(0, y0) + int((y1 - y0) * EYE_REGION), max(0, x0):x1]
    if min(top.shape) < 12:
        return False
    side = max(6, (x1 - x0) // 10)
    # the split-eye cascades also find deep-set eyes in shadow (Lincoln)
    return any(len(_cascade(name).detectMultiScale(top, 1.1, EYE_NEIGHBOURS, minSize=(side, side)))
               for name in EYE_CASCADES)


def _overlap(a, b):
    """Area of a & b over the area of a."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)


def detect_faces(bgr):
    """Portrait-sized frontal faces, largest first, as (x0, y0, x1, y1) source-pixel boxes.

    Haar face boxes are cheap and sometimes wrong (a mural, a mission patch):
    a box is kept only if the eye cascade finds an eye in its upper part, and
    one box per overlapping group (largest first).
    """
    h, w = bgr.shape[:2]
    f = min(1.0, FACE_DETECT_LONG / max(h, w))
    small = cv2.resize(bgr, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    grey = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    min_side = max(24, int(FACE_MIN_FRAC * min(grey.shape)))
    found = _cascade(FACE_CASCADE).detectMultiScale(grey, scaleFactor=1.1, minNeighbors=FACE_NEIGHBOURS,
                                                    minSize=(min_side, min_side))
    kept = []
    for x, y, fw, fh in sorted(found, key=lambda b: -b[2] * b[3]):
        box = (float(x), float(y), float(x + fw), float(y + fh))
        if any(_overlap(box, k) > FACE_OVERLAP for k in kept) or not _has_eye(grey, box):
            continue
        kept.append(box)
    return [tuple(v / f for v in b) for b in kept[:FACE_MAX]]


def grow(box, frac, shape=None):
    """A box grown by `frac` of its size on every side (clipped to `shape` if given)."""
    x0, y0, x1, y1 = box
    dx, dy = frac * (x1 - x0), frac * (y1 - y0)
    out = [x0 - dx, y0 - dy, x1 + dx, y1 + dy]
    if shape is not None:
        h, w = shape[:2]
        out = [max(0.0, out[0]), max(0.0, out[1]), min(w - 1.0, out[2]), min(h - 1.0, out[3])]
    return tuple(out)


def share_in_boxes(points, boxes):
    """Share of `points` (N x 2, x y) that lie inside any of `boxes`."""
    if not boxes or not len(points):
        return 0.0
    inside = np.zeros(len(points), bool)
    for x0, y0, x1, y1 in boxes:
        inside |= (points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)
    return float(inside.mean())


def person_mask(bgr, face):
    """Foreground mask (source size, bool) of the person a face belongs to.

    GrabCut is seeded with the face as sure foreground, a box from just above
    the head down to the image bottom (PERSON_BODY_W face widths wide) as
    probable foreground, the top, left and right border strips as sure
    background (a close-up fills the frame, but not its edges) and the rest
    as probable background.
    """
    h, w = bgr.shape[:2]
    f = min(1.0, PERSON_LONG / max(h, w))
    small = cv2.resize(bgr, (max(8, round(w * f)), max(8, round(h * f))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    x0, y0, x1, y1 = (v * f for v in face)
    fw, fh = x1 - x0, y1 - y0
    cx = 0.5 * (x0 + x1)
    mask = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
    bx0, bx1 = int(max(0, cx - 0.5 * PERSON_BODY_W * fw)), int(min(sw, cx + 0.5 * PERSON_BODY_W * fw))
    by0 = int(max(0, y0 - PERSON_HEAD_UP * fh))
    mask[by0:, bx0:bx1] = cv2.GC_PR_FGD
    b = max(2, int(round(PERSON_BORDER * min(sh, sw))))
    mask[:b], mask[:, :b], mask[:, -b:] = cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD
    inner = grow((x0, y0, x1, y1), -0.15)
    mask[int(inner[1]):int(inner[3]), int(inner[0]):int(inner[2])] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(small, mask, None, bgd, fgd, PERSON_ITERS, cv2.GC_INIT_WITH_MASK)
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    # the face's own component only (GrabCut can leave islands in the background)
    n, lbl = cv2.connectedComponents(fg)
    if n > 2:
        c = lbl[int(0.5 * (y0 + y1)), int(cx)]
        if c:
            fg = (lbl == c).astype(np.uint8)
    return cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST) > 0

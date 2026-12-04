"""Image loading, photo-frame removal, graphic/photo routing and board scale."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from artbot.gcode_generation.clipping import draw_scale

_ORIENTATION_TAG = 0x0112

# photo frame: a plain band at an image edge followed by an abrupt content change
FRAME_MAX_FRAC = 0.08       # a frame band may cover at most this fraction of the side
FRAME_PLAIN_DIST = 12.0     # BGR distance from the edge colour that still counts as frame
FRAME_PLAIN_FRAC = 0.98     # share of a line's pixels that must be frame-coloured
FRAME_CHANGED_DIST = 25.0   # BGR distance that counts as "not frame colour"
FRAME_CHANGED_FRAC = 0.6    # share of the first content line that must differ
FRAME_MARGIN = 3            # extra lines skipped past the band (blurred transition)

# graphic/photo classifier (k-means palette fit + border colour spread)
CLS_SIZE = 400              # classify on a copy with this long side
CLS_K = 4                   # palette size
CLS_FIT_DE = 5.0            # a pixel "fits" the palette within this Lab distance
CLS_GRAPHIC_FIT = 0.60      # palette_fit above this -> graphic
CLS_BORDER_SPREAD = 12.0    # graphics sit on a plain background (90th pct dE of border)
CLS_RAMP_DE = (1.0, 6.0)    # "ramp" pixels change by this much per px (dE): shading, not flat, not an edge
CLS_EDGE_DE = 6.0           # "edge" pixels change by more
CLS_MAX_RAMP = 0.30         # graphics have few ramp pixels (photos >= 0.32 on the eval set)...
CLS_LINEART_EDGE = 0.30     # ...unless they are line art (an engraving: dense sharp hatching)
CLS_FLAT_RAMP = 0.15        # nearly no shading at all: a graphic even on a busy border (a seal to the edge)
CLS_FLAT_FIT = 0.45
CLS_SEED = 12345


def _exif_orientation(path):
    """EXIF Orientation tag (1-8), 1 when absent or unreadable."""
    try:
        with Image.open(path) as image:
            if image.format == "TIFF":
                return 1  # OpenCV's TIFF decoder already applies it, even with IMREAD_UNCHANGED
            return int(image.getexif().get(_ORIENTATION_TAG, 1))
    except Exception:  # not an EXIF-capable format, or a decoder Pillow lacks
        return 1


def _apply_orientation(image, orientation):
    """Turn a decoded array upright, as viewers do for EXIF orientations 2-8."""
    if orientation in (5, 6, 7, 8):
        image = np.rot90(image, -1 if orientation in (5, 6) else 1)
    if orientation in (2, 3, 5, 7):
        image = image[:, ::-1]
    if orientation in (3, 4):
        image = image[::-1]
    return np.ascontiguousarray(image)


def load_image(path):
    """Read any image as BGR uint8; transparency is composited over white.

    Images are turned upright from their EXIF orientation tag (portrait phone
    photos), including images with alpha.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    # imdecode instead of imread so non-ASCII Windows paths work
    data = np.fromfile(str(path), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    image = _apply_orientation(image, _exif_orientation(path))
    if image.dtype == np.uint16:
        image = (image >> 8).astype(np.uint8)
    elif image.dtype != np.uint8:  # float HDR/EXR style data in 0..1
        image = np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 2:  # grey + alpha
        image = np.dstack([image[:, :, 0]] * 3 + [image[:, :, 1]])
    if image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        rgb = image[:, :, :3].astype(np.float32)
        return np.round(rgb * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return image[:, :, :3].copy()


def _band_width(get_line, size):
    """Lines to strip from one side, or 0 when that side has no frame."""
    limit = max(1, int(FRAME_MAX_FRAC * size))
    ref = np.median(get_line(0), axis=0)

    def differs(i, dist):
        return np.linalg.norm(get_line(i) - ref, axis=1) > dist

    n = 0
    while n < limit and np.mean(~differs(n, FRAME_PLAIN_DIST)) >= FRAME_PLAIN_FRAC:
        n += 1
    if n == 0 or n >= limit:
        return 0  # no plain band, or the plain area is content (sky, logo margin)
    # the band must end abruptly in content, not fade into a plain area (centerline_fusion)
    probe = range(n, min(size, n + FRAME_MARGIN))
    if not any(np.mean(differs(i, FRAME_CHANGED_DIST)) > FRAME_CHANGED_FRAC for i in probe):
        return 0
    return n + FRAME_MARGIN


def crop_frame(bgr):
    """Strip a plain photo frame; returns (cropped image, (x0, y0) offset)."""
    h, w = bgr.shape[:2]

    def line(index, axis):  # one row/column as float, so big images are never copied whole
        return (bgr[index] if axis == 0 else bgr[:, index]).astype(np.float32)

    top = _band_width(lambda i: line(i, 0), h)
    bottom = _band_width(lambda i: line(h - 1 - i, 0), h)
    left = _band_width(lambda i: line(i, 1), w)
    right = _band_width(lambda i: line(w - 1 - i, 1), w)
    if top + bottom >= h // 2 or left + right >= w // 2:
        return bgr, (0, 0)
    return bgr[top:h - bottom, left:w - right], (left, top)


def _lab(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def _border_pixels(img, t):
    c = img.shape[2]
    return np.concatenate([img[:t].reshape(-1, c), img[-t:].reshape(-1, c),
                           img[:, :t].reshape(-1, c), img[:, -t:].reshape(-1, c)])


def classify(bgr):
    """'graphic' or 'photo' plus stats (graphic_router's classifier).

    Flat graphics are explained by a few colours (high palette_fit) and sit on
    a plain background (low border_spread); photos have shading everywhere,
    so they also have many "ramp" pixels (a gentle colour gradient, 1-6 dE/px).
    A black-and-white portrait on a dark backdrop or a close-up of a stone wall
    fits a small palette, but its ramp share gives it away. Line art (an
    engraving) has ramps between its hatching, but far more sharp edges.
    """
    h, w = bgr.shape[:2]
    f = min(1.0, CLS_SIZE / max(h, w))
    small = cv2.resize(bgr, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    lab = _lab(small)
    z = lab.reshape(-1, 3)
    cv2.setRNGSeed(CLS_SEED)
    k = min(CLS_K, len(z))
    _, labels, centres = cv2.kmeans(z, k, None,
                                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5),
                                    3, cv2.KMEANS_PP_CENTERS)
    fit = float((np.linalg.norm(z - centres[labels.ravel()], axis=1) < CLS_FIT_DE).mean())
    border = _border_pixels(lab, 2)
    spread = float(np.percentile(np.linalg.norm(border - np.median(border, 0), axis=1), 90))
    gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    g = np.sqrt((gx * gx + gy * gy).sum(2))                    # dE per px
    ramp = float(((g >= CLS_RAMP_DE[0]) & (g < CLS_RAMP_DE[1])).mean())
    edge = float((g >= CLS_EDGE_DE).mean())
    flat_art = fit > CLS_GRAPHIC_FIT and spread < CLS_BORDER_SPREAD and (ramp < CLS_MAX_RAMP or edge > CLS_LINEART_EDGE)
    unshaded = ramp < CLS_FLAT_RAMP and fit > CLS_FLAT_FIT
    kind = "graphic" if flat_art or unshaded else "photo"
    lineart = kind == "graphic" and ramp >= CLS_MAX_RAMP and edge > CLS_LINEART_EDGE
    return kind, {"palette_fit": round(fit, 3), "border_spread": round(spread, 2),
                  "ramp": round(ramp, 3), "edge": round(edge, 3), "lineart": bool(lineart)}


def board_scale(width_px, height_px, config):
    """Board mm per source pixel, as artbot.gcode_generation.clipping.scale_paths fits it."""
    machine = config.get("machine", {})
    margin = float(machine.get("buffer_mm", 50))
    usable_w = max(1.0, float(machine.get("work_area_width_mm", 1700)) - 2 * margin)
    usable_h = max(1.0, float(machine.get("work_area_height_mm", 1100)) - 2 * margin)
    return min(usable_w / width_px, usable_h / height_px) * draw_scale(config)

"""Gated pre-denoise: sensor grain and JPEG blotches out before routing and tracing.

The photo engine follows every faint step it finds, so grain in a flat wall
or sky becomes hundreds of short scribbles (the benchmark's noisy building:
precision 0.50; a phone photo of a logo: 0.57). Non-local means removes that
grain and keeps edges. Clean artwork must stay untouched, so it runs only
when the image is noisy:

    noise_level: the RMS of what a mild non-local-means pass removes from the
    flattest half of the image (lowest gradient), at NOISE_LONG px. Clean
    renders measure <= 1.0 (the pass rounds a little), grainy photos 1.5-3.5.

The image is then denoised at full size with strength DENOISE_H.
"""

import cv2
import numpy as np

NOISE_LONG = 1300           # noise is measured on a copy with this long side (the photo engine's scale)
NOISE_PROBE_H = 6.0         # strength of the measuring pass
FLAT_PCT = 50.0             # the flattest half of the image (gradient of the denoised copy)...
TRIM_PCT = 95.0             # ...with the largest 5 % of residuals (edges it moved) left out
DENOISE_MIN = 1.5           # default of processing.denoise_min_noise: denoise from this noise level
DENOISE_H = 6.0             # non-local-means strength (luminance and colour)
TEMPLATE, SEARCH = 7, 21    # non-local-means window sizes


def _nlm(bgr, h):
    return cv2.fastNlMeansDenoisingColored(bgr, None, h, h, TEMPLATE, SEARCH)


def noise_level(bgr):
    """Grain level (grey levels RMS) of `bgr`, measured at NOISE_LONG px."""
    f = NOISE_LONG / max(bgr.shape[:2])
    img = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else bgr
    den = cv2.cvtColor(_nlm(img, NOISE_PROBE_H), cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad = cv2.magnitude(cv2.Sobel(den, cv2.CV_32F, 1, 0), cv2.Sobel(den, cv2.CV_32F, 0, 1))
    flat = grad <= np.percentile(grad, FLAT_PCT)
    r = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) - den)[flat]
    if not len(r):
        return 0.0
    r = r[np.abs(r) <= np.percentile(np.abs(r), TRIM_PCT)]
    return float(np.sqrt(np.mean(r ** 2))) if len(r) else 0.0


def maybe_denoise(bgr, config):
    """(image, info): `bgr` denoised when processing.denoise asks for it.

    processing.denoise: auto (default: when noise_level >= denoise_min_noise),
    always, or off.
    """
    proc = (config or {}).get("processing", {}) or {}
    mode = proc.get("denoise", "auto")
    if isinstance(mode, bool):          # YAML reads a bare off / on as a boolean
        mode = "auto" if mode else "off"
    if mode not in ("auto", "always", "off"):
        raise ValueError(f"unknown processing.denoise: {mode!r}")
    if mode == "off":
        return bgr, {"mode": "off", "applied": False}
    level = noise_level(bgr)
    apply = mode == "always" or level >= float(proc.get("denoise_min_noise", DENOISE_MIN))
    info = {"mode": mode, "noise": round(level, 2), "applied": bool(apply)}
    return (_nlm(bgr, DENOISE_H) if apply else bgr), info

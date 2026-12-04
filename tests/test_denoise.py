"""Gated pre-denoise: grainy images are cleaned, clean artwork is left alone."""

import cv2
import numpy as np
import pytest

from artbot.image_processing.denoise import DENOISE_MIN, maybe_denoise, noise_level


def _drawing():
    img = np.full((500, 800, 3), 235, np.uint8)
    cv2.rectangle(img, (100, 100), (400, 350), (60, 90, 160), -1)
    cv2.circle(img, (600, 250), 120, (30, 30, 30), 6)
    return img


def _grainy(img, sigma=10.0, seed=0):
    noise = np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def test_clean_artwork_measures_low_and_is_untouched():
    img = _drawing()
    assert noise_level(img) < DENOISE_MIN
    out, info = maybe_denoise(img, {"processing": {}})
    assert out is img and not info["applied"]


def test_grainy_image_is_denoised():
    img = _grainy(_drawing())
    assert noise_level(img) > 2 * DENOISE_MIN
    out, info = maybe_denoise(img, {"processing": {}})
    assert info["applied"]
    flat = (slice(150, 300), slice(150, 350))        # inside the filled rectangle
    def grain(a):                                    # per-channel spread inside one flat colour
        return float(a[flat].reshape(-1, 3).astype(np.float32).std(axis=0).mean())
    assert grain(out) < 0.5 * grain(img)


@pytest.mark.parametrize("mode, applied", [("off", False), (False, False), ("always", True)])
def test_denoise_modes(mode, applied):
    _, info = maybe_denoise(_drawing(), {"processing": {"denoise": mode}})
    assert info["applied"] is applied


def test_bad_denoise_mode_raises():
    with pytest.raises(ValueError):
        maybe_denoise(_drawing(), {"processing": {"denoise": "sometimes"}})

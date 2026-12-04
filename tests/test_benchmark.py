"""The ideal-drawing benchmark scores its own ideal as perfect and an empty plot as nothing."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bench_scenes  # noqa: E402
import benchmark  # noqa: E402

from artbot.model import VectorPath  # noqa: E402
from artbot.utils.config_loader import load_config  # noqa: E402

DIAG = {"crop": {"x0": 0, "y0": 0, "width": bench_scenes.W, "height": bench_scenes.H}}


@pytest.mark.parametrize("name", ["lineart_house", "logo_flat", "architecture__noise"])
def test_ideal_scores_itself_perfectly(name):
    config = load_config()
    scene = bench_scenes.make(name)
    ideal = benchmark._ideal_on_board(scene, DIAG, config)
    to_board = benchmark._board_transform(DIAG, config)
    paths = [VectorPath(to_board(q), "ideal") for q in scene.ideal_lines if len(q) >= 2]
    recall, precision = benchmark.line_scores(paths, ideal)
    assert recall > 0.98 and precision > 0.98
    assert benchmark.line_scores([], ideal) == (0.0, 0.0)
    off = [VectorPath(p.points + [40.0, 0.0], "ideal") for p in paths]       # the same drawing, 40 mm off
    assert max(benchmark.line_scores(off, ideal)) < 0.6


def test_tone_corr_rewards_matching_darkness():
    config = load_config()
    scene = bench_scenes.make("tonal_steps")
    dark, area = benchmark._image_on_board(scene.image, DIAG, config)
    board = (255 * (1 - dark)).astype(np.uint8)                  # a "plot" that is the image itself
    assert benchmark.tone_corr(board, dark, area) > 0.99
    assert benchmark.tone_corr(np.full_like(board, 255), dark, area) == 0.0
    assert benchmark.tone_corr(255 - board, dark, area) < -0.9


def test_every_scene_builds_with_an_ideal():
    for name in bench_scenes.all_names():
        scene = bench_scenes.make(name)
        assert scene.image.shape == (bench_scenes.H, bench_scenes.W, 3)
        assert scene.ideal_mask.sum() > 1000 and scene.ideal_lines

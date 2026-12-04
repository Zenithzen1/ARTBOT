"""Stroke joining: connectors are taken only where the marker would not show them."""

import copy

import numpy as np

from artbot.gcode_generation.generator import estimate_minutes
from artbot.gcode_generation.joining import chain_strokes, join_strokes
from artbot.model import VectorPath
from artbot.pipeline import cap_minutes, quality_metrics
from artbot.utils.config_loader import DEFAULT_CONFIG

MARKER = 1.0


def _p(*pts, rank=None):
    path = VectorPath(np.array(pts, float), "edge")
    if rank is not None:
        path.metadata["rank"] = rank
    return path


def test_connector_over_drawn_ink_is_joined():
    # two strokes ending on a long line, 6 mm apart along it: the connector retraces the line
    line = _p([100, 100], [200, 100])
    a = _p([130, 140], [130, 100], rank=3)
    b = _p([136, 100], [136, 60], rank=1)
    out = join_strokes([line, a, b], MARKER, 10.0, 0.5)
    assert len(out) == 2
    assert out[1].metadata["joined"] == 2 and out[1].metadata["rank"] == 1
    assert abs(out[1].metadata["connector_mm"] - 6.0) < 1e-6


def test_connector_across_paper_is_not_joined():
    # parallel hatch lines 3 mm apart: joining them would draw a visible zigzag
    a = _p([100, 100], [150, 100])
    b = _p([150, 103], [100, 103])
    assert len(join_strokes([a, b], MARKER, 10.0, 0.5)) == 2
    assert len(chain_strokes([a, b], MARKER, 10.0, 0.5)) == 2


def test_touching_ends_join_without_a_duplicate_point():
    a = _p([0, 0], [10, 0])
    b = _p([10, 0], [10, 10])
    out = join_strokes([a, b], MARKER, 10.0, 0.5)
    assert len(out) == 1 and len(out[0].points) == 3


def test_chaining_finds_touching_strokes_out_of_order_and_reverses_them():
    a = _p([0, 0], [10, 0])
    far = _p([500, 500], [530, 500])
    b = _p([20, 0], [10, 0])                       # touches a's end, stored backwards
    c = _p([20, 0], [20, 15])                      # continues from b's far end
    chains = chain_strokes([a, far, c, b], MARKER, 10.0, 0.5)
    assert len(chains) == 2
    big = max(chains, key=lambda ch: ch.metadata.get("joined", 1))
    assert big.metadata["joined"] == 3 and big.metadata["connector_mm"] == 0.0
    ends = {tuple(big.points[0]), tuple(big.points[-1])}
    assert ends == {(0.0, 0.0), (20.0, 15.0)}


def test_cap_times_the_joined_result():
    config = copy.deepcopy(DEFAULT_CONFIG)
    line = _p([100, 100], [600, 100], rank=0)
    spokes = [_p([x, 100], [x, 160], rank=i + 1) for i, x in enumerate(range(110, 590, 8))]
    paths = [line] + spokes
    plain = estimate_minutes(paths, config)[2]
    joined = estimate_minutes(chain_strokes(paths, MARKER, 10.0, 0.5), config)[2]
    assert joined < plain
    limit = 0.5 * (plain + joined)                 # fits only when joined
    kept, info = cap_minutes(paths, config, limit, prepare=lambda ps: chain_strokes(ps, MARKER, 10.0, 0.5))
    assert not info["applied"] and sum(p.metadata.get("joined", 1) for p in kept) == len(paths)


def test_retraced_connectors_do_not_count_as_doubled_lines():
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["processing"]["marker_mm"] = MARKER
    line = _p([100, 100], [400, 100])
    a = _p([150, 160], [150, 100])
    b = _p([200, 100], [200, 160])
    joined = join_strokes([line, a, b], MARKER, 60.0, 0.5)
    assert len(joined) == 2
    assert quality_metrics(joined, config)["coverage_efficiency"] > 0.95

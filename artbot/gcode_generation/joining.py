"""Join consecutive strokes when the pen-down connector would not show.

Every stroke costs a travel move and four pen settles (about 0.6 s plus the
move). Two strokes in drawing order can be drawn as one when the straight
connector from the end of the first to the start of the second adds at most
`visible_mm` of new ink: it is tiny, or it runs over lines that are drawn
anyway. A permanent marker shows every other connector, so those stay
pen-up moves.
"""

import cv2
import numpy as np

JOIN_RES_MM = 0.2           # raster cell of the ink map used to test connectors
MIN_SEGMENT_MM = 0.01       # a connector shorter than this is no segment at all


def _ink_map(paths, marker_mm):
    allpts = np.vstack([p.points for p in paths])
    lo = np.floor(allpts.min(0)) - 2 * marker_mm
    hi = np.ceil(allpts.max(0)) + 2 * marker_mm
    f = 1.0 / JOIN_RES_MM
    w, h = (np.ceil((hi - lo) * f)).astype(int) + 1
    ink = np.zeros((h, w), np.uint8)
    thick = max(1, int(round(marker_mm * f)))
    for p in paths:
        pts = np.round((p.points - lo) * f).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(ink, [pts], False, 255, thick)
    return ink, lo, f


def _new_ink(a, b, ink, lo, f):
    """Length (mm) of the segment a -> b that lies off the ink map."""
    gap = float(np.linalg.norm(b - a))
    n = max(2, int(np.ceil(gap / JOIN_RES_MM)) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    q = np.round((a + t * (b - a) - lo) * f).astype(int)
    q[:, 0] = q[:, 0].clip(0, ink.shape[1] - 1)
    q[:, 1] = q[:, 1].clip(0, ink.shape[0] - 1)
    off = ink[q[:, 1], q[:, 0]] == 0
    return float(off.sum()) * gap / (n - 1)


def _merge(a, b, gap):
    tail = b.points if gap > MIN_SEGMENT_MM else b.points[1:]
    merged = a.copy(np.vstack([a.points, tail]))
    merged.closed = False
    md = merged.metadata
    ranks = [r for r in (a.metadata.get("rank"), b.metadata.get("rank")) if r is not None]
    if ranks:
        md["rank"] = min(ranks)
    md["joined"] = a.metadata.get("joined", 1) + b.metadata.get("joined", 1)
    md["connector_mm"] = a.metadata.get("connector_mm", 0.0) + b.metadata.get("connector_mm", 0.0) + gap
    return merged


def chain_strokes(paths, marker_mm, max_gap_mm, visible_mm):
    """Chain strokes end to end wherever a hidden connector reaches the next one.

    Drawing order is chosen for short travel, so the stroke that can be
    reached without showing a connector (at a junction, along a line that is
    drawn anyway) is often not the next one. Here every chain starts from the
    longest unused stroke and grows at its tail, then at its head, to the
    nearest unused stroke end (either end; the stroke is reversed to suit)
    whose connector adds at most `visible_mm` of ink. Returns the chains; the
    caller orders them.
    """
    from scipy.spatial import cKDTree

    paths = [p for p in paths if len(p.points) >= 2]
    if len(paths) < 2:
        return [p.copy() for p in paths]
    ink, lo, f = _ink_map(paths, marker_mm)
    ends = np.array([[p.points[0], p.points[-1]] for p in paths]).reshape(-1, 2)   # 2i: start, 2i+1: end
    tree = cKDTree(ends)
    used = np.zeros(len(paths), bool)

    def grow(chain_pts):
        """Indices (path, reversed) appended after chain_pts[-1], greedily."""
        added = []
        tip = chain_pts[-1]
        while True:
            best = None
            for k in sorted(tree.query_ball_point(tip, max_gap_mm), key=lambda k: np.linalg.norm(ends[k] - tip)):
                i = k // 2
                if used[i]:
                    continue
                if _new_ink(tip, ends[k], ink, lo, f) <= visible_mm:
                    best = (i, k % 2 == 1)               # reached its end: draw it reversed
                    break
            if best is None:
                return added
            i, rev = best
            used[i] = True
            added.append(best)
            pts = paths[i].points[::-1] if rev else paths[i].points
            tip = pts[-1]

    out = []
    for start in np.argsort([-len(p.points) for p in paths]):
        if used[start]:
            continue
        used[start] = True
        chain = paths[start].copy()
        for i, rev in grow([chain.points[-1]]):
            nxt = paths[i].copy(paths[i].points[::-1].copy() if rev else None)
            chain = _merge(chain, nxt, float(np.linalg.norm(nxt.points[0] - chain.points[-1])))
        head = grow([chain.points[0]])
        if head:                                       # grow backwards from the head, then flip
            chain = chain.copy(chain.points[::-1].copy())
            for i, rev in head:
                nxt = paths[i].copy(paths[i].points[::-1].copy() if rev else None)
                chain = _merge(chain, nxt, float(np.linalg.norm(nxt.points[0] - chain.points[-1])))
        out.append(chain)
    return out


def join_strokes(paths, marker_mm, max_gap_mm, visible_mm):
    """Merge each stroke into the previous one (in drawing order) when the
    connector between them is at most `max_gap_mm` long and adds at most
    `visible_mm` of ink off the lines already drawn.

    A merged path keeps the first stroke's layer and metadata, the best
    (lowest) "rank" of its parts, "joined" (the number of strokes in it) and
    "connector_mm" (the connector length it retraces, for quality metrics).
    """
    if len(paths) < 2:
        return [p.copy() for p in paths]
    ink, lo, f = _ink_map(paths, marker_mm)
    out = [paths[0].copy()]
    for b in paths[1:]:
        a = out[-1]
        e, s = a.points[-1], b.points[0]
        gap = float(np.linalg.norm(s - e))
        if gap > max_gap_mm or _new_ink(e, s, ink, lo, f) > visible_mm:
            out.append(b.copy())
            continue
        out[-1] = _merge(a, b, gap)
    return out

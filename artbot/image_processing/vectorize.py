"""Skeleton graph -> single-stroke polylines, plus polyline geometry helpers.

All coordinates are (x, y) floats in pixels. Closed polylines repeat their
first point at the end.
"""

import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

SPUR_PX = 10.0              # side branches shorter than this are pruned (2 passes)
PAIR_MAX_TURN_DEG = 50.0    # max bend when a stroke continues through a junction
BRIDGE_PX = 18.0            # aligned stroke ends this close are joined...
BRIDGE_ANGLE_DEG = 35.0     # ...if both point at each other within this angle
JOIN_ANY_PX = 6.0           # stroke ends this close are joined at any angle
END_DIR_PX = 8              # pixels used to estimate the direction at a stroke end

# 8-neighbour offsets as (dy, dx)
_N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ------------------------------------------------------------------ geometry
def polyline_length(points):
    p = np.asarray(points, np.float64)
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) if len(p) > 1 else 0.0


def is_closed(points, tol=1e-6):
    p = np.asarray(points, np.float64)
    return len(p) >= 3 and float(np.linalg.norm(p[0] - p[-1])) <= tol


def _resample(points, step):
    """Points every `step` along the arc (always keeps both ends)."""
    p = np.asarray(points, np.float64)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def smooth_polyline(points, sigma_px, closed):
    """Gaussian smoothing along the arc length (removes the 8-neighbour staircase).

    The path is resampled at <= 1 px so the kernel acts on distance, not on
    vertex count. Open ends stay fixed (odd reflection); closed paths wrap.
    """
    p = np.asarray(points, np.float64)
    if sigma_px <= 0 or len(p) < 3 or polyline_length(p) < 1e-9:
        return p.copy()
    step = float(np.clip(sigma_px / 2.0, 0.25, 1.0))
    q = _resample(p, step)
    if closed:
        q = q[:-1]
    n = len(q)
    r = int(np.ceil(3 * sigma_px / step))
    if closed:
        r = min(r, n - 1)
        if r < 1:
            return p.copy()
        pad = np.vstack([q[-r:], q, q[:r]])
    else:
        r = min(r, n - 1)
        if r < 1:
            return p.copy()
        pad = np.vstack([2 * q[0] - q[r:0:-1], q, 2 * q[-1] - q[-2:-r - 2:-1]])
    x = np.arange(-r, r + 1) * step
    k = np.exp(-0.5 * (x / sigma_px) ** 2)
    k /= k.sum()
    out = np.stack([np.convolve(pad[:, 0], k, "valid"), np.convolve(pad[:, 1], k, "valid")], 1)
    if closed:
        return np.vstack([out, out[:1]])
    out[0], out[-1] = p[0], p[-1]
    return out


def wiggle(points, chord_px):
    """Mean absolute turning per unit length (rad/px), measured on chords of
    `chord_px`: ~0 for straight architecture, high for texture scribbles."""
    p = np.asarray(points, np.float64)
    if chord_px <= 0 or polyline_length(p) < 3 * chord_px:
        return 0.0
    d = np.diff(_resample(p, chord_px), axis=0)
    a = np.arctan2(d[:, 1], d[:, 0])
    turn = np.abs((np.diff(a) + np.pi) % (2 * np.pi) - np.pi)
    return float(np.mean(turn)) / chord_px if len(turn) else 0.0


# ------------------------------------------------------------ skeleton graph
def _graph(skeleton):
    """Split a 1-px skeleton into pixel runs between junction clusters.

    Returns (coords, centres, edges, loops): coords is (M, 2) x, y of every
    skeleton pixel; centres maps cluster label -> mean x, y; an edge is
    [ids, cluster_a, cluster_b] with cluster -1 for none; loops are id lists
    of node-free cycles. Every non-node pixel lands in exactly one run
    (visit-once, as structure_saliency's tracer).
    """
    sk = np.pad(np.asarray(skeleton) > 0, 1)
    h, w = sk.shape
    idx = np.flatnonzero(sk)
    m = len(idx)
    if m == 0:
        return np.zeros((0, 2)), np.zeros((1, 2)), [], []
    ids = np.full(h * w, -1, np.int64)
    ids[idx] = np.arange(m)
    offs = np.array([dy * w + dx for dy, dx in _N8])
    nbr = ids[idx[:, None] + offs[None, :]]          # neighbour ids, -1 if empty
    valid = nbr >= 0
    count = valid.sum(1)
    node = count != 2                                 # ends, junctions, isolated pixels
    node_img = np.zeros(h * w, np.uint8)
    node_img[idx[node]] = 1
    _, lab = cv2.connectedComponents(node_img.reshape(h, w), connectivity=8)
    cluster = lab.ravel()[idx]
    # the two neighbours of every chain pixel (garbage for nodes, never read)
    nb1 = nbr[np.arange(m), np.argmax(valid, 1)]
    nb2 = nbr[np.arange(m), 7 - np.argmax(valid[:, ::-1], 1)]
    coords = np.stack([idx % w - 1, idx // w - 1], 1).astype(np.float64)
    nc = int(cluster.max()) + 1
    weight = np.maximum(np.bincount(cluster[node], minlength=nc), 1)
    centres = np.stack([np.bincount(cluster[node], coords[node, k], nc) / weight for k in (0, 1)], 1)

    nb1l, nb2l, nodel, clusterl = nb1.tolist(), nb2.tolist(), node.tolist(), cluster.tolist()
    visited = bytearray(m)
    nbr_is_chain = valid & ~node[np.where(valid, nbr, 0)]
    starts_n, starts_k = np.nonzero(nbr_is_chain & node[:, None])
    edges = []
    for n0, c in zip(starts_n.tolist(), nbr[starts_n, starts_k].tolist()):
        if visited[c]:
            continue
        visited[c] = 1
        run, prev, cur, end = [n0, c], n0, c, -1
        while True:
            a = nb1l[cur]
            nxt = nb2l[cur] if a == prev else a
            if nodel[nxt]:
                run.append(nxt)
                end = clusterl[nxt]
                break
            if visited[nxt]:
                break
            visited[nxt] = 1
            run.append(nxt)
            prev, cur = cur, nxt
        edges.append([run, clusterl[n0], end])
    loops = []
    for s in np.flatnonzero(~node).tolist():
        if visited[s]:
            continue
        visited[s] = 1
        run, prev, cur = [s], -1, s
        while True:
            a = nb1l[cur]
            nxt = nb2l[cur] if a == prev else a
            if visited[nxt]:
                break
            visited[nxt] = 1
            run.append(nxt)
            prev, cur = cur, nxt
        if len(run) >= 3:
            loops.append(run + [s])
    return coords, centres, edges, loops


def _end_dir(p, side):
    """Unit vector pointing OUT of polyline p at its start (0) or end (1)."""
    q = p if side == 0 else p[::-1]
    k = min(len(q) - 1, END_DIR_PX)
    v = q[0] - q[k]
    n = math.hypot(v[0], v[1])
    return v / n if n > 0 else v


def _pair(cands, link):
    """Greedy best-first matching of (score, end_a, end_b) candidates."""
    for _, a, b in sorted(cands, key=lambda c: c[0]):
        if a in link or b in link:
            continue
        link[a] = b
        link[b] = a


def _assemble(segs, link):
    """Walk segment chains through the end-to-end links; closed chains repeat
    their first point."""
    done = np.zeros(len(segs), bool)
    out = []

    def walk(i, side_in):
        parts, start, closed = [], i, False
        while True:
            done[i] = True
            p = segs[i] if side_in == 0 else segs[i][::-1]
            if parts and np.array_equal(parts[-1][-1], p[0]):
                p = p[1:]
            parts.append(p)
            nxt = link.get((i, 1 - side_in))
            if nxt is None:
                break
            j, s = nxt
            if done[j]:
                closed = j == start
                break
            i, side_in = j, s
        p = np.vstack(parts)
        if closed and not np.array_equal(p[0], p[-1]):
            p = np.vstack([p, p[:1]])
        return p

    for i in range(len(segs)):
        if done[i]:
            continue
        if (i, 0) not in link:
            out.append(walk(i, 0))
        elif (i, 1) not in link:
            out.append(walk(i, 1))
    for i in range(len(segs)):
        if not done[i]:
            out.append(walk(i, 0))
    return [p for p in out if len(p) >= 2]


def _run_lengths(coords, runs):
    """Arc length of every id run, in one vectorised pass."""
    if not runs:
        return np.zeros(0)
    sizes = np.array([len(r) for r in runs])
    pts = coords[np.concatenate(runs)]
    step = np.r_[np.hypot(*np.diff(pts, axis=0).T), 0.0]
    step[np.cumsum(sizes) - 1] = 0.0                  # no step across run boundaries
    return np.add.reduceat(step, np.r_[0, np.cumsum(sizes)[:-1]])


def _prune_and_pair(coords, centres, edges, spur_px, max_turn_deg, loops_first=False):
    """centerline_fusion's junction logic: 2-pass spur pruning, then pair the
    most-opposite ends at every junction cluster (turn < max_turn_deg).
    With loops_first, cycles in the graph are closed before that: a run that
    leaves and re-enters one junction, and two runs that join the same two
    junctions (a lens, a window between two crossings), become closed loops
    instead of being split by a stroke running straight through."""
    polys = [coords[e[0]] for e in edges]
    length = _run_lengths(coords, [e[0] for e in edges]).tolist()
    alive = [i for i, e in enumerate(edges)
             if not (e[1] == e[2] and length[i] < max(spur_px, 3))]  # junction knots
    for _ in range(2):
        deg = {}
        for i in alive:
            for c in edges[i][1:]:
                if c >= 0:
                    deg[c] = deg.get(c, 0) + 1
        keep = []
        for i in alive:
            a, b = edges[i][1], edges[i][2]
            da, db = deg.get(a, 0) if a >= 0 else 1, deg.get(b, 0) if b >= 0 else 1
            # a spur: one free end, the other on a real junction (keeps short L arms)
            spur = (da == 1 and db >= 3) or (db == 1 and da >= 3)
            if spur and length[i] < spur_px:
                continue
            keep.append(i)
        alive = keep
    segs = [polys[i] for i in alive]
    ends = {}
    for j, i in enumerate(alive):
        for side, c in ((0, edges[i][1]), (1, edges[i][2])):
            if c >= 0:
                ends.setdefault(c, []).append((j, side))
    cos_lim = -np.cos(np.radians(max_turn_deg))
    link, cands = {}, []
    if loops_first:
        _close_cycles(segs, [edges[i] for i in alive], link)
    for lst in ends.values():
        if len(lst) < 2:
            continue
        dirs = [_end_dir(segs[j], s) for j, s in lst]
        for a in range(len(lst)):
            for b in range(a + 1, len(lst)):
                d = float(np.dot(dirs[a], dirs[b]))
                if len(lst) == 2 or d < cos_lim:  # degree-2 clusters are just corners
                    cands.append((d, lst[a], lst[b]))
    _pair(cands, link)
    # unpaired ends stop at the cluster border; extend them to the cluster centre
    # so a T-junction stem actually touches the bar
    for c, lst in ends.items():
        if len(lst) < 2:
            continue
        for j, side in lst:
            if (j, side) in link:
                continue
            q = centres[c]
            p = segs[j]
            if np.linalg.norm(q - (p[0] if side == 0 else p[-1])) > 0.5:
                segs[j] = np.vstack([q, p]) if side == 0 else np.vstack([p, q])
    return _assemble(segs, link)


def _gap_support(gap_map, p, q):
    """Mean of gap_map on the straight segment p -> q (end points excluded)."""
    n = max(2, int(math.ceil(math.hypot(q[0] - p[0], q[1] - p[1]))))
    t = np.linspace(0.0, 1.0, n + 1)[1:-1, None]
    if len(t) == 0:
        return float("inf")
    xy = np.round(p + t * (q - p)).astype(int)
    h, w = gap_map.shape
    return float(np.mean(gap_map[xy[:, 1].clip(0, h - 1), xy[:, 0].clip(0, w - 1)]))


def _close_cycles(segs, edges, link):
    """Link the ends of graph cycles of one or two runs (see _prune_and_pair);
    shortest cycles first, every end used once."""
    cyc = []
    by_pair = {}
    for j, e in enumerate(edges):
        a, b = e[1], e[2]
        if a < 0 or b < 0:
            continue
        if a == b:
            cyc.append((polyline_length(segs[j]), [((j, 0), (j, 1))]))
        else:
            by_pair.setdefault((min(a, b), max(a, b)), []).append(j)
    for (a, _), runs in by_pair.items():
        if len(runs) != 2:
            continue
        j, k = runs
        # the end of run j at junction a meets the end of run k at junction a
        sj = 0 if edges[j][1] == a else 1
        sk = 0 if edges[k][1] == a else 1
        cyc.append((polyline_length(segs[j]) + polyline_length(segs[k]),
                    [((j, sj), (k, sk)), ((j, 1 - sj), (k, 1 - sk))]))
    for _, pairs in sorted(cyc, key=lambda c: c[0]):
        if any(p in link or q in link for p, q in pairs):
            continue
        for p, q in pairs:
            link[p] = q
            link[q] = p


def _bridge(polys, bridge_px, bridge_angle_deg, join_any_px, gap_map=None, gap_min=0.0):
    """centerline_fusion's KD-tree gap bridging: join open ends that point at
    each other (aligned) within bridge_px, or any two ends within join_any_px.
    With a gap_map, an aligned bridge longer than join_any_px also needs the
    map's mean along the gap to reach gap_min (evidence that the stroke really
    continues: a dashed road line is not joined into one line)."""
    opened = [p for p in polys if not is_closed(p)]
    closed = [p for p in polys if is_closed(p)]
    if len(opened) == 0:
        return polys
    pts = np.array([p[k] for p in opened for k in (0, -1)])
    dirs = np.array([_end_dir(p, s) for p in opened for s in (0, 1)])
    lengths = np.array([polyline_length(p) for p in opened])
    pairs = cKDTree(pts).query_pairs(max(bridge_px, join_any_px), output_type="ndarray")
    if len(pairs) == 0:
        return polys
    a, b = pairs[:, 0], pairs[:, 1]
    v = pts[b] - pts[a]
    d = np.hypot(v[:, 0], v[:, 1])
    u = v / np.maximum(d, 1e-9)[:, None]
    cos_a = np.cos(np.radians(bridge_angle_deg))
    aligned = ((np.sum(dirs[a] * u, 1) >= cos_a) & (np.sum(dirs[b] * -u, 1) >= cos_a)
               & (np.sum(dirs[a] * -dirs[b], 1) >= cos_a) & (d <= bridge_px))
    if gap_map is not None:
        far = np.flatnonzero(aligned & (d > join_any_px))
        aligned[far] = [_gap_support(gap_map, pts[a[k]], pts[b[k]]) >= gap_min for k in far.tolist()]
    ok = aligned | (d <= join_any_px)
    # a stroke may close on itself only when it is long compared with the gap
    same = a // 2 == b // 2
    ok &= ~same | (lengths[a // 2] >= 3 * np.maximum(bridge_px, d))
    cands = [(dd, (int(i) // 2, int(i) % 2), (int(j) // 2, int(j) % 2))
             for dd, i, j in zip(d[ok].tolist(), a[ok], b[ok])]
    link = {}
    _pair(cands, link)
    return _assemble(opened, link) + closed


def trace_skeleton(skeleton, *, spur_px=SPUR_PX, pair_max_turn_deg=PAIR_MAX_TURN_DEG,
                   bridge_px=BRIDGE_PX, bridge_angle_deg=BRIDGE_ANGLE_DEG, join_any_px=JOIN_ANY_PX,
                   gap_map=None, gap_min=0.0, loops_first=False):
    """1-px skeleton (bool) -> list of (N, 2) x, y float polylines.

    Strokes run straight through junctions, short spurs are pruned, node-free
    cycles become closed loops and small gaps between stroke ends are bridged
    (aligned gaps longer than join_any_px only where gap_map, if given, averages
    gap_min along the gap). With loops_first, small graph cycles are closed
    before strokes are paired through junctions. No pixel run is emitted twice.
    """
    coords, centres, edges, loops = _graph(skeleton)
    polys = _prune_and_pair(coords, centres, edges, spur_px, pair_max_turn_deg, loops_first)
    polys += [coords[run] for run in loops]
    return _bridge(polys, bridge_px, bridge_angle_deg, join_any_px, gap_map, gap_min)

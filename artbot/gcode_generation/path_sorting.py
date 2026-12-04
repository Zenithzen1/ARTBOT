"""Pen-up travel minimisation: greedy nearest endpoint, then 2-opt with path reversal."""

import numpy as np

DEFAULT_LAYER_ORDER = {"geometry": 10, "detail": 20, "text": 30, "logo": 30}


def _greedy(paths, start):
    """Nearest-neighbour ordering; each path may be drawn in either direction."""
    starts = np.array([path.points[0] for path in paths])
    ends = np.array([path.points[-1] for path in paths])
    remaining = np.ones(len(paths), bool)
    current = np.asarray(start, float)
    ordered = []
    for _ in range(len(paths)):
        to_start = np.linalg.norm(starts - current, axis=1)
        to_end = np.linalg.norm(ends - current, axis=1)
        to_start[~remaining] = np.inf
        to_end[~remaining] = np.inf
        best_start, best_end = int(np.argmin(to_start)), int(np.argmin(to_end))
        if to_end[best_end] < to_start[best_start]:
            index, path = best_end, paths[best_end].copy(paths[best_end].points[::-1].copy())
        else:
            index, path = best_start, paths[best_start]
        remaining[index] = False
        ordered.append(path)
        current = path.points[-1]
    return ordered


def _two_opt(paths, start, passes, window):
    """Reverse runs of paths (flipping each) whenever that shortens travel.

    Reversing the run i+1..j replaces the hops e_i -> s_{i+1} and e_j -> s_{j+1}
    with e_i -> e_j and s_{i+1} -> s_{j+1}.
    """
    n = len(paths)
    if n < 3:
        return paths
    starts = np.array([path.points[0] for path in paths])
    ends = np.array([path.points[-1] for path in paths])
    for _ in range(passes):
        improved = False
        for i in range(-1, n - 2):
            e_i = np.asarray(start, float) if i < 0 else ends[i]
            last = min(n - 1, i + 1 + window)
            j = np.arange(i + 1, last + 1)
            next_starts = np.vstack([starts[1:], starts[-1:]])  # s_{j+1}; unused for j = n-1
            old = np.linalg.norm(e_i - starts[i + 1]) + np.where(
                j < n - 1, np.linalg.norm(ends[j] - next_starts[j], axis=1), 0.0)
            new = np.linalg.norm(ends[j] - e_i, axis=1) + np.where(
                j < n - 1, np.linalg.norm(starts[i + 1] - next_starts[j], axis=1), 0.0)
            gain = old - new
            best = int(np.argmax(gain))
            if gain[best] > 1e-6:
                k = int(j[best])
                run = [path.copy(path.points[::-1].copy()) for path in reversed(paths[i + 1:k + 1])]
                paths[i + 1:k + 1] = run
                starts[i + 1:k + 1], ends[i + 1:k + 1] = ends[i + 1:k + 1][::-1].copy(), starts[i + 1:k + 1][::-1].copy()
                improved = True
        if not improved:
            break
    return paths


def sort_paths(paths, preserve_layers=True, two_opt_passes=2, window=400, layer_order=None):
    """Order paths to minimise pen-up travel.

    With preserve_layers, layers are drawn in layer_order (lowest first) and
    paths are only reordered within their layer.
    """
    paths = [path for path in paths if len(path.points) >= 2]
    if not paths:
        return []
    order = layer_order or DEFAULT_LAYER_ORDER
    groups = [paths]
    if preserve_layers:
        keys = sorted({order.get(path.layer.split("_")[0], 50) for path in paths})
        groups = [[path for path in paths if order.get(path.layer.split("_")[0], 50) == key] for key in keys]
    ordered = []
    current = np.zeros(2)
    for group in groups:
        group = _two_opt(_greedy(group, current), current, two_opt_passes, window)
        ordered.extend(group)
        current = ordered[-1].points[-1]
    return ordered

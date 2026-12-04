#!/usr/bin/env python3
"""Run the pipeline over an evaluation set and save marker-width renders + metrics.

Every change to the extraction is judged on the same images, by eye (the
renders and contact sheets) and by numbers (metrics.csv / metrics.json).

Examples:
    # current settings on the bundled samples and the eval set
    python scripts/evaluate.py -o eval_runs/current

    # the same with overrides (dotted config keys, YAML values)
    python scripts/evaluate.py -o eval_runs/kernel_2mm \
        --set processing.marker_mm=2.0 --set processing.ridge_detector=kernel

    # side-by-side sheets of two finished runs: source | run A | run B
    python scripts/evaluate.py --compare eval_runs/kernel_2mm eval_runs/current -o eval_runs/compare
"""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from artbot.image_processing.loading import load_image  # noqa: E402
from artbot.pipeline import process_image  # noqa: E402
from artbot.utils.config_loader import load_config  # noqa: E402

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
RENDER_PX_PER_MM = 1.0        # full render: 1 px per board mm (a 1 mm marker is one pixel wide)
TILE_H = 420                  # contact-sheet tile height (px)
COLUMNS = (
    "image", "mode", "method", "strokes", "ink_m", "travel_m", "est_minutes", "mean_stroke_mm",
    "coverage_efficiency", "short_paths", "dropped_budget", "dropped_time", "seconds",
)


def default_images():
    """The four bundled samples, then samples/eval/*."""
    found = []
    for folder in (ROOT / "samples", ROOT / "samples" / "eval"):
        if folder.is_dir():
            found += sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    return found


def collect(items):
    paths = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            paths += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_SUFFIXES)
        elif p.is_file():
            paths.append(p)
        else:
            raise SystemExit(f"Error: not found: {item}")
    return paths


def apply_overrides(config, pairs):
    """--set a.b.c=value (value parsed as YAML) into the nested config dict."""
    for pair in pairs:
        key, _, raw = pair.partition("=")
        if not _:
            raise SystemExit(f"Error: --set needs key=value, got {pair!r}")
        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return config


def render_board(paths, config, px_per_mm=RENDER_PX_PER_MM):
    """Strokes at true marker width on a white board (uint8 grey)."""
    machine = config["machine"]
    w = int(round(float(machine["work_area_width_mm"]) * px_per_mm))
    h = int(round(float(machine["work_area_height_mm"]) * px_per_mm))
    canvas = np.full((h, w), 255, np.uint8)
    marker = float(config["processing"].get("marker_mm", 2.0))
    thick = max(1, int(round(marker * px_per_mm)))
    shift = 4                                           # sub-pixel drawing
    for path in paths:
        pts = np.round(path.points * px_per_mm * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, 0, thick, cv2.LINE_AA, shift)
    return canvas


def _one(job):
    image, out, config = job
    started = time.perf_counter()
    bgr = load_image(image)
    result = process_image(image, config, bgr)
    d = result.diagnostics
    board = render_board(result.paths, config)
    stem = Path(image).stem
    cv2.imencode(".png", board)[1].tofile(str(out / f"{stem}.png"))
    small = cv2.resize(bgr, (max(1, int(bgr.shape[1] * 900 / max(bgr.shape[:2]))),
                             max(1, int(bgr.shape[0] * 900 / max(bgr.shape[:2])))), interpolation=cv2.INTER_AREA)
    cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(out / f"{stem}_source.jpg"))
    c = d["counts"]
    row = {
        "image": Path(image).name, "mode": d["mode"], "method": d.get("photo_method") or "",
        "strokes": c["final"], "ink_m": d["ink_m"], "travel_m": d["travel_m"], "est_minutes": d["est_minutes"],
        "mean_stroke_mm": d["mean_stroke_mm"], "coverage_efficiency": d["coverage_efficiency"],
        "short_paths": d["short_paths"],
        "dropped_budget": c["after_dedupe"] - c["after_budget"],
        "dropped_time": d["time_cap"]["dropped"], "seconds": round(time.perf_counter() - started, 1),
    }
    (out / f"{stem}_diagnostics.json").write_text(json.dumps(d, indent=2), encoding="utf-8")
    return row


def _fit(img, h):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.resize(img, (max(1, int(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA)


def _label(img, text):
    out = img.copy()
    cv2.putText(out, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(out, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 160), 1, cv2.LINE_AA)
    return out


def _read(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def side_by_side(panels, h=TILE_H, gap=10):
    tiles = [_label(_fit(img, h), text) for img, text in panels]
    sep = np.full((h, gap, 3), 200, np.uint8)
    row = [tiles[0]]
    for t in tiles[1:]:
        row += [sep, t]
    return np.hstack(row)


def run(images, out, config, label, jobs):
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"label": label, "config": config}, indent=2), encoding="utf-8")
    work = [(img, out, config) for img in images]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(_one, work))
    else:
        rows = [_one(w) for w in work]
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (out / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for row in rows:
        sheet = side_by_side([(_read(out / f"{Path(row['image']).stem}_source.jpg"), row["image"]),
                              (_read(out / f"{Path(row['image']).stem}.png"),
                               f"{label}: {row['strokes']} strokes, {row['ink_m']} m, {row['est_minutes']} min")])
        cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(
            str(out / f"{Path(row['image']).stem}_sheet.jpg"))
    for row in rows:
        print(f"{row['image']:34s} {row['mode']:7s} {row['strokes']:5d} strokes {row['ink_m']:7.2f} m "
              f"{row['est_minutes']:6.1f} min  mean {row['mean_stroke_mm']:6.1f} mm  cov {row['coverage_efficiency']}"
              f"  {row['seconds']} s")


def compare(dir_a, dir_b, out):
    """source | A | B sheets for every image both runs contain."""
    out.mkdir(parents=True, exist_ok=True)
    label_a = json.loads((dir_a / "config.json").read_text(encoding="utf-8"))["label"]
    label_b = json.loads((dir_b / "config.json").read_text(encoding="utf-8"))["label"]
    rows_a = {r["image"]: r for r in json.loads((dir_a / "metrics.json").read_text(encoding="utf-8"))}
    rows_b = {r["image"]: r for r in json.loads((dir_b / "metrics.json").read_text(encoding="utf-8"))}
    for name in [n for n in rows_a if n in rows_b]:
        stem = Path(name).stem
        a, b = rows_a[name], rows_b[name]
        sheet = side_by_side([
            (_read(dir_a / f"{stem}_source.jpg"), name),
            (_read(dir_a / f"{stem}.png"), f"{label_a}: {a['strokes']} strokes, {a['ink_m']} m, {a['est_minutes']} min"),
            (_read(dir_b / f"{stem}.png"), f"{label_b}: {b['strokes']} strokes, {b['ink_m']} m, {b['est_minutes']} min"),
        ])
        cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(out / f"{stem}_compare.jpg"))
        print(f"{name:34s} A {a['strokes']:5d} / {a['ink_m']:6.2f} m   B {b['strokes']:5d} / {b['ink_m']:6.2f} m")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the ArtBot pipeline on a set of images")
    parser.add_argument("images", nargs="*", help="Images or folders (default: samples/ and samples/eval/)")
    parser.add_argument("-o", "--output-dir", required=True)
    parser.add_argument("--config", default=None, help="Machine YAML path")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="Config override, e.g. processing.marker_mm=1.0 (repeatable)")
    parser.add_argument("--label", default=None, help="Name shown on the renders")
    parser.add_argument("--jobs", type=int, default=1, help="Images converted in parallel")
    parser.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"), default=None,
                        help="Build source | A | B sheets from two finished runs instead of converting")
    args = parser.parse_args()

    out = Path(args.output_dir)
    if args.compare:
        compare(Path(args.compare[0]), Path(args.compare[1]), out)
        return
    try:
        config = apply_overrides(load_config(args.config), args.set)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Error: {error}")
    images = collect(args.images) if args.images else default_images()
    run(images, out, config, args.label or out.name, max(1, args.jobs))


if __name__ == "__main__":
    main()

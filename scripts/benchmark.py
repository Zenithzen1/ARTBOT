#!/usr/bin/env python3
"""Score the pipeline against ideal drawings, genre by genre.

Synthetic scenes (scripts/bench_scenes.py) have a known ideal drawing: the
plot is scored on how much of it it draws and how little else.
Real photos (samples/eval/ and samples/) have no exact ideal; they are scored
on tone only, i.e. how the plot reads from a distance compared with the photo.

Scores, all on the board at 1 px = 1 mm:
  line_recall     share of the ideal lines with plotted outline ink within TOL_MM
  line_precision  share of the plotted outline ink within TOL_MM of an ideal line
  line_f1         their harmonic mean
  tone_corr       correlation of plot and image darkness, both blurred by VIEW_SIGMA_MM
                  (the plot seen from a few metres), over the drawing's area
  minutes         the plot-time estimate (must stay within processing.max_minutes)
  score           the summary per image: mean of line_f1 and tone_corr where both
                  exist (synthetic), tone_corr alone for photos

Examples:
    python scripts/benchmark.py -o ../reports/bench/base
    python scripts/benchmark.py -o ../reports/bench/notone --set processing.tone=off
    python scripts/benchmark.py --compare ../reports/bench/notone ../reports/bench/base
    python scripts/benchmark.py -o ../reports/bench/quick --only synthetic --names logo_flat lineart_house
    python scripts/benchmark.py -o ../reports/heldout/now --only photos --photos ../reports/heldout/images
"""

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_scenes  # noqa: E402
from evaluate import IMAGE_SUFFIXES, apply_overrides, render_board, side_by_side  # noqa: E402

from artbot.gcode_generation.clipping import scale_paths  # noqa: E402
from artbot.gcode_generation.generator import generate_gcode  # noqa: E402
from artbot.image_processing.loading import load_image  # noqa: E402
from artbot.model import VectorPath  # noqa: E402
from artbot.pipeline import process_image  # noqa: E402
from artbot.utils.config_loader import load_config  # noqa: E402

TOL_MM = 3.0                 # a plotted line this close to an ideal line draws it (3 marker widths)
VIEW_SIGMA_MM = 6.0          # blur that stands for viewing distance (hatching at <= 8 mm merges into grey)
COLUMNS = ("image", "genre", "mode", "line_recall", "line_precision", "line_f1", "tone_corr", "score",
           "minutes", "ink_m", "tone_ink_m", "strokes", "seconds")


def photo_genre(stem):
    return stem.split("_")[0] if "_" in stem else "photo"


def _board_transform(diag, config):
    """Map image px (whole image) to board mm as the pipeline did."""
    c = diag["crop"]

    def to_board(points):
        p = VectorPath(np.asarray(points, float) - [c["x0"], c["y0"]], "x")
        return scale_paths([p], c["width"], c["height"], config)[0].points
    return to_board


def _image_on_board(bgr, diag, config):
    """The (cropped) source placed on the board as the plot is: (grey 0..1 darkness, drawing-area mask)."""
    m = config["machine"]
    bw, bh = int(m["work_area_width_mm"]), int(m["work_area_height_mm"])
    c = diag["crop"]
    crop = bgr[c["y0"]:c["y0"] + c["height"], c["x0"]:c["x0"] + c["width"]]
    corners = _board_transform(diag, config)(
        np.array([[c["x0"], c["y0"]], [c["x0"] + c["width"], c["y0"] + c["height"]]], float))
    (x0, y0), (x1, y1) = np.round(corners).astype(int)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(bw, x1), min(bh, y1)
    lab = cv2.cvtColor(cv2.resize(crop, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255,
                       cv2.COLOR_BGR2Lab)
    dark = np.zeros((bh, bw), np.float32)
    dark[y0:y1, x0:x1] = 1 - lab[:, :, 0] / 100
    area = np.zeros((bh, bw), bool)
    area[y0:y1, x0:x1] = True
    return dark, area


def tone_corr(board_render, src_dark, area):
    plot = cv2.GaussianBlur(1 - board_render.astype(np.float32) / 255, (0, 0), VIEW_SIGMA_MM)
    src = cv2.GaussianBlur(src_dark, (0, 0), VIEW_SIGMA_MM)
    a, b = plot[area], src[area]
    if a.std() < 1e-6 or b.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def line_scores(paths, ideal_mask_board):
    """(recall, precision) of the outline strokes (not tone) against the ideal lines."""
    h, w = ideal_mask_board.shape
    drawn = np.zeros((h, w), np.uint8)
    for p in paths:
        if p.layer == "tone":
            continue
        cv2.polylines(drawn, [np.round(p.points * 16).astype(np.int32).reshape(-1, 1, 2)], False, 1, 1,
                      cv2.LINE_8, 4)
    if not ideal_mask_board.any():
        return None, None
    if not drawn.any():
        return 0.0, 0.0
    dt_drawn = cv2.distanceTransform((drawn == 0).astype(np.uint8), cv2.DIST_L2, 5)
    dt_ideal = cv2.distanceTransform((~ideal_mask_board).astype(np.uint8), cv2.DIST_L2, 5)
    recall = float(np.mean(dt_drawn[ideal_mask_board] <= TOL_MM))
    precision = float(np.mean(dt_ideal[drawn > 0] <= TOL_MM))
    return recall, precision


def _ideal_on_board(scene, diag, config):
    m = config["machine"]
    bw, bh = int(m["work_area_width_mm"]), int(m["work_area_height_mm"])
    ys, xs = np.nonzero(scene.ideal_mask)
    pts = _board_transform(diag, config)(np.c_[xs, ys].astype(float) + 0.5)
    mask = np.zeros((bh, bw), bool)
    q = np.round(pts).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < bw) & (q[:, 1] >= 0) & (q[:, 1] < bh)
    mask[q[ok, 1], q[ok, 0]] = True
    # a scaled-up ideal leaves gaps between samples: close them along the lines
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0


def _job(job):
    kind, name, out, config = job
    started = time.perf_counter()
    if kind == "synthetic":
        scene = bench_scenes.make(name)
        bgr, genre = scene.image, scene.genre
        cv2.imencode(".png", bgr)[1].tofile(str(out / f"{name}_source.png"))
    else:
        bgr, genre, scene = load_image(name), photo_genre(Path(name).stem), None
        name = Path(name).stem
    result = process_image(f"{name}.png", config, bgr)
    d = result.diagnostics
    board = render_board(result.paths, config)
    src_dark, area = _image_on_board(bgr, d, config)
    row = {"image": name, "genre": genre, "mode": d["mode"], "minutes": d["est_minutes"], "ink_m": d["ink_m"],
           "tone_ink_m": d.get("tone", {}).get("ink_m", 0.0), "strokes": d["counts"]["final"],
           "tone_corr": round(tone_corr(board, src_dark, area), 3)}
    panels = [(bgr, name)]
    if scene is not None:
        ideal = _ideal_on_board(scene, d, config)
        r, p = line_scores(result.paths, ideal)
        f1 = 0.0 if not (r or p) else 2 * r * p / (r + p)
        row.update(line_recall=round(r, 3), line_precision=round(p, 3), line_f1=round(f1, 3),
                   score=round(0.5 * (f1 + max(row["tone_corr"], 0.0)), 3))
        ideal_paths = [VectorPath(_board_transform(d, config)(q), "ideal") for q in scene.ideal_lines if len(q) >= 2]
        (out / f"{name}_ideal.gcode").write_text(generate_gcode(ideal_paths, config, f"{name} (ideal)", "ideal"),
                                                 encoding="utf-8")
        ideal_img = np.full(ideal.shape, 255, np.uint8)
        ideal_img[cv2.dilate(ideal.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = 0
        panels.append((ideal_img, "ideal lines"))
    else:
        row.update(line_recall="", line_precision="", line_f1="", score=row["tone_corr"])
    panels.append((board, f"plot: {row['minutes']} min, {row['ink_m']} m, F1 {row['line_f1']}, "
                          f"tone {row['tone_corr']}"))
    cv2.imencode(".jpg", side_by_side(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(out / f"{name}_sheet.jpg"))
    (out / f"{name}_diagnostics.json").write_text(json.dumps(d, indent=2), encoding="utf-8")
    row["seconds"] = round(time.perf_counter() - started, 1)
    return row


def summarise(rows):
    """Mean score per genre and overall."""
    by = defaultdict(list)
    for r in rows:
        by[r["genre"]].append(r)
    out = {}
    for genre, rs in sorted(by.items()):
        def mean(key):
            v = [r[key] for r in rs if r[key] != ""]
            return round(float(np.mean(v)), 3) if v else ""
        out[genre] = {"n": len(rs), "line_f1": mean("line_f1"), "tone_corr": mean("tone_corr"), "score": mean("score")}
    out["ALL"] = {"n": len(rows), "line_f1": round(float(np.mean([r["line_f1"] for r in rows if r["line_f1"] != ""]
                                                                 or [0])), 3),
                  "tone_corr": round(float(np.mean([r["tone_corr"] for r in rows])), 3),
                  "score": round(float(np.mean([r["score"] for r in rows])), 3)}
    return out


def run(jobs, out, config, workers):
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    work = [(k, n, out, config) for k, n in jobs]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_job, work))
    else:
        rows = [_job(w) for w in work]
    with (out / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise(rows)
    (out / "scores.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=2), encoding="utf-8")
    for r in rows:
        print(f"{r['image']:34s} {r['genre']:12s} {r['mode']:7s} F1 {str(r['line_f1']):6s} "
              f"(R {str(r['line_recall']):5s} P {str(r['line_precision']):5s}) tone {r['tone_corr']:6.3f} "
              f"score {r['score']:.3f}  {r['minutes']:5.1f} min  {r['seconds']} s")
    print_summary(summary)


def print_summary(summary, other=None):
    for genre, s in summary.items():
        line = f"  {genre:14s} n={s['n']:2d}  F1 {str(s['line_f1']):6s} tone {str(s['tone_corr']):6s} score {s['score']}"
        if other and genre in other and other[genre]["score"] != "" and s["score"] != "":
            line += f"   (was {other[genre]['score']}, {s['score'] - other[genre]['score']:+.3f})"
        print(line)


def compare(dir_a, dir_b):
    a = json.loads((dir_a / "scores.json").read_text(encoding="utf-8"))
    b = json.loads((dir_b / "scores.json").read_text(encoding="utf-8"))
    rows_a = {r["image"]: r for r in a["rows"]}
    print(f"{'image':34s} {'A score':>8s} {'B score':>8s}   delta   (A = {dir_a.name}, B = {dir_b.name})")
    for r in b["rows"]:
        if r["image"] in rows_a:
            ra = rows_a[r["image"]]
            print(f"{r['image']:34s} {ra['score']:8.3f} {r['score']:8.3f}  {r['score'] - ra['score']:+.3f}"
                  f"   F1 {ra['line_f1']} -> {r['line_f1']}  tone {ra['tone_corr']} -> {r['tone_corr']}")
    print("summary B (vs A):")
    print_summary(b["summary"], a["summary"])


def main():
    parser = argparse.ArgumentParser(description="Score the pipeline against ideal drawings")
    parser.add_argument("-o", "--output-dir")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--only", choices=("synthetic", "photos"), default=None)
    parser.add_argument("--names", nargs="*", default=None, help="synthetic scene names / photo stems to run")
    parser.add_argument("--photos", nargs="*", default=None, metavar="DIR",
                        help="score the images in these folders instead of samples/ and samples/eval/")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"))
    args = parser.parse_args()
    if args.compare:
        compare(Path(args.compare[0]), Path(args.compare[1]))
        return
    if not args.output_dir:
        raise SystemExit("Error: -o is required")
    config = apply_overrides(load_config(), args.set)
    jobs = []
    if args.only != "photos":
        jobs += [("synthetic", n) for n in bench_scenes.all_names() if not args.names or n in args.names]
    if args.only != "synthetic":
        folders = [Path(f) for f in args.photos] if args.photos else [ROOT / "samples", ROOT / "samples" / "eval"]
        for folder in folders:
            jobs += [("photo", str(p)) for p in sorted(folder.iterdir())
                     if p.suffix.lower() in IMAGE_SUFFIXES and (not args.names or p.stem in args.names)]
    run(jobs, Path(args.output_dir), config, max(1, args.jobs))


if __name__ == "__main__":
    main()

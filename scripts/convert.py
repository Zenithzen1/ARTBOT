#!/usr/bin/env python3
"""Convert an image into validated ArtBot G-code, a report and a preview.

Examples:
    python scripts/convert.py samples/campus_entrance.png -o output/entrance
    python scripts/convert.py logo.png --mode graphic --budget-m 40
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from artbot.pipeline import MAX_MINUTES, build_outputs  # noqa: E402
from artbot.utils.config_loader import load_config  # noqa: E402

MIN_COVERAGE_EFFICIENCY = 0.95   # below this, strokes noticeably run on top of each other


def gate_warnings(d, max_minutes):
    """One line per failed quality gate in a conversion's diagnostics."""
    if d.get("counts", {}).get("final", 1) == 0:
        return ["nothing to draw: every stroke was filtered out (raise --budget-m or check the image)"]
    warnings = []
    if d["est_minutes"] > max_minutes:
        warnings.append(f"estimated plot time {d['est_minutes']} min exceeds max_minutes {max_minutes:g}")
    if d["coverage_efficiency"] < MIN_COVERAGE_EFFICIENCY:
        warnings.append(f"coverage efficiency {d['coverage_efficiency']} is below {MIN_COVERAGE_EFFICIENCY} "
                        "(strokes overlap; try a larger --marker-mm)")
    if d["short_paths"] > 0:
        warnings.append(f"{d['short_paths']} strokes are shorter than {d['short_path_mm']:g} mm "
                        "and will plot as dots")
    return warnings


def main():
    parser = argparse.ArgumentParser(description="Convert an image into validated ArtBot G-code")
    parser.add_argument("image", help="Input image path")
    parser.add_argument("-o", "--output-dir", default="output", help="Output directory")
    parser.add_argument("--config", default=None, help="Machine YAML path")
    parser.add_argument("--mode", choices=["auto", "photo", "graphic"], default=None,
                        help="Force the photo or graphic branch (default: processing.mode)")
    parser.add_argument("--photo-method", choices=["ridges", "structure"], default=None,
                        help="Photo engine (default: processing.photo_method)")
    parser.add_argument("--budget-m", type=float, default=None,
                        help="Ink budget in metres for the detected mode "
                             "(default: processing.graphic_ink_budget_m / photo_ink_budget_m)")
    parser.add_argument("--marker-mm", type=float, default=None, help="Marker line width in mm")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Error: {error}")
    proc = config["processing"]
    for key, value in (("mode", args.mode), ("photo_method", args.photo_method),
                       ("graphic_ink_budget_m", args.budget_m), ("photo_ink_budget_m", args.budget_m),
                       ("marker_mm", args.marker_mm)):
        if value is not None:
            proc[key] = value

    if not Path(args.image).is_file():
        raise SystemExit(f"Error: image not found: {args.image}")
    try:
        result, outputs = build_outputs(args.image, args.output_dir, config)
    except ValueError as error:  # undecodable image, unknown mode
        raise SystemExit(f"Error: {error}")
    d = result.diagnostics
    mode = d["mode"] + (f" ({d['photo_method']})" if d["photo_method"] else "")
    cls = d["classifier"]
    print(f"Mode:     {mode}, {d['mode_source']}; palette_fit {cls['palette_fit']}, "
          f"border_spread {cls['border_spread']}")
    crop = d["crop"]
    if crop["applied"]:
        print(f"Crop:     frame removed -> {crop['width']}x{crop['height']} px at ({crop['x0']}, {crop['y0']})")
    else:
        print(f"Crop:     none ({crop['width']}x{crop['height']} px)")
    c = d["counts"]
    print(f"Paths:    {c['final']} (extracted {c['extracted']}, after edge filter {c['after_edge_filter']}, "
          f"dedupe {c['after_dedupe']}, budget {c['after_budget']})")
    print(f"Ink:      {d['ink_m']} m drawn, {d['travel_m']} m travel, mean stroke {d['mean_stroke_mm']} mm")
    cap = d["time_cap"]
    capped = f" (time cap dropped {cap['dropped']} strokes from ~{cap['minutes_before']} min)" if cap["applied"] else ""
    print(f"Time:     ~{d['est_minutes']} min plot{capped}; converted in {d['seconds']['total']} s")
    print(f"Quality:  coverage efficiency {d['coverage_efficiency']}, "
          f"{d['short_paths']} strokes under {d['short_path_mm']:g} mm")
    if d.get("polarity_share"):
        print("Polarity: " + ", ".join(f"{k} {v:.0%}" for k, v in d["polarity_share"].items()))
    for name, path in outputs.items():
        print(f"{name.capitalize() + ':':9s} {path}")
    for warning in gate_warnings(d, float(proc.get("max_minutes", MAX_MINUTES))):
        print(f"WARNING:  {warning}")


if __name__ == "__main__":
    main()

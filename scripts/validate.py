#!/usr/bin/env python3
"""Validate an existing G-code file before hardware use."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from artbot.gcode_generation.validator import validate_gcode
from artbot.utils.config_loader import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gcode")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        text = Path(args.gcode).read_text(encoding="utf-8")
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Error: {error}")
    errors = validate_gcode(text, config)
    if errors:
        print("INVALID")
        print("\n".join(errors))
        raise SystemExit(1)
    print(f"VALID: {args.gcode}")


if __name__ == "__main__":
    main()

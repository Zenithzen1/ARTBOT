#!/usr/bin/env python3
"""Stream a validated G-code file to the ArtBot controller.

Every line waits for the controller's "ok" before the next is sent, so the
Arduino's 64-byte serial buffer can never overflow. Any "error:" reply stops
the job with the pen lifted.

Usage:
    python scripts/send_gcode.py output/drawing.gcode --port COM5
    python scripts/send_gcode.py output/drawing.gcode --no-home   # already homed
"""

import argparse
import math
import re
import sys
import time
from pathlib import Path

import serial
import serial.tools.list_ports

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from artbot.gcode_generation.validator import validate_gcode  # noqa: E402
from artbot.utils.config_loader import load_config  # noqa: E402

_AXIS_RE = re.compile(r"([XYFP])(-?\d+(?:\.\d+)?)")
HOMING_TIMEOUT_S = 180.0


def find_port():
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        raise RuntimeError("No serial ports found; pass --port")
    for port in ports:
        text = f"{port.description} {port.manufacturer or ''}".lower()
        if any(name in text for name in ("arduino", "ch340", "usb-serial", "usb serial")):
            return port.device
    if len(ports) == 1:
        return ports[0].device
    names = ", ".join(port.device for port in ports)
    raise RuntimeError(f"Several serial ports found ({names}); pass --port")


def clean_lines(text):
    for raw in text.splitlines():
        line = raw.split(";", 1)[0].strip()
        if line:
            yield line


class Controller:
    def __init__(self, port, baud):
        self.serial = serial.Serial(port, baud, timeout=0.5)
        time.sleep(2.0)  # the Uno resets when the port opens
        self.serial.reset_input_buffer()
        self.x = 0.0
        self.y = 0.0
        self.feed = 3000.0

    def close(self):
        self.serial.close()

    def command(self, line, timeout):
        self.serial.write((line + "\n").encode("ascii"))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            reply = self.serial.readline().decode("ascii", "replace").strip()
            if not reply:
                continue
            if reply == "ok":
                return
            if reply.startswith("error:"):
                raise RuntimeError(f"controller rejected '{line}': {reply}")
        raise TimeoutError(f"no reply to '{line}' within {timeout:.0f} s")

    def timeout_for(self, line):
        """Generous upper bound on how long the controller may take for a line."""
        values = {key: float(value) for key, value in _AXIS_RE.findall(line)}
        if line.startswith(("G0", "G1")):
            x, y = values.get("X", self.x), values.get("Y", self.y)
            self.feed = values.get("F", self.feed)
            distance = math.hypot(x - self.x, y - self.y)
            self.x, self.y = x, y
            return 5.0 + 3.0 * distance / max(self.feed / 60.0, 1.0)
        if line.startswith("G4"):
            return 5.0 + values.get("P", 0.0)
        return 5.0


def _lift_pen(controller):
    """Best-effort pen up after an interrupted or failed job."""
    try:
        controller.command("M5", 10.0)
    except (RuntimeError, TimeoutError, serial.SerialException):
        print("Could not confirm pen up: check the machine before touching it")


def send(path, port, baud, home=True, config=None):
    text = Path(path).read_text(encoding="utf-8")
    errors = validate_gcode(text, config or load_config())
    if errors:
        raise SystemExit("Refusing to send an invalid file:\n" + "\n".join(errors[:10]))
    lines = list(clean_lines(text))
    port = port or find_port()
    try:
        controller = Controller(port, baud)
    except serial.SerialException as error:
        raise SystemExit(f"Error: cannot open serial port {port}: {error}")
    started = time.monotonic()
    try:
        if home:
            print("Homing...")
            controller.command("$H", HOMING_TIMEOUT_S)
        for index, line in enumerate(lines, 1):
            controller.command(line, controller.timeout_for(line))
            if index % 50 == 0 or index == len(lines):
                elapsed = time.monotonic() - started
                print(f"\r{index}/{len(lines)} lines  {100 * index / len(lines):5.1f}%  {elapsed / 60:5.1f} min", end="", flush=True)
        print(f"\nSent {path} to {port}")
    except KeyboardInterrupt:
        print("\nInterrupted: lifting pen")
        _lift_pen(controller)
        raise SystemExit(130)
    except (RuntimeError, TimeoutError, serial.SerialException) as error:
        print(f"\nStopped: {error}")
        _lift_pen(controller)
        raise SystemExit(1)
    finally:
        controller.close()


def main():
    parser = argparse.ArgumentParser(description="Stream validated G-code to the ArtBot controller")
    parser.add_argument("gcode")
    parser.add_argument("--port", help="Serial port, e.g. COM5 (auto-detected if omitted)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--config", default=None, help="Machine YAML used for validation")
    parser.add_argument("--no-home", action="store_true", help="Skip $H (machine already homed)")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if not Path(args.gcode).is_file():
            raise FileNotFoundError(f"G-code file not found: {args.gcode}")
        send(args.gcode, args.port, args.baud, home=not args.no_home, config=config)
    except (FileNotFoundError, ValueError, RuntimeError) as error:  # bad paths, no port found
        raise SystemExit(f"Error: {error}")


if __name__ == "__main__":
    main()

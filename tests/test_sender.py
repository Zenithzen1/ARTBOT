"""Sender + firmware protocol tests against a software model of ArtBot.ino."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from artbot.gcode_generation.generator import generate_gcode
from artbot.model import VectorPath
from artbot.utils.config_loader import DEFAULT_CONFIG
from fake_firmware import FakeFirmware, FakeSerial

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("send_gcode", ROOT / "scripts" / "send_gcode.py")
send_gcode = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(send_gcode)


class FakeClock:
    """Monotonic clock that advances on every read, so timeouts expire instantly."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        self.now += 0.25
        return self.now

    def sleep(self, _seconds):
        pass


@pytest.fixture
def machine(monkeypatch):
    def connect(firmware=None, silent_after=None):
        firmware = firmware or FakeFirmware()
        port = FakeSerial(firmware, silent_after)
        clock = FakeClock()
        monkeypatch.setattr(send_gcode.serial, "Serial", lambda *args, **kwargs: port)
        monkeypatch.setattr(send_gcode.time, "monotonic", clock.monotonic)
        monkeypatch.setattr(send_gcode.time, "sleep", clock.sleep)
        return firmware, port
    return connect


def _program(tmp_path, paths):
    target = tmp_path / "job.gcode"
    target.write_text(generate_gcode(paths, DEFAULT_CONFIG, "test", "test"), encoding="utf-8")
    return target


def _square(x, y, size):
    return VectorPath(np.array([[x, y], [x + size, y], [x + size, y + size], [x, y + size], [x, y]]), "outline", closed=True)


def test_generated_program_runs_on_firmware_and_draws_every_path(machine, tmp_path):
    firmware, port = machine()
    paths = [_square(100, 100, 150), _square(600, 400, 80)]
    send_gcode.send(_program(tmp_path, paths), "FAKE", 115200, config=DEFAULT_CONFIG)

    assert firmware.received[0] == "$H"
    assert not firmware.pen_down and port.closed
    drawn = np.array(firmware.pen_down_moves)
    expected = np.vstack([np.hstack([p.points[:-1], p.points[1:]]) for p in paths])
    assert np.allclose(drawn, expected)


def test_every_generated_command_is_supported_by_firmware(machine, tmp_path):
    firmware, _ = machine()
    path = VectorPath(np.array([[60.0, 60.0], [1640.0, 1040.0]]), "edge")
    program = _program(tmp_path, [path])
    send_gcode.send(program, "FAKE", 115200, config=DEFAULT_CONFIG)
    commands = list(send_gcode.clean_lines(program.read_text(encoding="utf-8")))
    assert firmware.received[1:] == [command.upper() for command in commands]


def test_controller_error_stops_job_and_lifts_pen(machine, tmp_path):
    firmware, _ = machine()
    program = tmp_path / "bad.gcode"
    # Valid for the validator (work area is 1700 wide) but the fake machine is told the limit is smaller.
    program.write_text("G21\nG90\nM5\nG0 X100 Y100\nM3\nG1 X1650 Y100\nM5\nM2\n", encoding="utf-8")
    original = FakeFirmware.execute

    def narrow_machine(self, line):
        if line.startswith("G1") and "X1650" in line:
            return "soft-limit"
        return original(self, line)

    firmware.execute = narrow_machine.__get__(firmware)
    with pytest.raises(SystemExit) as stopped:
        send_gcode.send(program, "FAKE", 115200, config=DEFAULT_CONFIG)
    assert stopped.value.code == 1
    assert firmware.received[-1] == "M5" and not firmware.pen_down
    assert "M2" not in firmware.received


def test_homing_failure_aborts_before_any_motion(machine, tmp_path):
    firmware, _ = machine(FakeFirmware(homing_works=False))
    with pytest.raises(SystemExit):
        send_gcode.send(_program(tmp_path, [_square(100, 100, 50)]), "FAKE", 115200, config=DEFAULT_CONFIG)
    assert not any(line.startswith(("G0", "G1")) for line in firmware.received)


def test_silent_controller_times_out_instead_of_flooding(machine, tmp_path):
    firmware, _ = machine(silent_after=5)
    with pytest.raises(SystemExit):
        send_gcode.send(_program(tmp_path, [_square(100, 100, 50)]), "FAKE", 115200, config=DEFAULT_CONFIG)
    # One unanswered line, then only the pen-lift attempt: no further streaming.
    assert len(firmware.received) <= 7
    assert firmware.received[-1] == "M5"


def test_invalid_file_is_refused_without_connecting(machine, tmp_path):
    firmware, _ = machine()
    program = tmp_path / "unsafe.gcode"
    program.write_text("G21\nG90\nM3\nG0 X100 Y100\nM5\nM2\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        send_gcode.send(program, "FAKE", 115200, config=DEFAULT_CONFIG)
    assert firmware.received == []


def test_firmware_rejects_motion_before_homing_and_outside_limits():
    firmware = FakeFirmware()
    assert firmware.handle("G0 X10 Y10") == ["error:not-homed"]
    assert firmware.handle("$H") == ["ok"]
    assert firmware.handle("G0 X1800 Y10") == ["error:soft-limit"]
    assert firmware.handle("G28") == ["error:unsupported"]
    assert firmware.handle("g1 x10 y10 ; lower case and comment") == ["ok"]


def test_ctrl_c_with_unresponsive_controller_exits_cleanly(machine, tmp_path, capsys):
    firmware, port = machine()
    program = _program(tmp_path, [_square(100, 100, 50)])
    real_write = port.write

    def write(data):
        if data.startswith(b"G1"):
            port.silent_after = 0          # controller stops answering...
            raise KeyboardInterrupt        # ...and the user presses Ctrl+C
        real_write(data)

    port.write = write
    with pytest.raises(SystemExit) as stopped:
        send_gcode.send(program, "FAKE", 115200, config=DEFAULT_CONFIG)
    assert stopped.value.code == 130
    assert "Could not confirm pen up" in capsys.readouterr().out


def test_cable_unplugged_mid_job_stops_with_error(machine, tmp_path):
    firmware, port = machine()
    program = _program(tmp_path, [_square(100, 100, 50)])
    real_write = port.write

    def write(data):
        if data.startswith(b"G1"):
            raise send_gcode.serial.SerialException("device disconnected")
        real_write(data)

    port.write = write
    with pytest.raises(SystemExit) as stopped:
        send_gcode.send(program, "FAKE", 115200, config=DEFAULT_CONFIG)
    assert stopped.value.code == 1

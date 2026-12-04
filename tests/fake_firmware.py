"""Python model of firmware/ArtBot/ArtBot.ino's line protocol, for tests.

Mirrors execute(): same commands, same replies ("ok" / "error:<reason>"),
same soft limits and homing requirement. Keep in sync with the sketch.
"""

STEPS_PER_MM = 80.0
MAX_X_MM = 1700.0
MAX_Y_MM = 1100.0
MAX_FEED_MM_MIN = 5000.0
MIN_FEED_MM_MIN = 120.0
HOME_BACKOFF_MM = 160 / STEPS_PER_MM


class FakeFirmware:
    def __init__(self, homing_works=True):
        self.homing_works = homing_works
        self.x = self.y = 0.0
        self.feed = 3000.0
        self.absolute = True
        self.pen_down = False
        self.homed = False
        self.received = []
        self.pen_down_moves = []  # (x0, y0, x1, y1) drawn segments

    def handle(self, raw):
        """Process one line; return the reply line(s) the sketch would print."""
        line = raw.split(";", 1)[0].strip().upper()
        if not line:
            return []
        self.received.append(line)
        if line == "?":
            return [f"<X:{self.x:.2f},Y:{self.y:.2f},PEN:{'DOWN' if self.pen_down else 'UP'},HOMED:{int(self.homed)}>"]
        error = self.execute(line)
        return [f"error:{error}"] if error else ["ok"]

    def execute(self, line):
        if line == "$":
            return None
        if line == "$H":
            self.pen_down = False
            if not self.homing_works:
                return "homing-timeout"
            self.x = self.y = HOME_BACKOFF_MM
            self.absolute = self.homed = True
            return None
        if line == "$X":
            self.homed = True
            return None
        if line.startswith("M3"):
            self.pen_down = True
            return None
        if line.startswith(("M5", "M2")):
            self.pen_down = False
            return None
        if line.startswith(("G21",)):
            return None
        if line.startswith("G90"):
            self.absolute = True
            return None
        if line.startswith("G91"):
            self.absolute = False
            return None
        if line.startswith("G4"):
            return None
        if line.startswith(("G0", "G1")):
            if not self.homed:
                return "not-homed"
            values = {token[0]: float(token[1:]) for token in line.split()[1:] if token[:1] in "XYF"}
            x = values.get("X", self.x if self.absolute else 0.0)
            y = values.get("Y", self.y if self.absolute else 0.0)
            if not self.absolute:
                x, y = x + self.x, y + self.y
            self.feed = min(max(values.get("F", self.feed), MIN_FEED_MM_MIN), MAX_FEED_MM_MIN)
            if x < 0 or y < 0 or x > MAX_X_MM or y > MAX_Y_MM:
                return "soft-limit"
            if self.pen_down:
                self.pen_down_moves.append((self.x, self.y, x, y))
            self.x, self.y = x, y
            return None
        return "unsupported"


class FakeSerial:
    """Stands in for serial.Serial, answering through a FakeFirmware."""

    def __init__(self, firmware, silent_after=None):
        self.firmware = firmware
        self.silent_after = silent_after  # stop replying after this many lines
        self.pending = []
        self.closed = False
        self.lines_seen = 0

    def write(self, data):
        for line in data.decode("ascii").splitlines():
            self.lines_seen += 1
            replies = self.firmware.handle(line)
            if self.silent_after is None or self.lines_seen <= self.silent_after:
                self.pending.extend(replies)

    def readline(self):
        if self.pending:
            return (self.pending.pop(0) + "\n").encode("ascii")
        return b""

    def reset_input_buffer(self):
        self.pending.clear()

    def close(self):
        self.closed = True

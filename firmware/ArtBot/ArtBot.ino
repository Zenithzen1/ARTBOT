// ArtBot v3 controller: Arduino Uno + CNC Shield V3 + TB6600 drivers.
//
// Line protocol (one command per line, every command answered with "ok" or "error:<reason>"):
//   G0/G1 X.. Y.. F..   move (absolute or relative), F in mm/min
//   G4 P..              dwell, P in seconds
//   G21 / G90 / G91     millimetres / absolute / relative
//   M3 / M5             pen down / pen up
//   M2                  program end (pen up)
//   $H                  home both axes (required before motion)
//   $X                  unlock without homing (bench testing only; position is assumed 0,0)
//   $                   identify
//   ?                   status report (no "ok")
//
// Corner look-ahead (JUNCTION_LOOKAHEAD 1, OFF until tested on the machine):
// a pen-down G1 is answered "ok" at once and held; when the next G1 arrives,
// its "ok" is sent first and then the held move runs and leaves the corner
// between them at the junction speed (GRBL's junction deviation, capped at
// MAX_JUNCTION_MM_S) instead of stopping, while the sender's next line
// arrives into the serial buffer. Stepping is not interrupt-driven, so the
// motors still pause for the ~1 ms it takes to parse that line: the cap keeps
// the corner speed one the motors can stop and restart from. Any other
// command, or LOOKAHEAD_FLUSH_MS without input, runs the held move to a stop.
// The protocol does not change: one "ok" per line, in order.

#include <Servo.h>

const uint8_t X_STEP = 2;
const uint8_t X_DIR = 5;
const uint8_t Y_STEP = 3;
const uint8_t Y_DIR = 6;
const uint8_t ENABLE = 8;
const uint8_t X_LIMIT = 9;
const uint8_t Y_LIMIT = 10;
const uint8_t PEN_PIN = 11;

const float STEPS_PER_MM = 80.0;
const float MAX_X_MM = 1700.0;          // work area, must match config/machine.yaml
const float MAX_Y_MM = 1100.0;
const float MAX_FEED_MM_MIN = 5000.0;
const float MIN_FEED_MM_MIN = 120.0;
const float X_ACCEL_MM_S2 = 200.0;      // carriage only
const float Y_ACCEL_MM_S2 = 100.0;      // moves the whole X-rail; lower if it skips steps
const float START_SPEED_MM_S = 8.0;     // speed every move starts and ends at (look-ahead off)
#define JUNCTION_LOOKAHEAD 0             // 1: keep speed through gentle bends - TEST ON THE MACHINE FIRST
const float JUNCTION_DEVIATION_MM = 0.05; // how far the path may round a corner (GRBL default 0.01-0.02)
const float MAX_JUNCTION_MM_S = 20.0;   // corner speed cap: raise only if the motors hold it on test
const unsigned long LOOKAHEAD_FLUSH_MS = 200; // a held move runs to a stop after this long without input
// keep JUNCTION_LOOKAHEAD / JUNCTION_DEVIATION_MM in sync with motion.junction_deviation_mm
// in config/machine.yaml (0 there = look-ahead off), which the plot-time estimate uses
const unsigned long SERIAL_BAUD = 115200;

const uint8_t PEN_UP_ANGLE = 20;
const uint8_t PEN_DOWN_ANGLE = 90;
const unsigned long PEN_SETTLE_MS = 150;

const bool X_HOME_POSITIVE = false;
const bool Y_HOME_POSITIVE = false;
const long HOME_MAX_STEPS = 160000L;    // 2 m of travel before giving up
const long HOME_BACKOFF_STEPS = 160L;   // 2 mm
const unsigned int HOME_SEEK_US = 375;  // 2000 mm/min
const unsigned int HOME_SLOW_US = 1500; // 500 mm/min
const float HOME_BACKOFF_MM = HOME_BACKOFF_STEPS / STEPS_PER_MM;

const unsigned int STEP_PULSE_US = 5;   // TB6600 needs >= 2.5 us
const unsigned int DIR_SETUP_US = 10;   // TB6600 needs >= 5 us before the first pulse

Servo pen;
long positionX = 0;                     // machine position in steps
long positionY = 0;
float feedRate = 3000.0;
bool absoluteMode = true;
bool penDown = false;
bool homed = false;

// one straight move, as planned (look-ahead holds one of these)
struct Move {
  long x, y;            // target, steps
  float feed;           // mm/min
  float pathMm;         // length
  float dirX, dirY;     // signed unit direction
  float accelMm;        // path acceleration the slower axis allows, mm/s^2
};
bool havePending = false;
Move pending;
bool haveDeferred = false;              // the held move to run once the current "ok" is sent
Move deferred;
float deferredEntry = 0, deferredExit = 0;
float pendingEntry = START_SPEED_MM_S;  // mm/s the held move starts at
unsigned long pendingSince = 0;

void setup() {
  pinMode(X_STEP, OUTPUT);
  pinMode(X_DIR, OUTPUT);
  pinMode(Y_STEP, OUTPUT);
  pinMode(Y_DIR, OUTPUT);
  pinMode(ENABLE, OUTPUT);
  pinMode(X_LIMIT, INPUT_PULLUP);
  pinMode(Y_LIMIT, INPUT_PULLUP);
  digitalWrite(ENABLE, LOW);
  pen.attach(PEN_PIN);
  setPen(false);
  Serial.begin(SERIAL_BAUD);
  Serial.println("ArtBot v3 ready");
}

void loop() {
  if (!Serial.available()) {
    if (havePending && millis() - pendingSince > LOOKAHEAD_FLUSH_MS) flushPending();
    return;
  }
  String line = Serial.readStringUntil('\n');
  int comment = line.indexOf(';');
  if (comment >= 0) line = line.substring(0, comment);
  line.trim();
  line.toUpperCase();
  if (line.length() == 0) return;

  if (line == "?") {
    Serial.print("<X:"); Serial.print(positionX / STEPS_PER_MM, 2);
    Serial.print(",Y:"); Serial.print(positionY / STEPS_PER_MM, 2);
    Serial.print(",PEN:"); Serial.print(penDown ? "DOWN" : "UP");
    Serial.print(",HOMED:"); Serial.print(homed ? "1" : "0");
    Serial.println(">");
    return;
  }

  const char *error = execute(line);
  if (error) {
    Serial.print("error:");
    Serial.println(error);
  } else {
    Serial.println("ok");
  }
  if (haveDeferred) {                   // run after the reply, so the next line arrives meanwhile
    haveDeferred = false;
    runSegment(deferred.x, deferred.y, deferred.feed, deferredEntry, deferredExit);
  }
}

// Returns NULL on success or a short error reason.
const char *execute(const String &line) {
  // only a pen-down G1 may join the held move; everything else lets it finish first
  if (!(JUNCTION_LOOKAHEAD && penDown && line.startsWith("G1"))) flushPending();
  if (line == "$") {
    Serial.println("ArtBot v3");
    return NULL;
  }
  if (line == "$H") return home() ? NULL : "homing-timeout";
  if (line == "$X") {
    homed = true;
    return NULL;
  }
  if (line.startsWith("M3")) { setPen(true); return NULL; }
  if (line.startsWith("M5") || line.startsWith("M2")) { setPen(false); return NULL; }
  if (line.startsWith("G21")) return NULL;
  if (line.startsWith("G90")) { absoluteMode = true; return NULL; }
  if (line.startsWith("G91")) { absoluteMode = false; return NULL; }
  if (line.startsWith("G4")) {
    float seconds = valueAfter(line, 'P', 0.0);
    if (seconds > 0) delay((unsigned long)(seconds * 1000.0));
    return NULL;
  }
  if (line.startsWith("G0") || line.startsWith("G1")) {
    if (!homed) return "not-homed";
    float currentX = (havePending ? pending.x : positionX) / STEPS_PER_MM;   // where the plan ends
    float currentY = (havePending ? pending.y : positionY) / STEPS_PER_MM;
    float x = valueAfter(line, 'X', absoluteMode ? currentX : 0.0);
    float y = valueAfter(line, 'Y', absoluteMode ? currentY : 0.0);
    if (!absoluteMode) { x += currentX; y += currentY; }
    feedRate = constrain(valueAfter(line, 'F', feedRate), MIN_FEED_MM_MIN, MAX_FEED_MM_MIN);
    if (x < 0 || y < 0 || x > MAX_X_MM || y > MAX_Y_MM) return "soft-limit";
    if (JUNCTION_LOOKAHEAD && penDown && line.startsWith("G1")) {
      queueMove(lround(x * STEPS_PER_MM), lround(y * STEPS_PER_MM), feedRate);
    } else {
      moveTo(lround(x * STEPS_PER_MM), lround(y * STEPS_PER_MM), feedRate);
    }
    return NULL;
  }
  return "unsupported";
}

float valueAfter(const String &line, char code, float fallback) {
  int start = line.indexOf(code);
  if (start < 0) return fallback;
  int end = start + 1;
  while (end < (int)line.length() && line[end] != ' ') end++;
  return line.substring(start + 1, end).toFloat();
}

void setPen(bool down) {
  penDown = down;
  pen.write(down ? PEN_DOWN_ANGLE : PEN_UP_ANGLE);
  delay(PEN_SETTLE_MS);
}

Move planMove(long fromX, long fromY, long toX, long toY, float feedMmMin) {
  Move m;
  m.x = toX;
  m.y = toY;
  m.feed = feedMmMin;
  float dxMm = (toX - fromX) / STEPS_PER_MM;
  float dyMm = (toY - fromY) / STEPS_PER_MM;
  m.pathMm = sqrt(dxMm * dxMm + dyMm * dyMm);
  m.dirX = m.pathMm > 0 ? dxMm / m.pathMm : 0;
  m.dirY = m.pathMm > 0 ? dyMm / m.pathMm : 0;
  float ux = fabs(m.dirX), uy = fabs(m.dirY);
  m.accelMm = min(ux > 0.001 ? X_ACCEL_MM_S2 / ux : 1e6, uy > 0.001 ? Y_ACCEL_MM_S2 / uy : 1e6);
  return m;
}

// Highest speed (mm/s) to pass the corner from a into b: GRBL's junction
// deviation, capped by both feeds, never below START_SPEED_MM_S.
float junctionSpeed(const Move &a, const Move &b) {
  float cosTheta = -(a.dirX * b.dirX + a.dirY * b.dirY);   // 1 = full reversal, -1 = straight on
  float cruise = min(a.feed, b.feed) / 60.0;
  if (cosTheta > 0.999) return START_SPEED_MM_S;
  float sinHalf = sqrt(0.5 * (1.0 - cosTheta));
  float v = cruise;
  if (sinHalf < 0.9999) {
    float accel = min(a.accelMm, b.accelMm);
    v = sqrt(accel * JUNCTION_DEVIATION_MM * sinHalf / (1.0 - sinHalf));
  }
  return constrain(v, START_SPEED_MM_S, max(min(cruise, MAX_JUNCTION_MM_S), START_SPEED_MM_S));
}

// Hold a pen-down move; run the previously held one into the corner between them.
void queueMove(long toX, long toY, float feedMmMin) {
  long fromX = havePending ? pending.x : positionX;
  long fromY = havePending ? pending.y : positionY;
  Move m = planMove(fromX, fromY, toX, toY, feedMmMin);
  if (m.pathMm <= 0) return;
  if (!havePending) {
    pending = m;
    pendingEntry = START_SPEED_MM_S;
    havePending = true;
    pendingSince = millis();
    return;
  }
  float v = junctionSpeed(pending, m);
  v = min(v, sqrt(pendingEntry * pendingEntry + 2.0 * pending.accelMm * pending.pathMm));      // reachable
  v = min(v, sqrt(START_SPEED_MM_S * START_SPEED_MM_S + 2.0 * m.accelMm * m.pathMm));          // m can still stop
  v = max(v, START_SPEED_MM_S);
  deferred = pending;                   // runs in loop() right after this line's "ok"
  deferredEntry = pendingEntry;
  deferredExit = v;
  haveDeferred = true;
  pending = m;
  pendingEntry = v;
  pendingSince = millis();
}

// Run the held move to a stop (before any other command, or after a pause).
void flushPending() {
  if (!havePending) return;
  havePending = false;
  runSegment(pending.x, pending.y, pending.feed, pendingEntry, START_SPEED_MM_S);
}

void moveTo(long targetX, long targetY, float feedMmMin) {
  runSegment(targetX, targetY, feedMmMin, START_SPEED_MM_S, START_SPEED_MM_S);
}

// Straight line to an absolute step target with a trapezoidal speed profile
// that starts at entryMmS and ends at exitMmS (both START_SPEED_MM_S without
// look-ahead). The major axis steps exactly `total` times; the minor axis is
// distributed by Bresenham error accumulation, so the final position is exact.
void runSegment(long targetX, long targetY, float feedMmMin, float entryMmS, float exitMmS) {
  long dx = labs(targetX - positionX);
  long dy = labs(targetY - positionY);
  long total = max(dx, dy);
  if (total == 0) return;

  bool forwardX = targetX >= positionX;
  bool forwardY = targetY >= positionY;
  digitalWrite(X_DIR, forwardX ? HIGH : LOW);
  digitalWrite(Y_DIR, forwardY ? HIGH : LOW);
  delayMicroseconds(DIR_SETUP_US);

  // Convert path speeds (along the line) into major-axis step rates.
  float pathMm = sqrt((float)dx * dx + (float)dy * dy) / STEPS_PER_MM;
  float majorPerPath = (total / STEPS_PER_MM) / pathMm;
  float toSteps = STEPS_PER_MM * majorPerPath;
  float cruise = feedMmMin / 60.0 * toSteps;                                  // steps/s
  float v0 = min(cruise, entryMmS * toSteps);
  float v1 = min(cruise, exitMmS * toSteps);
  // Acceleration along the line is limited by whichever axis saturates first.
  float ux = (dx / STEPS_PER_MM) / pathMm;
  float uy = (dy / STEPS_PER_MM) / pathMm;
  float accelMm = min(ux > 0.001 ? X_ACCEL_MM_S2 / ux : 1e6, uy > 0.001 ? Y_ACCEL_MM_S2 / uy : 1e6);
  float accel = accelMm * toSteps;                                             // steps/s^2
  // accelerate v0 -> cruise, decelerate cruise -> v1; a short line peaks lower
  float accSteps = max(0.0, (cruise * cruise - v0 * v0) / (2.0 * accel));
  float decSteps = max(0.0, (cruise * cruise - v1 * v1) / (2.0 * accel));
  if (accSteps + decSteps > total) {
    float peak2 = (2.0 * accel * total + v0 * v0 + v1 * v1) / 2.0;
    accSteps = max(0.0, (peak2 - v0 * v0) / (2.0 * accel));
    decSteps = max(0.0, (float)total - accSteps);
  }
  unsigned long cruiseInterval = (unsigned long)(1000000.0 / cruise);

  bool xMajor = dx >= dy;
  long minor = xMajor ? dy : dx;
  long error = total / 2;
  for (long step = 0; step < total; step++) {
    bool stepMinor = false;
    error -= minor;
    if (error < 0) {
      error += total;
      stepMinor = true;
    }
    bool stepX = xMajor || stepMinor;
    bool stepY = !xMajor || stepMinor;
    if (stepX) digitalWrite(X_STEP, HIGH);
    if (stepY) digitalWrite(Y_STEP, HIGH);
    delayMicroseconds(STEP_PULSE_US);
    if (stepX) digitalWrite(X_STEP, LOW);
    if (stepY) digitalWrite(Y_STEP, LOW);
    if (stepX) positionX += forwardX ? 1 : -1;
    if (stepY) positionY += forwardY ? 1 : -1;

    unsigned long interval = cruiseInterval;
    long toEnd = total - 1 - step;
    if (step < accSteps) {
      interval = (unsigned long)(1000000.0 / sqrt(v0 * v0 + 2.0 * accel * step));
    } else if (toEnd < decSteps) {
      interval = (unsigned long)(1000000.0 / sqrt(v1 * v1 + 2.0 * accel * toEnd));
    }
    if (interval > STEP_PULSE_US) delayMicroseconds(interval - STEP_PULSE_US);
  }
}

bool home() {
  homed = false;
  setPen(false);
  if (!homeAxis(Y_STEP, Y_DIR, Y_LIMIT, Y_HOME_POSITIVE)) return false;
  if (!homeAxis(X_STEP, X_DIR, X_LIMIT, X_HOME_POSITIVE)) return false;
  positionX = X_HOME_POSITIVE ? lround((MAX_X_MM - HOME_BACKOFF_MM) * STEPS_PER_MM) : HOME_BACKOFF_STEPS;
  positionY = Y_HOME_POSITIVE ? lround((MAX_Y_MM - HOME_BACKOFF_MM) * STEPS_PER_MM) : HOME_BACKOFF_STEPS;
  absoluteMode = true;
  homed = true;
  return true;
}

void stepOnce(uint8_t stepPin, unsigned int intervalUs) {
  digitalWrite(stepPin, HIGH);
  delayMicroseconds(STEP_PULSE_US);
  digitalWrite(stepPin, LOW);
  delayMicroseconds(intervalUs);
}

// Step toward the switch until it closes; false if it never does.
bool seekSwitch(uint8_t stepPin, uint8_t dirPin, uint8_t limitPin, bool towardPositive, unsigned int intervalUs, long maxSteps) {
  digitalWrite(dirPin, towardPositive ? HIGH : LOW);
  delayMicroseconds(DIR_SETUP_US);
  for (long step = 0; step < maxSteps; step++) {
    if (digitalRead(limitPin) == LOW) return true;
    stepOnce(stepPin, intervalUs);
  }
  return false;
}

void backOff(uint8_t stepPin, uint8_t dirPin, bool towardPositive) {
  digitalWrite(dirPin, towardPositive ? LOW : HIGH);
  delayMicroseconds(DIR_SETUP_US);
  for (long step = 0; step < HOME_BACKOFF_STEPS; step++) stepOnce(stepPin, HOME_SLOW_US);
  delay(50);
}

// Fast seek, back off, slow precise approach, final back-off.
bool homeAxis(uint8_t stepPin, uint8_t dirPin, uint8_t limitPin, bool towardPositive) {
  if (!seekSwitch(stepPin, dirPin, limitPin, towardPositive, HOME_SEEK_US, HOME_MAX_STEPS)) return false;
  backOff(stepPin, dirPin, towardPositive);
  if (!seekSwitch(stepPin, dirPin, limitPin, towardPositive, HOME_SLOW_US, 4 * HOME_BACKOFF_STEPS)) return false;
  backOff(stepPin, dirPin, towardPositive);
  return digitalRead(limitPin) == HIGH;  // switch must release after backing off
}

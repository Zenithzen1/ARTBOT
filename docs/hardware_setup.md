# ArtBot Hardware Setup

From a wired machine to a first calibrated drawing.

## System overview

```
image ──► scripts/convert.py ──► .gcode ──► scripts/send_gcode.py ──USB──► Arduino Uno + CNC Shield V3
                                                                               │
                                              3x NEMA 23 via TB6600 (X, Y-left, Y-right) + SG90 pen servo
```

| Component | Spec |
|---|---|
| Board | 1800 x 1200 mm (1700 x 1100 mm work area, 50 mm drawing margin inside it) |
| Motion | Dual-Y Cartesian, GT2 belts |
| Motors | 3x NEMA 23, 1x SG90 servo |
| Drivers | 3x TB6600, 24 V |
| Controller | Arduino Uno + CNC Shield V3 |
| Resolution | 80 steps/mm (0.0125 mm per step) |

## 1. Wiring

| Function | CNC Shield | Arduino pin |
|---|---|---|
| X (horizontal) | X slot | STEP 2, DIR 5 |
| Y-left (vertical) | Y slot | STEP 3, DIR 6 |
| Y-right (vertical) | A slot, clone jumper set to Y | cloned from Y |
| Driver enable | EN | 8 (active low) |
| X limit switch | X- | 9 (normally open to GND) |
| Y limit switch | Y- | 10 (normally open to GND) |
| Pen servo | Z+/Z- end-stop header (see below) | D11 (servo also needs 5 V and GND) |

**Servo pin.** The firmware drives the pen servo on Arduino **D11** (`PEN_PIN = 11` in `ArtBot.ino`). On a standard Protoneer CNC Shield V3.00, D11 is the signal pin of the **Z+/Z- end-stop header**. It is **not** SpnEn, which is D12. Before powering the servo, run a continuity test from the pin you wired to the Uno's D11 header. If your servo is on SpnEn (D12) or another pin, either move the wire to D11 or change `PEN_PIN` in the firmware to match your wiring and upload again.

- Set the A-axis clone jumper so the A slot copies the Y signals.
- The two Y motors face opposite directions: reverse one motor's coil (swap A+ and A-).
- TB6600: STEP/DIR/EN from the shield, 24 V from the PSU, set current to the motor rating and microstepping to give 80 steps/mm (200 x 16 / (20 T x 2 mm)).

## 2. Flash the firmware

1. Open `firmware/ArtBot/ArtBot.ino` in the Arduino IDE (it uses only the built-in Servo library).
2. Board: Arduino Uno. Select the port and upload.
3. Serial Monitor at 115200 baud should print `ArtBot v3 ready`.

Constants at the top of the sketch must match `config/machine.yaml`: `STEPS_PER_MM`, `MAX_X_MM`/`MAX_Y_MM` (work area), `X_ACCEL_MM_S2`/`Y_ACCEL_MM_S2`, `START_SPEED_MM_S`, `MAX_FEED_MM_MIN`. If an axis homes the wrong way, flip `X_HOME_POSITIVE`/`Y_HOME_POSITIVE`; if it moves the wrong way, swap that motor's coil pair.

## 3. Serial protocol

Each line gets exactly one reply: `ok` or `error:<reason>`. The sender waits for it before sending the next line.

| Command | Action |
|---|---|
| `$H` | Home Y then X: fast seek, back off 2 mm, slow approach, back off. `error:homing-timeout` if a switch is not reached within 2 m |
| `$X` | Unlock without homing; current position becomes 0,0. Bench testing only |
| `$` | Identify |
| `?` | Status `<X:..,Y:..,PEN:UP,HOMED:1>` (no `ok`) |
| `G0`/`G1 X Y F` | Straight move with trapezoidal acceleration. `error:not-homed` before homing, `error:soft-limit` outside the work area |
| `G4 P<seconds>` | Dwell |
| `M3` / `M5` / `M2` | Pen down / pen up / end (pen up) |
| `G21`, `G90`, `G91` | mm, absolute, relative |

Unsupported commands return `error:unsupported` instead of being silently ignored.

## 4. First moves

```powershell
python -m pip install -r requirements.txt
python scripts/send_gcode.py firmware/gcode/demo_square.gcode --port COM5
```

The sender validates the file, homes (`$H`) unless `--no-home` is given, streams line by line with a progress readout, and lifts the pen on Ctrl+C or on any controller error.

## 5. Calibration

1. Draw `demo_square.gcode` (150 mm square) and measure it.
   - Wrong size: adjust `STEPS_PER_MM` in the firmware (new = old x 150 / measured).
   - Rhombus instead of a square: the X rail is not square to the Y rails; check frame diagonals and belt tension on both Y sides.
2. Draw `demo_star.gcode` and `demo_hello.gcode` to check diagonal and curved moves.
3. If long drawings drift or corners shift, the motors are skipping steps: lower `Y_ACCEL_MM_S2` first (the Y motors lift the whole X rail), then `X_ACCEL_MM_S2`, then the feed rates. Update `config/machine.yaml` to match so time estimates stay accurate.
4. Tune the servo angles (`PEN_UP_ANGLE`, `PEN_DOWN_ANGLE`) so the marker clears the board by a few millimetres and touches without bending the holder.

## Corner look-ahead (optional, test before using)

Without look-ahead, the firmware starts and ends every `G1` segment at `START_SPEED_MM_S` (8 mm/s), so the pen nearly stops at every vertex of a curve. With `JUNCTION_LOOKAHEAD 1`, a pen-down move is held until the next one arrives, and the corner between them is passed at the junction-deviation speed, capped at `MAX_JUNCTION_MM_S`.

- **The protocol is unchanged.** There is still one `ok` per line. Any other command, or 200 ms without input, finishes the held move with a stop.
- **There is a short pause at each corner.** Stepping is not interrupt-driven, so the motors pause for about 1 ms at each corner while the next line is parsed. The cap keeps the corner speed at one the motors can stop and restart from.
- **What it saves.** On the evaluation images it cuts plot time by about 8–13 % on photos and 15–22 % on logos at the default 20 mm/s cap. It is off until it has been tested on the machine.

To test it:

1. Set `#define JUNCTION_LOOKAHEAD 1` in `firmware/ArtBot/ArtBot.ino` and flash it. The sketch needs the Arduino `Servo` library: `arduino-cli lib install Servo`.
2. Set `motion.junction_deviation_mm: 0.05` in `config/machine.yaml`, so the plot-time estimate models it. Leave `max_junction_speed_mm_s: 20.0` to match `MAX_JUNCTION_MM_S`.
3. Home the machine and make a pencil mark at a known position.
4. Draw `firmware/gcode/demo_star.gcode` and a converted logo with lots of curves.
5. Send the pen back to the mark. If it lands more than about 0.5 mm away, steps were skipped. In that case, lower `MAX_JUNCTION_MM_S` or `JUNCTION_DEVIATION_MM`, or turn look-ahead off.
6. If the pen lands on the mark, raise `MAX_JUNCTION_MM_S` (for example to 30) in both the sketch and `machine.yaml`, and repeat the test.

Keep `JUNCTION_LOOKAHEAD` / `JUNCTION_DEVIATION_MM` / `MAX_JUNCTION_MM_S` and `motion.junction_deviation_mm` / `max_junction_speed_mm_s` in sync. `junction_deviation_mm: 0` means look-ahead is off.


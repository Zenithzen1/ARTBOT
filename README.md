# ArtBot

Turns any image into a drawing a pen plotter can finish in about 30 minutes.

![A campus photo and the 381 strokes ArtBot plots from it](docs/img/campus_entrance_preview.png)

![The IIT Delhi seal as outlines and single-stroke centrelines](docs/img/iitd_seal_preview.png)

ArtBot is a vertical pen plotter. It draws images with a 1 mm fine-point marker (`marker_mm`; the engines were tuned for 2 mm and scale to any width) on a 1800 × 1200 mm board (a 1700 × 1100 mm work area, with a 50 mm margin inside that). This repository holds three parts:

- the image-to-G-code pipeline
- the Arduino firmware
- the tools that preview a drawing, validate it and send it to the machine

How the pipeline works:

- **It routes each image to one of two drawing styles.**
  - Flat graphics, such as logos and seals, become clean outlines and single-stroke centrelines.
  - Photographs become long single strokes along the lines, edges and fine architectural detail (grids, window frames, panel joints) that matter.
- **Every drawing then passes a check for what the machine can actually draw.** The pipeline:
  - removes strokes the marker would draw twice;
  - keeps the ink under a budget for the mode (graphic or photo);
  - closes loops without a gap;
  - orders the strokes to keep pen-up travel short;
  - drops the lowest-ranked strokes if the plot would take longer than `max_minutes`.

| Sample | Mode | Paths | Ink | Plot time | Conversion |
|---|---|---|---|---|---|
| `samples/campus_entrance.png` | photo | 381 | 45 m | ~30 min (time cap; 44 min uncapped) | 51 s |
| `samples/campus_aerial.webp` (white frame cropped) | photo | 275 | 47 m | ~30 min (time cap; 58 min uncapped) | 51 s |
| `samples/iitd_seal.jpg` | graphic | 51 | 28 m | ~21 min | 0.5 s |
| `samples/iitd_logo.webp` | graphic | 89 | 36 m | ~25 min | 1.1 s |

The plot-time target is `max_minutes: 30` in `config/machine.yaml`; strokes are joined wherever the connector would not show. Conversion times are on a laptop CPU. Plot times come from the firmware's acceleration model and include pen settling. Running `scripts/convert.py` on the samples writes these outputs, with `<name>_marker.png` renders at true 1 mm marker width; two of the previews are shown above.

`samples/eval/` adds 14 public-domain / CC0 test images (portraits, scenes, line art, multi-colour logos; sources in `samples/eval/SOURCES.md`). Run `python scripts/evaluate.py -o eval_runs/now` to convert all 18 and get marker-width renders, side-by-side sheets and a metrics table; `--compare RUN_A RUN_B` puts two runs next to each other.

`scripts/benchmark.py` scores every change against ideal drawings: synthetic scenes in ten genres (plus noisy, blurred, JPEG and low-contrast copies) whose ideal G-code is known exactly, and the real photos on how their light and dark read from a distance.

Drawings also get a tone layer: hatching for their dark areas (in logos and drawings, their fills), fitted into the time the outlines leave (`processing.tone`). Grainy photos are denoised before they are traced (`processing.denoise`).

Photos are drawn by scene: portraits keep their faces and get the person's outline, textured scenes (water, foliage) are thinned to a few representative marks, and structured scenes keep every stroke. Line art shrinks to fit instead of losing lines.

[docs/pipeline.md](docs/pipeline.md) describes the design. [docs/hardware_setup.md](docs/hardware_setup.md) covers wiring, homing and calibration.

## Install

```powershell
python -m pip install -r requirements.txt
```

The pipeline needs `opencv-contrib-python`, because both photo engines use `cv2.ximgproc`: `ridges` for its rolling-guidance filter and `structure` for L0 smoothing and FastLineDetector. The packages `opencv-python`, `opencv-python-headless` and `opencv-contrib-python` all install into the same `cv2` folder. If more than one is installed, `cv2.ximgproc` can go missing (`AttributeError: module 'cv2' has no attribute 'ximgproc'`). Remove all three, then install only the contrib build:

```powershell
python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
python -m pip install opencv-contrib-python
```

Check with `python -c "import cv2; print(cv2.ximgproc)"`.

## Convert an image

```powershell
python scripts/convert.py samples/campus_entrance.png -o output/entrance
```

The command writes three files:

- `<name>.gcode`: the validated program to send
- `<name>_preview.png`: the original image next to the plotted strokes. If a frame was cropped, the crop is marked in red.
- `<name>_report.json`: the diagnostics. These include:
  - the mode and classifier scores
  - the crop
  - path counts at each stage
  - the ink budget used, ink, travel and estimated minutes
  - the time cap (`time_cap`): whether it dropped strokes, how many, and the estimate before it did
  - coverage efficiency and the number of strokes under 5 mm
  - for photos, the share of ink found by each detector channel

The command also prints a summary. A `WARNING:` line follows it when a quality check fails:

- the estimated plot time is over `max_minutes`;
- coverage efficiency is below 0.95 (strokes run on top of each other);
- some strokes are shorter than 5 mm (they plot as dots);
- nothing is left to draw (every stroke was filtered out).

A missing image or config file gives a one-line `Error: ...` and exit code 1.

These options override `config/machine.yaml` for a single run:

| Option | Effect |
|---|---|
| `--mode auto\|photo\|graphic` | Force a branch. The default, `auto`, uses the classifier. |
| `--photo-method ridges\|structure` | Choose the photo engine. `ridges` (the default) finds line and edge strokes and adds fine detail edges. `structure` uses L0 smoothing and Canny, with straight-line fill. |
| `--budget-m 40` | Set the maximum ink in metres for whichever mode is used (it overrides both `graphic_ink_budget_m` and `photo_ink_budget_m`). The best strokes are kept first. |
| `--marker-mm 2.5` | Set the marker width used to drop doubled strokes. |
| `--config other.yaml` | Use a different machine or processing file. |

The plot-time cap has no command-line option. Set `processing.max_minutes` in the config file.

## Preview and validate

```powershell
python scripts/simulate.py output/entrance/campus_entrance.gcode --pen-width-mm 1 -o output/entrance/marker.png
python scripts/simulate.py output/entrance/campus_entrance.gcode --animate --speed 200
python scripts/validate.py output/entrance/campus_entrance.gcode
```

`--pen-width-mm 1` (your `marker_mm`) draws the strokes at true marker width, so you can see dense areas that would fill in. `--layered` colours strokes by layer, and `--show-travel` adds pen-up moves.

## Send to the machine

Home the machine and run a demo file from `firmware/gcode/` first. Then send your drawing:

```powershell
python scripts/send_gcode.py output/entrance/campus_entrance.gcode --port COM5
```

The sender:

- validates the file again before sending;
- homes the machine (`$H`);
- streams the file line by line;
- lifts the pen on Ctrl+C or on any controller error.

If you leave out `--port`, the sender picks the port that looks like an Arduino (Arduino, CH340 or USB-serial), or the only port present. If it finds several other ports, or none, or cannot open the port, it prints a one-line `Error: ...` and exits.

See [docs/hardware_setup.md](docs/hardware_setup.md). Before the first run, check the pen servo wiring: the firmware drives the servo on Arduino **D11**, which on a standard CNC Shield V3.00 is the Z+/Z- end-stop pin, not SpnEn (D12).

## Tuning

All processing parameters are in the `processing:` section of `config/machine.yaml`, grouped into general, graphic and photo, and each one is commented. In most cases these settings are enough:

| Key | Default | Effect |
|---|---|---|
| `photo_ink_budget_m` | 90 | Maximum ink for photos. More ink means more detail and a longer plot. |
| `graphic_ink_budget_m` | 55 | Maximum ink for logos and seals. |
| `max_minutes` | 30 | Plot-time cap. If the estimate is longer, the lowest-ranked strokes are dropped until it fits. |
| `photo_method` | `ridges` | Photo engine: `ridges` or `structure`. |
| `graphic_thin_mm` | 2.5 | Ink narrower than this in a graphic is drawn as one centreline; wider ink is outlined. |
| `marker_mm` | 1.0 | Marker width used to drop doubled strokes; every detail size in the engines scales with it. |

The detector constants of each branch are at the top of `artbot/image_processing/photo.py` and `graphic.py`. [docs/pipeline.md](docs/pipeline.md#tuning-order) gives the order in which to tune them.

## Repository layout

```text
artbot/
  image_processing/
    loading.py        read, frame crop, graphic/photo classifier, board scale
    graphic.py        logos and seals -> outlines + centrelines
    photo.py          photographs -> ridge centrelines + colour edges + detail edges (ridges | structure)
    vectorize.py      skeleton graph -> single strokes, arc-length smoothing
    postprocess.py    marker-width dedupe, ink budget + stroke ranking, loop-safe simplification
  gcode_generation/   board scaling, travel ordering, G-code + time estimate, validation
  model.py            VectorPath, PipelineResult
  pipeline.py         process_image / build_outputs, plot-time cap
config/machine.yaml   machine, motion, pen and processing parameters
scripts/              convert, simulate, validate, send_gcode
firmware/ArtBot/      Arduino Uno + CNC Shield firmware; firmware/gcode/ has demo programs
samples/              test images
docs/                 pipeline design and hardware setup
tests/                pytest suite (pipeline, image processing, photo, G-code, sender)
```

## Tests

```powershell
python -m pytest -q
```

The suite converts all four samples from start to finish and checks the drawing-quality gates:

- coverage efficiency of at least 0.95
- no strokes under 5 mm
- an estimated plot time within `max_minutes` (30)
- ink within the mode's budget (`graphic_ink_budget_m` or `photo_ink_budget_m`)
- for photos, at most 400 paths and a mean stroke of at least 120 mm

It also checks the G-code safety rules, the sender (run against a software model of the firmware) and the robustness cases: bad config files, EXIF orientation, very large images and thin strips, hairlines in graphics, the per-mode budgets and the time cap. It also checks that the logo and seal output stays exactly the same. The whole suite takes about 1 minute.

## Author

Aditya Rajan Sharma, B.Tech Computer Science and Engineering, IIT Delhi – Abu Dhabi ([github.com/Zenithzen1](https://github.com/Zenithzen1)).

Built under the Aerospace and Robotics Club (ARC), IIT Delhi – Abu Dhabi.

# ArtBot Pipeline

The pipeline takes an image and produces strokes a marker of `marker_mm` (1 mm in `config/machine.yaml`) can draw on a 1700 × 1100 mm board. The goal is a recognisable line drawing with few pen lifts. The pipeline avoids:

- doubled lines;
- texture scribbles;
- dots shorter than the marker is wide.

```
load ─► denoise (grainy only) ─► crop frame ─► classify ─┬─► graphic branch ─┐
                                                         └─► photo branch ───┴─► post-pass ─► board mm ─► simplify ─► loop overlap ─► order ─► time cap ─┐
                                 tone layer (fills of graphics, photos): darkness map ─► hatch layers ─► best fit in the time left ─────────────────────┴─► G-code
```

`artbot/pipeline.py` runs these steps:

- `extract_paths` covers everything done in source pixels.
- `process_image` adds scaling, simplification, ordering and the plot-time cap.
- `build_outputs` writes the G-code, the report and the preview.

## Loading and routing (`loading.py`)

### Loading

- Images are read through `imdecode`, so paths with non-English characters on Windows work.
- EXIF orientation is applied, so a phone photo taken in portrait is not drawn on its side.
- Transparency is composited over white.
- Grey images and 16-bit images are converted to 8-bit colour.

### Pre-denoise (`denoise.py`, `processing.denoise`)

The photo engine follows every faint step it finds, so sensor grain or JPEG blotches in a flat wall or sky become hundreds of short scribbles. `noise_level` measures the grain: the RMS of what a mild non-local-means pass removes from the flattest half of the image, at 1300 px. Clean renders and scans measure 1.0 or less, and grainy photos 1.5–3.5. From `denoise_min_noise` (1.5) the image is denoised with non-local means (strength 6) before it is traced. Routing still uses the original, because denoising flattens the shading the router counts. On the benchmark, denoising takes the noisy building from F1 0.67 to 0.97 and a phone photo of a badge from 0.69 to 0.99. The report's `denoise` block gives the measured level and whether it was applied.

### Frame crop

A side is cropped only when both of these are true:

- A plain band runs in from the edge. Each line must have at least 98% of its pixels within a distance of 12 of the edge colour, and the band may cover at most 8% of the side.
- The band ends abruptly: within 3 lines, more than 60% of a line's pixels differ from the edge colour.

The crop then removes the band plus 3 px.

Sky and the empty margin of a logo are plain areas that do not end abruptly, so they are left alone. The aerial sample loses its white frame: it goes from 1062 × 686 to 1026 × 641.

### Router

The router uses two measures:

- **palette_fit:** the share of pixels within ΔE 5 of a 4-colour k-means palette.
- **border_spread:** the 90th-percentile ΔE of the border pixels from their median colour.

A third and fourth measure separate shading from flat colour:

- **ramp:** the share of pixels whose colour changes gently, 1–6 ΔE per pixel. Photos have shading everywhere (≥ 0.32 on the evaluation set); flat graphics have almost none (≤ 0.21).
- **edge:** the share of pixels that change by more than 6 ΔE per pixel.

An image is a graphic when either holds:

- it is explained by a few flat colours on a plain background (palette_fit > 0.60, border_spread < 12) **and** it is not shaded (ramp < 0.30) or it is line art (edge > 0.30, an engraving's dense hatching);
- it has almost no shading at all (ramp < 0.15, palette_fit > 0.45), even when the artwork runs to the image edge.

Otherwise it is a photo. Before the ramp measure, a black-and-white portrait on a dark backdrop and a close-up of a stone wall were routed as graphics (they fit a small palette on a plain border), and a flat colour seal running to the image edge was routed as a photo. The thresholds were set on the 18 evaluation images, so check `classifier` in the report of a new kind of image.

Graphics are extracted from the uncropped image, so a crop can never cut into the artwork or change its background colour. You can override the router with `processing.mode` or `--mode`.

### Board scale

All length rules are written in millimetres on the board, not in pixels. `board_scale` returns the board millimetres per source pixel, using the same fit as `scale_paths`. Because of this, a 432 px seal and a 1920 px logo get the same physical detail.

### Marker scale

The engines were tuned for a 2 mm marker (`REFERENCE_MARKER_MM`). Their millimetre constants are *reference millimetres*: with `marker_mm` = m, every one of them is scaled by m / 2.

- In the photo branch, the board scale is divided by m / 2, so the engine draws what the 2 mm marker would draw on a board 2 / m times as large. The stroke cap grows by 2 / m.
- In the graphic branch, the speck area, outline smoothing, spur, bridge and sliver sizes are scaled.
- The config values in millimetres (`graphic_thin_mm`, `graphic_min_stroke_mm`, `photo_min_stroke_mm`) are real board millimetres. They are set for the 1 mm marker in `machine.yaml` (2.5, 3 and 6 mm).

A finer marker resolves smaller detail, but the plot time does not shrink with it: the ink budget and `max_minutes` still bound the plot. A 1 mm drawing of a busy photo typically runs 40–60 minutes.

## Why negatives matter only for line detectors and fills

A step edge is polarity-free: the boundary between dark and light is in the same place in an image and in its negative. Colour-gradient edges (Di Zenzo) therefore need no negative.

Polarity matters in two places:

- **Line detectors.** A thin bar is a ridge with a sign. A bright mullion on a dark facade is a P1+ ridge, and a dark road joint is a P1- ridge. A line detector responds to only one sign, so the photo branch runs it on each channel **and** on the channel's negative. The negative costs nothing: it is the other sign of the same second derivative.
- **Drawing.** A drawn line reads as a dark valley (Pearson & Robinson 1985; Hertzmann 2020). A dark bar is faithfully one centreline, but a bright bar drawn as one dark line is its own negative. With the `steger` detector:
  - a bright bar 5 reference mm wide or wider is drawn as its outline. That is about 2.5 marker widths, the narrowest bar whose two outlines stay apart under the marker;
  - a dark bar stays one centreline up to 10 reference mm.
- **Filled regions.** Deciding what is "ink" needs a foreground. The graphic branch avoids choosing one by measuring colour distance (ΔE) from the median border colour. Red-on-white, white-on-red and a logo's negative all give the same mask, and the tests check this invariance on `iitd_logo`.

The old approach was to pick the better of the normal and inverted grey images. It is gone. Uniting the edge maps of both only doubled the texture.

## Graphic branch (`graphic.py`)

1. **Ink field.** The pipeline computes the ΔE from the background colour, which is the median colour of a border strip 1% of the long side wide. It resizes that continuous field with cubic interpolation so the long side is at least 1600 px. Images whose long side is over 4000 px are first downscaled to 4000 px (about 0.4 mm per pixel on the board) to bound memory. The outlines still map back to source pixels.
   - When the image is enlarged by more than 1.5×, a 3 px median filter first removes JPEG speckle. A median also erases 1-px lines, so some raw ink is put back as hairlines: runs of at least 4 px (`HAIRLINE_MIN_PX`) that are away from all median-filtered ink. JPEG ringing sits next to real ink, so it stays filtered.
   - The threshold is max(Otsu, 0.62 × median ink ΔE, 18).
   - Specks and pin-holes under 3 mm² are removed.
2. **Thin/thick split.**
   - A component whose medial axis is mostly narrower than `graphic_thin_mm` (5 mm) is drawn once down its middle as a centreline. That way a thin ring is one stroke, not two lines 3 mm apart that blob together under the marker.
   - Other components are split by an opening, which is grown back into the mask so thick corners stay sharp.
   - Thin leftovers that are short or sliver-wide and touch thick ink are merged back into that ink, so letter stubs stay part of their letter.
3. **Outlines.** Thick ink is traced with `findContours` in `RETR_CCOMP` mode, so every outer boundary and every hole is traced exactly once and letter holes are kept. Outlines are smoothed with a circular Gaussian along the contour.
4. **Centrelines.** Thin ink is skeletonised and run through the shared vectoriser. Fragments shorter than `graphic_min_stroke_mm` (6 mm) are dropped.
5. **Colour boundaries** (`_colour_edges`, layer `colour_edge`). The ink mask only knows ink from background, so a red chevron on a blue disc, or a shield's stripes, would vanish into one silhouette.
   - The pass runs only when the ink holds a second colour: at least 2 % of the ink pixels are more than 30 ΔE from the ink's median colour. A single-colour logo or a JPEG red seal skips it.
   - Canny on the Lab image (each unit one ΔE; thresholds 10 / 20 ΔE steps) finds the sharp colour steps inside the ink. Smooth gradients stay under the thresholds.
   - Steps within 1.5 reference mm (and at least 2 source px) of the background are the outlines already and are skipped.

The output for the two sample graphics is frozen at the 2 mm reference marker. `tests/test_robustness.py` checks that the seal still gives 50 paths and the logo 89, with the same ink. For this reason, any new option in the shared vectoriser must be off by default.

Two passes found by the benchmark:

- **Image-edge runs.** A fill that touches the image edge (a table top, a shirt cut off by the frame) is outlined along the border too, but the border is not a line in the picture. Outline stretches of at least 8 mm within 1 mm of the image edge are cut out, and the rest of the outline is kept (`pipeline._cut_border_runs`).
- **Pale and faded colour boundaries.** The ink mask only knows ink from background, so a skin-tone face on a pale backdrop, a pale fill on white, or a whole faded print drew nothing. Sharp colour steps away from the ink outlines are drawn too (only steps twice `graphic_min_stroke_mm` long: a short isolated pale step is usually a JPEG blotch). The colour-step thresholds are lowered in proportion when the image's lightness range (1st–99th percentile) is under 80, down to 0.4×. Inside the ink, colour boundaries are still drawn only for multi-colour ink.

## Photo branch (`photo.py`)

`processing.photo_method` (or `--photo-method`) selects the engine. Both engines need `opencv-contrib-python` (`cv2.ximgproc`).

### `ridges` (default)

The image is resampled to 1.25 mm per working pixel, which is about one marker width. Two detail sources run on it, and their strokes are then merged.

**Source 1: ridges and edges.**

1. **Channels.** A PCA of the Lab pixels gives two channels:
   - **P1:** the dominant contrast axis, which is mostly lightness.
   - **P2:** the next colour-opponent axis, roughly yellow against blue.
2. **Ridges.** An oriented line detector (5 widths × 12 directions) runs on P1, −P1, P2 and −P2. Its outputs are the P1+, P1-, P2+ and P2- ridge channels.
   - **Line-point test** (`photo_line_detector: steger`, the default). A pixel answers only if Steger's test holds on the same oriented derivatives: the extremum of the cross-section, t = −f′/f″ along the normal, lies within 0.75 px. Steger uses 0.5, but an even-width bar centres on a pixel boundary. A step edge's flank lobes are slopes, not extrema, and lose about 80 % of their response.
   - **Width and polarity** (`_polarity_outlines`). On each centre pixel, the bar's full width is measured from the strongest gradient of its own channel on each side (sub-sample parabolic peak). Bright and colour bars from 5 reference mm wide, and dark bars from 10, lose their ridge, so their step edges draw them as outlines.
   - `photo_line_detector: kernel` keeps the previous detector, which drew every bar up to about 17 mm wide as one centreline, of either polarity.
3. **Local profile check.** The long line kernels smear a bar along its axis, so a dashed road line also answers in its gaps. Each ridge response is therefore capped by the bar's actual profile at that spot: the centre minus the mean of both flanks 2 sigmas away (`LOCAL_FLANK`), divided by `LOCAL_RATIO` (0.5).
4. **Edges.** A Di Zenzo gradient on (P1, P2) gives the polarity-free step edges.
5. **Local contrast gain.** Faint structure in a quiet area is lifted so it counts like strong structure in a busy one. The gain is clipped to 0.7–2.0.
6. **Width arbitration.** A ridge is accepted only where it dominates the edges on either side of it, and those side edges are then removed. A thin bar therefore becomes one centreline, and a wide band becomes two edges, never both.
7. **Texture control.** Surround inhibition by orientation weakens a mark when many nearby marks point the same way, as in paving and foliage. Crossing grids survive.
8. **Thresholds.** A single high/low hysteresis threshold (`T_HIGH` 9 / `T_LOW` 2) runs over ridges and edges together. Connectivity is checked after a 3×3 closing, but the closing is never drawn.

**Source 2: detail edges.** These pick up the faint architectural grids that source 1 misses, such as canopy coffers, transoms and window panes.

1. A rolling-guidance filter (`cv2.ximgproc`, 4 iterations) removes texture and keeps edges.
2. A Di Zenzo gradient on Lab, with the a/b channels weighted ×1.6 (`D_CHROMA`), gives the edge strength and direction.
3. The strength is divided by its local mean over 12 mm (`D_NORM_MM`), so a faint grid in a quiet area counts.
4. The strength is damped where fine edges are dense, as in foliage. When the density of plain Canny edges over 8 mm reaches 0.12 (`D_DENSITY_REF`), the strength is halved.
5. Canny hysteresis runs at the 82nd and 93rd percentiles of the strength (`D_LOW_PCT` / `D_HIGH_PCT`).
6. After vectorising, a detail stroke needs a median colour gradient of at least 2.3 ΔE/px (`D_MAG_FLOOR`). Open strokes fainter than 4 ΔE/px (`D_MAG_REF`) must also be longer: `D_MIN_STROKE_MM` × (4 / gradient)².

**Before the merge.**

- **Ground band** (`_ground_band`). A region of fine grey grain with no structure (19 mm median windows, `GROUND_*`) that touches the bottom edge and spans at least half the width is the road / pavement. Top-down photos such as the aerial get no band.
- **Road bars** (`_road_bars`). On the band, components of P1 locally brighter than the road (by 12 Lab units and 1.6 local std, `BAR_*`) that are bar-shaped (3–14 mm wide, 18–160 mm long, elongation ≥ 2.5, fill ≥ 0.6) become closed convex outlines, also where the image border cuts them.
- **Near-closed cells** (`_close_near_loops`). An open detail stroke is closed by the chord between its ends when the gap is at most 5.5 mm (`LOOP_GAP_MM`) and the ends do not point apart, or when it is a U / C with one cell side missing (gap ≤ 65 mm and ≤ 0.75 × its length, `CELL_*`) and the image shows an edge along the chord (median ≥ 1.4 ΔE/px) that no stroke already draws. The closed shape must be cell-like: solidity ≥ 0.85, short side ≥ 7 mm (`CELL_MIN_WIDTH_MM`), long side ≤ 110 mm. Strokes lying in the ground band or the foliage map (below) are left open, so grain and leaves do not become closed shapes.

**Merge.** Strokes are merged in this order:

1. road bars and closed detail outlines (coffers, road dashes, windows, posts);
2. ridge centrelines;
3. open detail edges;
4. the step edges from source 1.

Within each group, strokes go strongest × longest first. Each stroke keeps only the parts that are not already drawn. A stretch counts as drawn when it lies within 3.5 mm (`D_DUP_MM`) of an earlier stroke. For a ridge centreline inside a detail outline the distance is 5 mm (`D_LINE_DUP_MM`), because that centreline is the middle of the same bar. Three rules stop this from leaving gaps or dashes:

- Drawn stretches shorter than 15 mm (`D_HOLE_MM`) are ignored, so a crossing or a T-joint does not cut a stroke.
- A stroke that is at least 75% new (`D_KEEP_WHOLE`) is kept whole, minus any drawn ends.
- The inside of a closed outline 12 mm wide or less (`D_BAR_MM`), such as a road dash, counts as drawn, so no line runs down its middle.

In every other case only the new runs are kept, and only if they still pass the length test.

**After the merge**, in this order:

1. **Cell crossers** (`_drop_cell_crossers`). An open stroke that runs at least 4 mm inside two or more cells (closed cell-shaped strokes, or U / C strokes as virtual cells), each time more than 15° off both of that cell's edge directions, loses those in-cell runs (`CROSS_*`).
2. **Foliage trim** (`_foliage_trim`, `FOLIAGE_GATE`). A foliage / reflection map combines yellow-green chroma (Lab −a > 3 with b > 0.5, so cyan glass is excluded) with the texture energy, and drops patches under 5000 mm². Strokes with at least 15% of their length in it keep only straight runs within 8° of horizontal or vertical and at least 40 mm long (mullions, transoms, door frames), plus gaps under 12 mm between them. Closed loops made mostly of H/V sides are kept whole.
3. **Collinear bridging** (`_bridge_collinear`, `BRIDGE_COLLINEAR`). A straight near-horizontal segment of 12 mm or more is extended along its line across a gap that is mostly undrawn, at least 30% foliage and at least 70% supported by an edge across the line (≥ 4 ΔE/px). This rejoins a transom hidden behind a tree.
4. **Ground filter** (`_ground_filter`). Open strokes with at least half their length in the ground band are dropped when they are faint (strength < 1.45) and deep in it (band eroded by 8 mm); otherwise they keep only their straight runs (within 1.5 mm of a chord at least 40 mm long), or stay whole when 80% of them is straight. Kerbs and joints stay; asphalt grain goes. Closed strokes are never touched.

### Scene strategies (`regions.py`, `photo.py`, `processing.photo_regions`)

The photo engines find everything; what to keep depends on the scene. After
extraction, each photo is classified (`scene_kind`) and drawn by its rules.

| Scene | Detected by | Rules |
|---|---|---|
| **portrait** | a portrait-sized face (Haar frontal face, at least 10 % of the short side, confirmed by an eye cascade; one box per overlapping group) | the face (grown 25 %) is never thinned; the person's outline is added (`_silhouette`); the texture ceiling runs only when the short-curvy share is at least 0.25 (hair, beard, tweed) |
| **textured** | no face, and at least 15 % of the ink in short (< 150 reference mm), curved, open strokes (water, foliage) | texture ceiling |
| **structured** | everything else (facades, streets, interiors, aerial views) | every stroke kept, as before |

- **Texture ceiling** (`_thin_texture`). On a 30 reference-mm grid, no cell keeps more than 12 mm of short-stroke ink. Short strokes are taken strongest first, and one is kept only while every crowded cell it crosses still has room. The water under a bridge or a tweed jacket becomes a few representative marks, while long strokes and uncrowded cells are untouched.
- **Silhouette** (`regions.person_mask`, `_silhouette`). GrabCut is seeded with the face as sure foreground, a body box below it as probable foreground, and the top, left and right border strips as sure background. The person's outline is drawn where the image shows an edge along it (median gradient at least 1.5 ΔE/px over 15 mm) and not along the image border. A dark coat on a dark backdrop then gets its outline.
- **What did not work** (tried on the evaluation set and removed): pixel saliency (finds rocks and waves, not the subject), per-cell texture tests (stroke straightness, orientation grids, scale persistence: none separated ripples from windows and coffers), and redrawing the face from a contrast-equalised crop (adds skin and beard noise).

On the evaluation set: the bridge goes from 746 strokes / 43 min to 225 / 21 min with the bridge intact; Einstein from 754 / 42 min to 573 / 30 min with the face kept; structured scenes are unchanged. The textured threshold has a thin margin (aerial view 0.125, bridge 0.17), and the face detector sees frontal faces only.

### Line art: shrink to fit (`pipeline.process_image`, `processing.shrink_to_fit`)

An engraving's hatching is every line of the drawing, so line art (the router's `lineart`: flat colour on a plain border, shaded between dense sharp edges) is never thinned to fit. When the ink budget or the plot-time cap would drop strokes, the drawing is extracted again smaller (`draw_scale`, at most 4 passes, never below half the board). `shrink_to_fit: always` does this for every image, `never` for none.

Pen lifts limit this: Dürer's *Rhinoceros* at full size and 1 mm is about 10,000 strokes, 235 m of ink and 6.5 hours; at half size it still needs the time cap. `draw_scale` (0–1) can also be set by hand.

### `structure`

This engine is the alternative. It works on an image with a long side of 1200 px (`S_WORK_LONG`). Its steps are:

1. L0 smoothing with reflect padding (λ 0.02).
2. A Di Zenzo Lab gradient (chroma ×1.5) multiplied by coherence.
3. Canny non-maximum suppression and hysteresis. The high threshold is the 92nd percentile and the low threshold is 0.4 × high.
4. A FastLineDetector layer runs on L and on the a/b channels (×3) after a lighter L0 smoothing (λ 0.003). Collinear segments are merged (3°, 1.5 px offset, gaps up to 12 mm). A line is added only where all three of these hold:
   - no stroke exists within 3 px;
   - the line is long enough for the local texture (22 mm base);
   - the local ink density over 40 mm is under 4.5%.
5. **Twins** (`_drop_twins`). Strongest first, a stroke running parallel (within 20°) to accepted ink within 6 mm (`S_TWIN_MM`) over 70% of its length is dropped. A stroke that folds back along itself (the two edges of a thin line) is cut to one side, moved onto the midline, so the line is drawn once.
6. **Hatch joins** (`_merge_hatches`). Open strokes whose ends continue each other's line (≤ 5°, ≤ 1.5 px lateral offset) are joined across gaps up to 12 mm, and up to 26 mm when another stroke crosses the gap, the gap has saliency support, or both strokes are at least twice the gap long (`S_HATCH_*`). On the samples this lifts the mean stroke above the 120 mm gate (entrance 224 paths / 123 mm, aerial 379 / 122 mm).

### Shared vectoriser and stroke filters

Both engines use the same vectoriser and stroke filters. Each skeleton goes through `trace_skeleton` with `loops_first=True` and a gap-support map (see [Vectoriser](#vectoriser-vectorizepy)). Then these steps run:

- **Zigzag cut.** Turning that goes back and forth over 15 mm windows is cut out of open strokes. The limit is 0.05 rad/mm, or 0.08 for detail edges because they include coffer corners. Corners and arcs turn one way and pass. A closed loop that wiggles more than 0.08 rad/mm is dropped.
- **Straightening.** Any run that stays within 1.5 mm of a chord at least 25 mm long (`STRAIGHT_TOL_MM`, `STRAIGHT_MIN_MM`) is drawn as that exact straight line. Columns, fascias and mullions do not wobble, and circles keep their shape.
  - A run that bulges to one side of its chord is an arc, not wobble, and keeps its points. It counts as an arc when its mean deviation is at least 0.4 mm and at least half its largest deviation (`ARC_MIN_MM`, `ARC_SHARE`).
  - Without this, jaws, cheeks and domes were drawn as polygons.
- **Length test.** An open stroke must be at least *base* × (1 + (texture/4)²) × max(1, 1.5/strength) long. Only the curved share of a stroke counts toward its texture, so straight architecture is not penalised. Texture-heavy foliage and glass reflections therefore need very long strokes to survive.
- **Closed loops.** Windows, coffers and logo rings get no faintness penalty and twice the texture tolerance: *base* × (1 + (texture/8)²).
  - A loop is rejected as texture only for its *back-and-forth* turning (`LOOP_ZIGZAG_ONLY`). A circle turns one way all round, so it passes at any size. The old test counted all turning, so every ring of radius under 12.5 reference mm was dropped: pupils, nostrils, buttons.
  - A loop pays its texture in proportion to how much it zigzags, but always at least half of it (`LOOP_CALM_FLOOR`). On the evaluation set, eyes have texture 0.5–5 and knitwear loops 7–27.
  - That texture is divided by strength / 2 when the loop is stronger than twice the threshold (`LOOP_STRENGTH_REF`).
- **Stroke cap.** If an engine returns more than 380 × 2 / `marker_mm` strokes (`MAX_STROKES`; 760 for a 1 mm marker), the strokes with the lowest strength × √length are dropped. Closed shapes score ×1.5 (`LOOP_BONUS`). The cap keeps pen lifts, and so plot time, down on busy photos.
- **Sliver cleanup** (`ridges` only, `_sliver_cleanup`, after the cap). A closed loop narrower than 3.5 mm (`SLIVER_MM`) and at least 3× as long becomes its centreline, which a 2 mm marker would otherwise fill solid. A stroke that folds back on itself closer than 3.5 mm is drawn once along the midline, and a hooked end under 8 mm is removed. Open strokes in a box under 21 mm that turn more than π are dropped as doodles (`CURL_*`), and an open stroke whose ends are within 6 mm, one facing the other, is marked closed (`CLOSE_*`).
- **Edge filter.** After extraction, the pipeline drops any photo stroke that runs ≥ 80% of its length within 6 mm of the image edge. This is a safety net for a frame line the crop missed.

The base lengths, in board millimetres, are:

| Constant | Value | Used for |
|---|---|---|
| `MIN_STROKE_MM` | 25 | `ridges`: ridge centrelines and step edges |
| `D_MIN_STROKE_MM` | 22 | `ridges`: detail edges |
| `S_MIN_STROKE_MM` | 15 | `structure`: Canny strokes |
| `S_FINE_MIN_MM` | 22 | `structure`: FastLineDetector lines |
| `photo_min_stroke_mm` (config) | 12 | both engines: a final floor in the ink-budget step |

Every photo stroke carries a `polarity` tag. The report's `polarity_share` shows how much ink each channel contributed. On the entrance sample, for example, edges (step edges and detail edges together) give 88%, P1- (dark lines) 6% and P1+ (bright mullions and road bars) 6%.

## Vectoriser (`vectorize.py`)

`trace_skeleton` turns a 1-pixel skeleton into single strokes:

1. **Junctions.** Junction pixels are grouped into clusters, and the pixel runs between clusters are walked once each, so no pixel is drawn twice. Loops without junctions become closed strokes.
2. **Spurs.** Short side branches on junctions with three or more branches are removed, in 2 passes.
3. **Small loops first** (`loops_first=True`, photo branch only). Before pairing, cycles in the junction graph are closed. A run that leaves and re-enters the same junction becomes a closed loop, and so do two runs that join the same two junctions (a lens, or a window between two crossings). This keeps coffers and window panes as closed shapes.
4. **Pairing.** At each junction, the most-opposite pair of branches is joined first while the turn is under 50°. A plus sign becomes two straight strokes, and a corner stays one stroke.
5. **Gap bridging.** A KD-tree finds stroke ends that face each other within the bridge distance and angle, and ends that are very close at any angle, and joins them. With a gap-support map (photo branch only), an aligned bridge longer than the any-angle distance also needs evidence in the image: the map's mean along the gap must reach `gap_min`. A dashed road line is therefore not joined into one line.

Both options are off by default, so the graphic branch traces exactly as before.

`smooth_polyline` applies a Gaussian along the arc length. Closed paths wrap round, and open ends stay fixed. This removes the 8-neighbour staircase without the faceting that a Douglas-Peucker pass in pixels causes.

## Post-pass (`postprocess.py`, `pipeline.py`)

1. **Marker dedupe.** Strokes are rasterised, strongest first, at `marker_mm` on a 0.5 mm board grid. A stroke is dropped if more than `dedupe_overlap` of it lies on ink that is already there.
2. **Ink budget.** Strokes shorter than the branch minimum are dropped (`graphic_min_stroke_mm` / `photo_min_stroke_mm`). The rest are ranked by strength × √length × straightness and kept best-first while they fit the mode's budget: `graphic_ink_budget_m` (55 m) or `photo_ink_budget_m` (90 m). A stroke that does not fit is skipped, and a shorter, lower-ranked one may still fit. Each kept stroke carries its rank (0 = best) for the time cap.
3. **Board scale.** `scale_paths` uses the cropped dimensions.
4. **Simplify.** `simplify_mm` runs Douglas-Peucker at `simplify_mm`. Closed paths use `closed=True` and get their first point re-appended. Open-mode `approxPolyDP` silently drops the closing segment of a loop, which leaves a gap at every seam.
5. **Loop overlap.** Every closed loop re-draws its first `loop_overlap_mm`, so the pen-down point is inked twice.
6. **Order.** `sort_paths` uses a greedy nearest endpoint, allowing either direction, then 2-opt run reversal.
7. **Stroke joining** (`gcode_generation/joining.py`, `join_strokes`). Every stroke costs a travel move and four pen settles (about 0.6 s plus the move). Strokes are drawn as one where the pen-down connector would not show: it is at most `join_max_mm` (10 mm) long and adds at most `join_visible_mm` (0.5 mm) of ink off the lines that are drawn anyway, typically along a line between two strokes that end on it. A permanent marker shows every other connector, so those stay pen-up moves.
   - `chain_strokes` chains strokes end to end wherever such a connector exists (in any order, reversing strokes as needed), the chains are ordered, and `join_strokes` merges whatever ends up adjacent.
   - The time cap times the joined result, so joins buy strokes back, and connectors are checked only against ink that is kept.
   - On the evaluation set at 30 minutes, joining keeps 6 % more strokes on the entrance and 29 % more on the engraving. It is modest because the vectoriser already merges strokes at junctions. `connector_mm` is excluded from `coverage_efficiency`.
   - `simplify_mm` is 0.5 mm (half the marker, invisible). The firmware has no corner look-ahead: every polyline vertex starts and ends at `START_SPEED_MM_S`. Fewer vertices plot 3–11 % faster.
   - The firmware can keep speed through corners (`JUNCTION_LOOKAHEAD 1`, off until tested; see `hardware_setup.md`). `estimate_minutes` models it exactly when `motion.junction_deviation_mm` > 0: photos plot 8–13 % faster, logos 15–22 %. Busy photos still need the time cap at 30 minutes. Their pure drawing time at cruise speed is already about 25 minutes, because acceleration is low (Y moves the whole rail at 100 mm/s²) and segments are short.
8. **Time cap.** If the plot estimate is over `max_minutes` (30 in `machine.yaml`), the lowest-ranked strokes are dropped. A binary search finds the largest number of best-ranked strokes whose estimate, in the current drawing order, fits. That subset is re-sorted and checked again, and the search continues below it if re-sorting did not help. The cap is deterministic and always keeps the best stroke. The report's `time_cap` says whether it was applied, how many strokes it dropped and the estimate before it ran. At 30 minutes it trims the busy architecture photos (entrance, aerial view, street, crowd, night street) to about half their strokes; portraits, logos and the bridge fit uncut.
9. **G-code.** The program is generated, then checked by `assert_valid` for bounds, pen state, units and zero-length segments before any file is written.

## Tone layer (`tone.py`, `processing.tone`)

The outline engines draw where an image has lines and edges. Most of a photo is shading, though: a dark suit, a beard or a street in shadow comes out as an empty outline. The tone layer draws darkness as hatching, after the outlines.

1. **Darkness map.** Lab L on a 1 mm board grid, bilateral-smoothed twice (so tone areas end on the image's edges), contrast stretched between the 1st and 99th percentile (never more than 2×, so a flat grey photo stays grey). Regions bounded by colour steps (at least 20 × 20 mm) whose darkness varies by at most 0.06 take their mean darkness (`flat_regions`): uneven light on a flat fill (a phone photo of a print, a vignette) would otherwise cut its hatching off along a ragged line, while real shading (a ramp, a lit sphere) varies far more and keeps it.
2. **Hatch layers.** One layer per `tone_levels` threshold (0.40, 0.58, 0.76 of full black), each at its own `tone_angles_deg` (135°, 45°, 0°). Lines are `tone_spacing_mm` (4 mm) apart; one layer inks about marker / spacing of the board, and crossing layers build darker greys. Patches smaller than two spacings and runs shorter than 4 mm are dropped.
3. **Zigzags** (`tone_zigzag`). A run is joined to the run on the next line when the short connector stays inside the hatched area, so a patch plots as a few long zigzags instead of one pen lift per line.
4. **Portraits** shade only the person (the GrabCut mask the silhouette uses); the backdrop stays white.
5. **Fitting the time.** Ink is the limit: rich shading of a full-board portrait is 170–250 m of ink, and the plotter draws about 2.2 m per minute. Every setting (spacing × 1, 1.4, 2, and for graphics also 3: a flat logo fill hatched 12 mm apart reads as a clean pattern, busy photo hatching that sparse reads as noise; 3, 2 or 1 levels, the lightest dropped first; thresholds as set or raised by 0.12 or 0.2 for the darkest areas only) is hatched and timed. Among those that fit, the one whose plot best matches the image's darkness seen from a few metres (`Hatcher.fidelity`: correlation after a 6 mm blur, outline ink included) is drawn. A photo's outlines keep the time they need up to `(1 - tone_share)` of `max_minutes` (less 10 %); a graphic's outlines keep all they need (its lines are the content: on the benchmark, taking time from a dense line drawing for its fills cost more line accuracy than the fills gained). The tone takes what is left, and the outlines are capped to fit around it. When no setting fits, there is no tone and the outlines get the whole cap.

`tone: all` (default) shades photos and graphics; in a graphic only fills wider than 5 mm are hatched (thin lines are removed from the darkness map by a grey-level opening: they are the outlines' job), and line art such as engravings gets none. `photo` shades photos only; `off` turns it off. In a portrait the fit also chooses between shading only the person and shading the whole image, judged against the whole photo: a black backdrop that swallows a dark coat (Curie) is shaded rather than left white. The report's `tone` block gives the chosen setting, its minutes, ink and fidelity. Tone paths are layer `tone`; they are left out of `coverage_efficiency` (crossing hatches overlap on purpose).

## Quality gates

`quality_metrics` reports the numbers checked by `tests/test_pipeline.py`. `scripts/convert.py` prints a `WARNING:` line when the time, coverage or short-stroke gate fails, or when nothing is left to draw.

| Gate | Target |
|---|---|
| `coverage_efficiency` | ≥ 0.95. This is the inked area of a band 1.75 marker widths wide around every stroke (3.5 mm for a 2 mm marker), divided by the area if no stroke ran alongside another. Below 1 means doubled strokes. |
| `short_paths` | 0 strokes shorter than `short_path_mm` (2.5 marker widths) |
| `est_minutes` | ≤ `max_minutes` (30) |
| `outline_ink_m` | ≤ the mode's ink budget (55 m graphic, 90 m photo); `ink_m` adds the tone hatching on top |
| Photo path count | ≤ 400 × 2 / `marker_mm` |
| Photo `mean_stroke_mm` | ≥ 120 × `marker_mm` / 2 |

## Evaluation set

`samples/eval/` holds 14 public-domain / CC0 images. Their sources and licences are in `samples/eval/SOURCES.md`. The set has:

- six portraits: black-and-white and colour, with a range of skin tones;
- a street, a crowd, a night scene, a bridge and a stone wall;
- an engraving, a multi-colour seal and a multi-colour logo.

`scripts/evaluate.py` runs the pipeline over them and the four samples. For every image it writes a marker-width render, a source | drawing sheet and the metrics. `--set key=value` overrides the config, and `--compare RUN_A RUN_B` builds source | A | B sheets.

Judge every change on this set, by eye and by numbers.

## Benchmark against ideal drawings (`scripts/benchmark.py`)

The evaluation set shows what a change does; the benchmark says whether it got closer to the drawing that should come out.

- **Synthetic scenes** (`scripts/bench_scenes.py`) are painted from vector geometry, so their ideal drawing is known exactly: the centre lines of thin ink lines and the outlines of regions that differ by at least 12 dE. Fourteen scenes (line art, a house drawing, a flat badge, a word mark, a building in perspective, shaded spheres, a grey ramp with grey discs, a cartoon portrait, a landscape, a night skyline, patterns, silhouettes, comic panels, small text whose ideal is the letters' centre lines) and twelve degraded copies (noise, blur, JPEG, low contrast, inverted, "photo of the artwork") whose ideal is the clean scene's. The ideal is written as `<scene>_ideal.gcode` next to the plot.
- **Real photos** (the evaluation set and the samples) have no exact ideal and are scored on tone only.

Scores on the board at 1 px = 1 mm: `line_recall` (share of the ideal lines with plotted outline ink within 3 mm), `line_precision` (share of plotted outline ink within 3 mm of an ideal line), `line_f1`, `tone_corr` (correlation of plot and image darkness, both blurred by 6 mm: the drawing seen from a few metres) and `score` (mean of F1 and tone for synthetic scenes, tone for photos). `--compare RUN_A RUN_B` prints per-image and per-genre differences.

```powershell
python scripts/benchmark.py -o ../reports/bench/now                      # ~8 min, 4 processes
python scripts/benchmark.py -o ../reports/bench/notone --set processing.tone=off
python scripts/benchmark.py --compare ../reports/bench/notone ../reports/bench/now
```

Tone on line art with white lines on black (the inverted house, the night skyline) scores negative whatever the plot does: a marker on a white board can only add dark.

## Tuning order

1. **Wrong branch?** Set `mode` (or `--mode`) before changing anything else.
2. **Plot too long or too dense?** Lower `photo_ink_budget_m` or `graphic_ink_budget_m` (or pass `--budget-m`). The weakest, shortest and wiggliest strokes go first. `max_minutes` is a hard cap on top of that.
   **Too little detail in a photo?** Check whether the budget or the time cap is cutting strokes: compare `counts.after_dedupe` with `counts.after_budget`, and check `time_cap.applied` in the report. If neither is binding, the detectors are what limit the detail (see step 5).
3. **Doubled lines blobbing?** Raise `marker_mm` slightly, or lower `dedupe_overlap`.
4. **Graphic:**
   - Raise `graphic_thin_mm` if thin bands are drawn as two close outlines.
   - Lower it if bold strokes collapse to a single line.
   - Raise `graphic_min_stroke_mm` to drop more specks.
5. **Photo:**
   - Try `photo_method: structure` for straighter, more architectural strokes.
   - Raise `photo_min_stroke_mm` to drop short dashes.
   - Deeper changes are made through the constants at the top of `photo.py`. In order of effect, these are:
     - `T_HIGH` / `T_LOW`: ridge and edge detection thresholds.
     - `D_HIGH_PCT` / `D_LOW_PCT` and `D_MAG_FLOOR`: how much faint detail the detail source picks up.
     - `MIN_STROKE_MM`, `D_MIN_STROKE_MM` and `TEXTURE_REF`: the texture-gated length test.
     - `MAX_STROKES`: the stroke cap on busy photos.
     - `SURROUND_GAIN`: texture inhibition.
     - `BRIDGE_MM` and `GAP_SUPPORT`: stroke continuity.
6. **Check the result.** Look at `<name>_preview.png`, then render the G-code with `scripts/simulate.py --pen-width-mm 1` (your `marker_mm`) and check for areas where the marker would fill in. For a change to the engines, run `scripts/evaluate.py` before and after and compare the sheets.

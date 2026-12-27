# Plan: fine-tuning copisteria for handwritten manuscripts

## Where handwriting will actually break

The reader is two learned stages with a lot of geometry in between:

```
page → detector (270 classes + note attributes) → front end → tokens → evidence transformer → writer
```

- **Detector** (`models/small/v7_obj-recall-30m_best.pt`, arch `obj-recall-30m`, ~28.7M params): a stride-4 centre heatmap / candidate-verifier CNN trained on rendered PDMX pages. It outputs box, class, and note attributes (`staff_position`, `stem_dir`, `dots`, `grace`, `voice_slot`).
- **Evidence model** (`models/evidence-2m.pt`, `EvidenceNet`, 2.03M params): a 6-layer transformer over the detector's tokens. It cannot invent a symbol the detector did not produce; it reweights/reads realness, class, dots, position, voice, grace, alteration, tie, chord, tuplet, onset, clef/key/meter from context.
- **Front end** (`front.py`, `vision/page/staves.py`, `links.py`, `revise.py`) is hand-coded geometry: staff lines from ink, systems from braces/barlines, bars from aligned strokes, assignment by position.
- **Writer + Viterbi rhythm/accidental decoding** (`write.py`) is mostly music-notation logic and probably transfers better than the perception stages.

So the main domain gap for handwritten manuscripts is **upstream**: glyph shapes, pen thickness, broken/wavy staff lines, irregular barlines, strokes that are not symbols, and different staff spacing. Fine-tuning only `evidence-2m.pt` will help with contextual reading of noisy tokens, but not with missed/phantom symbols or systematically bad detector attributes. The right order is: detector first, then front end, then evidence model.

## Concrete plan

### 1. Make a small handwritten evaluation set first

Before training anything, run the pipeline on ~20–50 representative manuscript pages, inspect `<page>.reading.json` / detections, and separate errors into:

- detector misses / false positives,
- wrong class,
- wrong `staff_position` / dots / voice / stem,
- staff/system/bar segmentation failures in the front end,
- evidence-model / rhythm / pitch/accidental decoding errors.

That tells you which stage to attack. Also note that `train.py` splits validation by `zlib.crc32(source) % 50`, so use a stable **manuscript / scribe ID** as `source`, not the page filename, to avoid leaking pages of the same manuscript into train and validation.

### 2. Build handwritten training data in the existing label schema

The pipeline expects the labels JSON described in `ARCHITECTURE.md`:

```json
{"image": {"width": W, "height": H},
 "staff_space": 10.2,
 "elements": [{"type": "note", "subtype": "quarter", "bbox": [x,y,w,h],
               "staff_position": 3, "voice_slot": 1,
               "attrs": {"stem.dir": "up", "dots": 0, "grace": null},
               "src": {"part": "P1", "staff": 1, "system": 1, "measure": 1,
                       "mi": 1, "voice": 1, "pitch": "F4", "alter": 1,
                       "onset": "3/2", "dots": 1, "tie_start": true,
                       "tm": "3/2", "grace": false}}],
 "staves": [{"part": "P1", "staff": 1, "system": 1, "x0": ..., "x1": ...,
             "lines": [...], "clef": "G2", "key": 0, "time": "4/4"}]}
```

Important details from the code:

- `bbox` is `[x, y, w, h]`.
- `type` + `subtype` must map to one of the 270 classes in `models/yolo_v7_taxonomy.json` via `vocab.gt_class`.
- For `match.targets` to work, include `measure`, `clef`, `keySig`, `meterSig` elements with `src` too, plus `staves` with `part/staff/system`, `x0/x1`, `lines`, `clef/key/time`. The `src` fields (`part`, `staff`, `system`, `measure`, `mi`, `voice`, `pitch`, `alter`, `onset`, `dots`, `tie_start`, `tm`, `grace`) are what the evidence model learns from.
- `staff_position` is what the detector attribute head trains on; the evidence model's `pos` head can only correct it if the detector produced a position reading.
- If you only annotate boxes/classes for the detector, that is enough for detector training (`export.py`/`data.py` need boxes + attributes + staff polylines), but not enough for evidence-model training unless you also produce `src`.

Public starting points worth checking licenses on: **MUSCIMA++** (handwritten music symbol/staff annotations) and **CVC-MUSCIMA** (handwritten staff lines / writer variation). Neither is in the exact PDMX/PDMX-render schema, so you will need an adapter. For your own manuscripts, annotate in CVAT/LabelMe and convert to the schema above. A realistic target is a few dozen to a couple hundred pages initially, split by manuscript/writer.

### 3. Fine-tune the detector — the main lever

There is an important gap in the repo: **the detector training loop is not included**. `detector/small/` contains architectures, losses (`models.compute_loss`, `arch9.ObjRecall.loss`), dense-target rendering (`data.render_targets`), datasets (`CropDataset`), export utilities, and decoding, but no optimizer/trainer script (arch2 even mentions a missing `copisteria.detector.small.train`). You will need to write a small custom training loop using:

- `M.build(ck["arch"], ck["classes"])` with `ck["arch"] == "obj-recall-30m"`
- load weights from `ck["ema"]` (the detector checkpoint stores EMA weights, not `model`)
- `CropDataset` for 1024×1024 random crops and `render_targets` for targets
- `model.compute_loss(out, targets, attr_cls_mask)`
- validation with `M.decode` + `Detector._records`-style matching against labels
- checkpoint format compatible with `detect.py`: `{"ema": ..., "arch": ..., "classes": ..., "params": ..., "epoch": ..., "res": ...}`

Suggested training strategy:

- **Start from the existing 28.7M checkpoint** (and use `ema` as initialization).
- Mix handwritten crops with a replay share of synthetic rendered pages. If you only train on 50 handwritten pages, the model will overfit and lose printed-score accuracy.
- Use a low learning rate, e.g. `1e-4` to `3e-4`, AdamW, cosine schedule, bf16, gradient clipping. Stage it: first freeze the encoder trunk and fine-tune heads/verifier, then unfreeze everything at a lower LR.
- Be careful with BatchNorm: the checkpoint is EMA/eval weights. For small handwritten data, either keep BN running statistics frozen initially or use a low LR / BN recalibration.
- Add handwriting-oriented augmentation:
  - random pen strokes/blots. There is already an unused `scribble()` in `arch7.py` and a `ScribbleAug` variant designed exactly because “handwritten scans are full of [ink that is not a symbol]; the synthetic corpus is not”. Port that idea into the `obj-recall-30m` training input pipeline; ideally draw strokes mostly in background/blank regions so they do not obscure real labels.
  - elastic/affine warps, rotation, skew, variable line thickness / ink bleed, faded ink, paper texture, show-through, JPEG/noise, varying resolution/contrast.
  - simulate staff-line curvature if your manuscripts have it.
- Tune the detector at the same scale used at inference: `detect.py` scales pages so staff space is `TARGET_SP = 10.6 px`. Training crops should cover that scale and nearby scales (`scale=(0.8, 1.25)` in `CropDataset`).
- Validate with symbol-level precision/recall/F1 per family and class, plus attribute accuracy (`staff_position` exact and ±1, dots, voice, stem). Also check false-positive suppression on pen strokes and false-negative rate on noteheads/accidentals/rests.
- If data is very small, consider pseudo-labelling: run the current detector on unlabeled manuscript pages, correct the boxes/classes manually (active learning), and iterate. Do not train on uncorrected pseudo-labels for long, because the detector will reinforce its own handwriting mistakes.

A practical first milestone: get the detector to correctly find noteheads, rests, accidentals, bars, clefs/key/time, and staff positions on your manuscripts. Without that, the rest of the pipeline has nothing reliable to read.

### 4. Adapt the geometry / front end for handwriting

The front end has assumptions tuned on printed scans:

- `vision/page/staves.py` finds staff lines as long thin horizontal ink runs; handwritten staff lines can be wavy, slanted, broken, faint, or drawn freehand. If it fails, `front.py` falls back to measure-box chains, and `detect.py` may get the page scale wrong, which loses most symbols. A robust deskew/curvilinear staff tracker, or a learned staff-line segmentation model, would be valuable. MUSCIMA++ staff-line annotations can train one.
- `front.py` decides bars/systems from ink strokes and aligned barlines. Handwritten barlines may not span all staves or align neatly; system linking via `links.py` was fitted on renders. Validate each threshold and the `links` model on handwritten pages, and consider retraining the small logistic `links` model if you have system grouping labels.
- Check whether detected `measure` boxes are reliable enough to define staves/bars. If not, the detector may need an explicit barline/measure representation or the front end should rely more on staff geometry.
- The evidence model's `staffpos`, `nstaves`, `col`, geometry features (`features.py`) are in staff spaces and rely on correct staff spacing and bar columns; fixing structure is a prerequisite for downstream training.

### 5. Fine-tune the evidence model on manuscript tokens

Once the detector produces sensible handwritten detections, use the existing evidence-model training path:

1. Convert your handwritten pages into a tranche folder with `index.jsonl`, e.g.:

```json
{"image": "pages/tranche1/p0001.png", "labels": "pages/tranche1/p0001.labels.json"}
```

2. Make sure the detector used by `training/tokenize.py` is your fine-tuned checkpoint. It instantiates `Detector()` and respects `COPISTERIA_DETECTOR` via `paths.detector()`; for a path, the cache tag becomes the checkpoint stem. Delete stale `.dets.json` / `.cands.json` / `.feat.npy` files before re-tokenizing, otherwise `tokenize.detect` skips pages (`todo` checks `feat.npy` exists).

3. Tokenize:

```bash
COPISTERIA_DETECTOR=/path/to/handwritten_det.pt \
python -m copisteria.training.tokenize data/pages_handwritten data/tok
```

4. Fine-tune from the released model:

```bash
python -m copisteria.train --data data/tok_mixed \
  --out runs/evidence_handwritten \
  --steps <few thousand> --batch 24 --lr 1e-4 \
  --warmup 200 --init models/evidence-2m.pt
```

Mix handwritten tokenized pages with a replay share of the rendered PDMX token dataset so the model does not forget printed music. Keep the architecture/config matching the checkpoint; `train.py` allows `--init` with new `feat_`/`cand_`/refinement parameters, but the released checkpoint has `feat_dim=0` and no refinement pass.

Things worth trying beyond vanilla fine-tuning:

- **Increase corruption strength / change corruption for handwriting.** `train.corrupt` currently assumes detector noise patterns. Handwritten detectors may have lower confidence, systematic staff-position offsets, more ghost strokes, and more missed dots/accidentals. Add or tune corruptions to match your measured detector error distribution, while keeping targets fixed.
- **Use detector image features and sub-threshold candidates.** `Detector.run_array(..., cand_conf=0.01)` already produces FPN features and candidates, `tokenize.py` writes them, and `EvidenceNet` supports `feat_dim` plus `cand_emb` (zero-initialised so fine-tuning starts as the old model). The released model does not use them, but for handwriting they could help the evidence model recover missed symbols and disambiguate similar glyphs. This is a concrete extension supported by the code.
- **Refinement pass (`--refine 2`, `--fb 39`).** The architecture includes a second reading with duration/onset feedback, but the docs say it did not help overall on printed scores. It might help handwritten rhythm where bar arithmetic is inconsistent; try it as an experiment, not a default.
- **Check residual-prior behavior.** Because heads are `a_head * log P_detector + evidence`, a fine-tuned evidence model can override detector readings, but the prior scale is learned globally per head. Verify on validation that it isn't just becoming overconfident on the small handwritten set.

### 6. Evaluation and iteration loop

Track three levels separately:

1. **Detector:** precision/recall/F1 per class/family, note attribute accuracy, false positives on pen strokes, false negatives on noteheads.
2. **Front end:** staves/systems/bars correct, tokens assigned to the right staff/bar, staff-space estimate correct.
3. **End-to-end:** OMR-NED (already in `omrned.py`) or symbol/note error rate on held-out manuscripts, split by manuscript/writer. Also keep the printed benchmarks (quartets, Lieder, Polish) as a regression check after every fine-tuning round.

Then iterate: fix detector errors → retokenize → fine-tune evidence → fix structure issues → repeat. The detector is the bottleneck; the evidence model is best treated as the second-stage contextual corrector after the detector has been adapted.

One caveat: if “handwritten manuscripts” means **historical/early notation** (mensural notation, neumes, unmeasured chant) rather than handwritten modern staff notation, the 270-class taxonomy and the writer's rhythm/key/meter model do not cover it. In that case you would need to extend the class list, retrain the detector and evidence heads, and extend the writer; this codebase is currently aimed at modern staff notation.

## Heatmap visualization in the detection tool

### What map the deployed detector actually has

The deployed checkpoint uses architecture `obj-recall-30m` (`ObjRecall30M` in `detector/small/arch9.py`, derived from `PeakRelational` in `arch2.py`). Its forward pass returns:

- `out["obj"]`: `[B, 1, H/4, W/4]` raw **objectness logits** at stride 4 — `sigmoid` of this is the class-agnostic centre/objectness heatmap. This is the dense heatmap to show first.
- `out["reg"]`: dense box regression (width/height/offset) at the same stride.
- `out["f"]`: the stride-4 FPN feature map used for candidate RoIs.
- Then `decode_out` picks peaks from `obj`, runs the candidate verifier/transformer over them, and produces per-candidate class + background probabilities, refined boxes, attributes and the final detections in `out["reg"]`-derived boxes.

So for `obj-recall-30m` there is **one dense class-agnostic objectness heatmap**, not 270 dense class channels. A high objectness peak is a *proposal*; the second stage later decides its class or rejects it as background. The UI should make that distinction visible rather than implying the heatmap itself is the final class prediction.

A generic `CenterNet` (`cnet-flat` / `cnet-family`) instead has `out["hm"]` with `[B, n_cls, H/4, W/4]` class heatmaps. Design the exported format to support both: an `obj` map (single channel) and optionally per-class maps, but implement the deployed `obj` map first.

### Backend: extract the map without breaking existing callers

`Detector.run_array` currently runs the model under `torch.no_grad()` and immediately decodes detections; the model output `o` is discarded. Refactor `src/copisteria/detect.py`:

1. Add an internal helper (e.g. `_forward(arr)`) returning `(out, H, W, h2, w2, s)` where `H, W` are the padded model-input dimensions and `h2, w2` are the actual prepared image dimensions. Keep `run_array` behavior identical.
2. Add `run_array_with_maps(arr, s, conf=0.05)` (or `return_maps=True` on `run_array`) returning the usual detections plus heatmap data:
   - `obj = torch.sigmoid(out["obj"][0, 0].float()).cpu()` — shape `[H/4, W/4]`;
   - optionally `cls` maps if the model has `out["hm"]` instead of `out["obj"]`;
   - metadata: `stride=4`, `H, W`, `h2, w2`, scale `s`, page width/height, model input size / `imgsz`.
3. Mask out padding beyond `h2, w2` (the model input is padded to multiples of 32; heatmap cells in the padded border are not real page content).
4. Save the map in a compact file, e.g. `page.heatmap.npz` with:
   - `obj` (float16 probability map, and/or `candidate` peak scores),
   - `meta` JSON: `stride`, `scale`, `h2`, `w2`, `imgsz`, `page_w`, `page_h`, map names/class ids if per-class maps exist.
   Prefer raw grid data over an already-upscaled RGB image so the browser can change colormap/opacity/threshold and hover map values. The grid is small (e.g. 512×512 float16 is ~0.5 MB) and can be resized client-side.
5. In `src/tools/detector.py`, add `--heatmap PATH` (or `--maps PATH`). When present, run the map-returning path and save the `.npz`; include the map path in the detections JSON wrapper as an optional key (e.g. `"heatmap": "page.heatmap.npz"`), alongside `detection` and `input_path`. Keep the existing detection JSON schema and reader-cache compatibility unchanged.

Optional second-stage diagnostics (very useful for understanding proposals vs final detections):

- Extend `ObjRecall.decode_out` (or add a debug decode helper) to optionally return **all proposal peaks** before thresholding/NMS, with their objectness score, verifier class/background distribution, and final refined box.
- Store proposal peaks (`cy, cx`, objectness, final class id or `background`, score, box) in the `.npz`/detections wrapper. Then the UI can distinguish:
  - high objectness that became a real detection,
  - high objectness rejected by the verifier,
  - low objectness candidates that never mattered.
- If that is too invasive initially, derive proposal markers from the existing `decode` output at a low threshold (e.g. `thresh=0.03`) in a separate diagnostic run; the final detections remain the existing JSON.

### Frontend: overlay in `src/tools/visualizer.py`

The current visualizer serves `visualizer.html` with an `<img>` and an `<svg>` overlay, plus class checkboxes. Extend it minimally:

1. **Load the map**
   - `visualizer.py` accepts `--heatmap PATH`, or reads the optional `heatmap` path from the wrapper JSON; resolves relative paths beside the JSON; errors clearly if missing.
   - Serve the map via a Flask endpoint (e.g. `/heatmap` returning the `.npz` as raw binary or a pre-encoded 8-bit grayscale PNG) and pass metadata to the template. For convenience, an 8-bit encoding of probabilities (e.g. `round(p * 255)`) is enough for display; if hover should show exact values, also serve float16 or a 16-bit precision endpoint. Start with 8-bit for speed and acceptable display precision.
   - If no heatmap is supplied, the UI is unchanged.

2. **Draw the heatmap**
   - Add a `<canvas id="hm">` inside `#stage`, positioned exactly like `#ov` (absolute, full stage size, `image-rendering: pixelated` or smoothed depending on preference) **below the SVG boxes** so boxes remain visible and hoverable.
   - Set the canvas backing resolution to the heatmap grid (or page resolution) and its CSS size to the stage size; scale with the displayed image dimensions. Account for:
     - the detector `prepare()` scale `s = imgsz / max(page_w, page_h)`,
     - stride 4: cell `(cx, cy)` covers page pixels `[cx*4/s, cy*4/s]` to `[(cx+1)*4/s, (cy+1)*4/s]`,
     - the padded region `h2, w2` vs padded `H, W` (clear/mask cells whose centres lie outside the real page area).
   - Apply a colormap client-side using a small lookup table (e.g. `inferno`/`viridis`/`magma`; also a grayscale mode) and alpha from `p * opacity`. A canvas `ImageData` per cell resized to page size is simple; alternatively render to an offscreen canvas at grid size and let CSS scale it.
   - Verify alignment by overlaying detections: e.g. a heatmap peak should sit at the detection box centre (the box centre comes from the refined `reg` offset, so allow sub-cell/refinement difference).

3. **Controls in the side panel**
   - Heatmap toggle (default on if map present, or off to match old behavior — probably on is better when explicitly supplied).
   - Opacity slider (0–100%).
   - Colormap selector (`inferno`, `viridis`, `magma`, `gray`).
   - Optional threshold slider / min probability field; cells below threshold transparent.
   - Optional gamma/contrast slider or log scale, because objectness probabilities may be concentrated near 0 with sharp peaks.
   - Hover readout: when the cursor is over the image, show the heatmap probability at that page coordinate (and grid cell `(cx, cy)`) in the tooltip; keep existing box hover behavior overriding it.
   - Optional "show proposals" checkbox (if proposal metadata is exported): draw small markers/rings for proposal peaks, maybe colour-coded (accepted vs rejected), separate from the class boxes.

4. **Class filtering**
   - The existing per-class checkboxes filter the SVG boxes. The objectness map is class-agnostic, so it should not be filtered by class checkboxes; label it clearly as "objectness (all classes)".
   - If per-class heatmaps are later supported (`out["hm"]` models), add a class selector for the map and make it consistent with the checkbox state where practical.

### CLI and workflow

Proposed usage after implementation:

```bash
# detections + objectness/class heatmaps
python src/tools/detector.py page.png --out detections.json --heatmap page.heatmap.npz

# show boxes + heatmap overlay
python src/tools/visualizer.py detections.json --heatmap page.heatmap.npz
# or, with the map path recorded in detections.json:
python src/tools/visualizer.py detections.json
```

No new required dependency: use existing numpy/Pillow/torch for export; the browser canvas needs only standard JS. Flask stays optional as today (`pip install -e ".[tools]"`).

### The 270 class heatmaps: implemented approach

The deployed `obj-recall-30m` has no dense 270-channel head: class probabilities exist only at the verifier's
proposal peaks. The exporter therefore writes the **sparse verified per-class maps** from the exact candidates the
decoder considers, not a fabricated dense map:

1. `src/tools/detector.py --heatmap page.heatmap.npz` runs the detector and saves:
   - `obj`: dense objectness probability grid `[H/4, W/4]` (stride 4), masked to the valid page area;
   - `cand_cy`, `cand_cx`: proposal peak cells from the objectness map (the same `_peaks` search `decode_out` uses);
   - `cand_obj`: each proposal's objectness score;
   - `cand_cls_p`: the verifier's full posterior `[n, 270]` over classes (plus `cand_bg_p` for background), before thresholding/NMS;
   - `meta`: stride, H/W, prepared h2/w2, scale, classes, imgsz, page size.
2. In `src/tools/detector.py`, local helpers (`_forward`, `_candidate_probs`, `run_array_maps`) run the candidate
   verifier once over all proposal cells and return the softmax over classes + background. This is the same
   computation `decode_out` uses, exposed without discarding candidates. **No files under `src/copisteria/` are
   modified**: the tool uses the detector's existing public entry points (`Detector.prepare`, `Detector.run_array`,
   `Detector._records`, `Detector.model`, `Detector.M.decode`).
3. For a selected class `c`, its heatmap grid is built on demand in `visualizer.HeatmapMaps.grid("cls", c)`:
   value at proposal cell `(cy, cx)` = `objectness * P(class c | proposal)`, max-merged if several proposals share a
   cell. Zero elsewhere (there is no proposal there). `verified` is the max over all classes at each proposal.
   For dense-heatmap checkpoints (`out["hm"]` / softmax `dense` heads), the exporter writes `cls_dense [C,H/4,W/4]`
   and the same selector displays those directly.
4. The visualizer class selector lists all 270 classes (with previous/next buttons) and fetches only the selected
   class's PNG from `/heatmap/class/<idx>.png` on demand, so the page does not ship 270 full grids. The existing
   detection class checkboxes remain for the final boxes; the heatmap panel clearly labels objectness vs verified
   class maps.

This makes the visualization honest about what the architecture predicts while still letting every one of the 270
classes be inspected. It also sets up the natural next experiment: if a graded class head is added later, the
same `.npz`/UI path accepts dense class maps with no API change.

### Tests

- `tests/test_detect.py` or a new `test_heatmap.py`:
  - map extraction returns the expected grid shape (`ceil(H/32)*32 / 4` etc.) and probabilities in `[0, 1]`;
  - cells in padded borders are masked;
  - coordinate mapping: for a synthetic or test page, a detection's box centre maps back to the expected grid cell within stride/refinement tolerance;
  - map file round-trips metadata and can be loaded by the visualizer helper;
  - visualizer starts and serves `/heatmap/obj.png`, `/heatmap/verified.png`, and `/heatmap/class/<idx>.png` (404 outside range), and works without a map as before.
- Browser sanity check on the existing `tests/data`/`tmp` page: toggle opacity/colormap/threshold, hover for map value, switch classes with selector/prev-next, confirm boxes still filter by class and remain aligned after zooming/resizing the pane.

Implementation status: done entirely outside `src/copisteria/` (`src/tools/detector.py`, `src/tools/visualizer.py`,
template/css/js, `tests/test_heatmap.py`). Verified on a smoke page: objectness grid, 235 proposals × 270 classes,
and objectness/verified/class PNG endpoints render correctly. The visualizer's "hide all" also hides the SVG
overlay completely and respects class visibility even if clicked before the page image finishes loading.


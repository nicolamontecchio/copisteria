"""Run the copista symbol detector over a page image or selected pages of a PDF.

    python src/tools/detector.py page.png --out detections.json
    python src/tools/detector.py --pdf score.pdf --pages 1-4,7 --out out/score --heatmap

For an image, ``--out`` is one JSON file. For a PDF, it is an output directory containing a page image,
JSON and optional heatmap per page, plus ``manifest.json`` for the visualizer. The detector in use is the
default copista-28m, or the one COPISTERIA_DETECTOR names (see paths.detector).

Output format: a JSON object with two keys:

  detection    a list, one record per detection at confidence 0.05 and up (630 over the test page, a 1272 x 1759
               px Galuppi scan), in the detector's own order (not reading order). Every record has:
  input_path   the page the detections came from, absolute (so the file says what it is a reading of).

  cls    the class name, from the v7 taxonomy (models/yolo_v7_taxonomy.json, 270 classes): "note_half",
         "rest_quarter", "beam", "barLine_single", "measure", "clef_G2", "keySig_2f", "accid_natural", ...
  conf   the detection confidence, 3 decimals (this page: 0.062 to 1.0).
  xyxy   the box [x0, y0, x1, y1] in the page's own pixels (the model input scaled back), 1 decimal.
  bbox   the same box as [x, y, w, h], unrounded.

Notes and rests (the classes whose family is note or rest) carry the detector's attribute readings too, over all
five vocabularies of the taxonomy; "<na>" means that attribute does not apply to this symbol:

  attrs       each attribute's argmax value: {"staff_position": "6", "stem_dir": "down", "dots": "<na>",
              "grace": "<na>", "voice_slot": "1"}
  attr_p      the probability of that argmax, 4 decimals: {"staff_position": 0.9998, ...}
  attr_dist   for the vocabularies of at most 12 values (all but staff_position), the whole distribution over
              its values with p >= 0.005: {"stem_dir": {"down": 0.9999}, "dots": {"<na>": 1.0}, ...}

A record of each kind, from the test run:

  {"cls": "accid_natural", "conf": 1.0, "xyxy": [358.7, 876.2, 367.3, 903.8],
   "bbox": [358.728129196167, 876.208353250677, 8.532136743718922, 27.629678136652274]}

  {"cls": "note_half", "conf": 0.999, "xyxy": [215.7, 636.0, 228.8, 647.8], "bbox": [...],
   "attrs": {"staff_position": "6", "stem_dir": "down", "dots": "<na>", "grace": "<na>", "voice_slot": "1"},
   "attr_p": {"staff_position": 0.9998, "stem_dir": 0.9999, "dots": 1.0, "grace": 1.0, "voice_slot": 0.9997},
   "attr_dist": {"stem_dir": {"down": 0.9999}, "dots": {"<na>": 1.0}, "grace": {"<na>": 1.0},
                 "voice_slot": {"1": 0.9997}}}

The ``detection`` list alone is the format the reader caches beside a page (``<stem>.dets_v7_<imgsz>.json``), which
holds the list un-wrapped; saving this file's list under that name, from the same detector and size, lets
copisteria read from it. ``src/tools/visualizer.py`` draws these boxes over the page in the browser.

With ``--heatmap page.heatmap.npz`` the detector also saves its dense objectness heatmap (stride 4) and the gathered
verifier's class posteriors at every objectness proposal, which feed the visualizer's heatmap overlay and the 270
per-class heatmaps. The detections JSON then also records ``"heatmap": <absolute path>``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    import copisteria  # noqa: F401  (installed editable, per the README)
except ImportError:  # running from the repository without one
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from copisteria.detect import Detector, imgsz_for, measure_space, staff_space
from copisteria.vocab import family
from copisteria.vision.page.scan import from_pdf, from_png
from copisteria.vision.page.staves import find_staves

Detection = dict[str, Any]
ModelOutput = dict[str, torch.Tensor]


def parse_pages(spec: str | None, count: int) -> list[int]:
    """Parse 1-based page selections such as '1-4,7' (None means every page)."""
    if spec is None:
        return list(range(1, count + 1))
    pages: set[int] = set()
    try:
        for item in spec.split(","):
            match = re.fullmatch(r"\s*(\d+)(?:-(\d+))?\s*", item)
            if not match:
                raise ValueError
            first, last = int(match[1]), int(match[2] or match[1])
            if first < 1 or last < first or last > count:
                raise ValueError
            pages.update(range(first, last + 1))
    except ValueError:
        raise ValueError(
            f"invalid page selection {spec!r}; use numbers/ranges within 1-{count}"
        ) from None
    return sorted(pages)


def _pdf_prefix(pdf: Path) -> str:
    """Make a stable filename-safe prefix from the source PDF's stem."""
    return re.sub(r"[^A-Za-z0-9]+", "_", pdf.stem).strip("_")


def _pdf_page_stem(pdf: Path, page_no: int) -> str:
    """Return the common output stem for a 1-based PDF page number."""
    return f"{_pdf_prefix(pdf)}_p{page_no:03d}"


def pdf_page_count(pdf: Path) -> int:
    """Read page count with Poppler when present, otherwise Ghostscript."""
    pdfinfo = shutil.which("pdfinfo")
    if pdfinfo:
        result = subprocess.run(
            [pdfinfo, str(pdf)], check=True, capture_output=True, text=True
        )
        match = re.search(r"^Pages:\s+(\d+)\s*$", result.stdout, re.M)
        if match:
            return int(match[1])
    gs = shutil.which("gs")
    if not gs:
        raise RuntimeError("PDF input needs Ghostscript (gs) or Poppler utilities")
    literal = (
        str(pdf.resolve()).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    )
    cmd = [
        gs,
        "-q",
        "-dNODISPLAY",
        f"--permit-file-read={pdf.resolve()}",
        "-c",
        f"({literal}) (r) file runpdfbegin pdfpagecount = quit",
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return int(result.stdout.strip().splitlines()[-1])


@dataclass(slots=True)
class CandidateProbabilities:
    """Verifier outputs at n proposals.

    ``cy``, ``cx``, ``obj`` and ``bg_p`` are length-n vectors; ``cls_p`` is [n, class_count].
    Coordinates are integer cells and probabilities are floating-point tensors.
    """

    cy: torch.Tensor
    cx: torch.Tensor
    obj: torch.Tensor
    cls_p: torch.Tensor
    bg_p: torch.Tensor


@dataclass(slots=True)
class DetectorMaps:
    """Dense/proposal heatmaps and their page geometry.

    ``obj`` is float16 [H/stride, W/stride]. For proposal verifiers, ``cand_cy``, ``cand_cx``,
    ``cand_obj`` and ``cand_bg_p`` are length-n vectors, and ``cand_cls_p`` is float16 [n, C].
    Architectures with dense class predictions use ``cls_dense`` float16 [C, H/stride, W/stride].
    Missing optional maps are ``None``. ``metadata()`` and ``arrays()`` provide the JSON and NPZ
    components used by the visualizer.
    """

    stride: int
    H: int
    W: int
    h2: int
    w2: int
    scale: float
    classes: list[str]
    obj: np.ndarray | None = None
    cand_cy: np.ndarray | None = None
    cand_cx: np.ndarray | None = None
    cand_obj: np.ndarray | None = None
    cand_cls_p: np.ndarray | None = None
    cand_bg_p: np.ndarray | None = None
    cls_dense: np.ndarray | None = None

    def metadata(self) -> dict[str, Any]:
        """Return JSON-safe geometry and taxonomy metadata."""
        return {
            k: getattr(self, k)
            for k in ("stride", "H", "W", "h2", "w2", "scale", "classes")
        }

    def arrays(self) -> dict[str, np.ndarray]:
        """Return only the populated numeric maps for NPZ serialization."""
        names = (
            "obj",
            "cand_cy",
            "cand_cx",
            "cand_obj",
            "cand_cls_p",
            "cand_bg_p",
            "cls_dense",
        )
        return {
            name: value
            for name in names
            if isinstance((value := getattr(self, name)), np.ndarray)
        }


class BatchDetectionError(RuntimeError):
    """Raised after a PDF batch finishes when one or more pages could not be processed."""


def render_pdf_page(pdf: Path, page_no: int, pages_dir: Path) -> Path:
    """Use the scan extractor when available, with Ghostscript as a portable rasterizer fallback."""
    png = pages_dir / f"{_pdf_page_stem(pdf, page_no)}.png"
    if png.is_file():
        return png
    pages_dir.mkdir(parents=True, exist_ok=True)
    try:
        page = from_pdf(pdf, page_no, pages_dir)
        if page.path != png:
            shutil.copyfile(page.path, png)
        return png
    except FileNotFoundError as e:
        if "poppler-utils" not in str(e) and "pdfimages" not in str(e):
            raise
    gs = shutil.which("gs")
    if not gs:
        raise RuntimeError("PDF rendering needs Poppler utilities or Ghostscript (gs)")
    subprocess.run(
        [
            gs,
            "-q",
            "-dNOPAUSE",
            "-dBATCH",
            "-sDEVICE=pnggray",
            "-r300",
            f"-dFirstPage={page_no}",
            f"-dLastPage={page_no}",
            f"-sOutputFile={png}",
            str(pdf),
        ],
        check=True,
    )
    if not png.is_file():
        raise RuntimeError(f"Ghostscript did not render PDF page {page_no}")
    return png


def detect_pdf(
    pdf: Path,
    out: Path,
    page_spec: str | None,
    with_heatmaps: bool,
    force: bool = False,
) -> None:
    """Run the single-page detector over selected PDF pages and write a relative-path manifest."""
    if not pdf.is_file():
        raise FileNotFoundError(f"{pdf}: no such PDF")
    out.mkdir(parents=True, exist_ok=True)
    count = pdf_page_count(pdf)
    selected = parse_pages(page_spec, count)
    rows: list[dict[str, Any]] = []
    failures = 0
    for page_no in selected:
        stem = _pdf_page_stem(pdf, page_no)
        row = {
            "page": page_no,
            "image": f"pages/{stem}.png",
            "detections": f"{stem}.json",
        }
        if with_heatmaps:
            row["heatmap"] = f"{stem}.heatmap.npz"
        image_path = out / row["image"]
        det_path = out / row["detections"]
        hm_path = out / row["heatmap"] if with_heatmaps else None
        try:
            if force or not image_path.is_file():
                image_path = render_pdf_page(pdf, page_no, out / "pages")
            complete = det_path.is_file() and (hm_path is None or hm_path.is_file())
            if force or not complete:
                if hm_path:
                    (dets, maps), imgsz = detect(image_path, want_maps=True)
                    with Image.open(image_path) as im:
                        extra = {
                            "imgsz": imgsz,
                            "page_w": im.width,
                            "page_h": im.height,
                            "input_path": str(image_path.resolve()),
                        }
                    save_heatmaps(hm_path, maps, extra)
                    payload = {
                        "detection": dets,
                        "input_path": str(image_path.resolve()),
                        "heatmap": str(hm_path.resolve()),
                    }
                else:
                    dets, imgsz = detect(image_path)
                    payload = {
                        "detection": dets,
                        "input_path": str(image_path.resolve()),
                    }
                det_path.write_text(json.dumps(payload, indent=2))
                row["imgsz"], row["n_detections"] = imgsz, len(dets)
            else:
                payload = json.loads(det_path.read_text())
                row["n_detections"] = len(payload.get("detection", []))
            with Image.open(image_path) as im:
                row["width"], row["height"] = im.size
            row["error"] = None
            print(
                f"page {page_no}/{count}: {row['n_detections']} detections -> {det_path}",
                file=sys.stderr,
            )
        except Exception as e:
            failures += 1
            row["error"] = str(e)
            print(f"page {page_no}/{count}: ERROR: {e}", file=sys.stderr)
        rows.append(row)
        manifest = {
            "kind": "copisteria.detector.pages",
            "version": 1,
            "pdf": str(pdf.resolve()),
            "page_count": count,
            "pages": rows,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"processed {len(selected) - failures}/{len(selected)} selected pages ({count} total); "
        f"manifest: {out / 'manifest.json'}",
        file=sys.stderr,
    )
    if failures:
        raise BatchDetectionError(
            f"{failures} of {len(selected)} selected PDF pages failed; "
            f"see {out / 'manifest.json'}"
        )


def _forward(det: Detector, arr: np.ndarray) -> tuple[ModelOutput, int, int, int, int]:
    """Padded model input -> (model output, H, W, h2, w2), without touching copisteria.detect.Detector."""
    torch = det.torch
    h2, w2 = arr.shape
    H, W = math.ceil(h2 / 32) * 32, math.ceil(w2 / 32) * 32
    x = torch.ones(1, 1, H, W, device=det.device)
    x[0, 0, :h2, :w2] = torch.from_numpy(arr).to(det.device)
    with (
        torch.no_grad(),
        torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=det.device.startswith("cuda")
        ),
    ):
        o = det.model(x)
    return o, H, W, h2, w2


def _candidate_probs(
    det: Detector, o: ModelOutput, thresh: float = 0.03
) -> CandidateProbabilities:
    """Return proposal cells, objectness, class posteriors, and background posteriors."""
    m = det.model
    _, _, H, W = o["obj"].shape
    obj = torch.sigmoid(o["obj"][0, 0].float())
    pooled = F.max_pool2d(obj[None, None], 3, 1, 1)[0, 0]
    obj = obj * (pooled == obj)
    scores, idx = obj.reshape(-1).topk(min(m.k_infer, obj.numel()))
    keep = scores > thresh * 0.5
    scores, idx = scores[keep], idx[keep]
    if len(idx) == 0:
        return CandidateProbabilities(
            cy=torch.zeros(0, dtype=torch.long, device=obj.device),
            cx=torch.zeros(0, dtype=torch.long, device=obj.device),
            obj=torch.zeros(0, device=obj.device),
            cls_p=torch.zeros(0, m.n_cls, device=obj.device),
            bg_p=torch.zeros(0, device=obj.device),
        )
    cy, cx = idx // W, idx % W
    with torch.no_grad():
        cls_logit, _, _, _ = m._run(
            {k: v[:1] for k, v in o.items()},
            cy[None],
            cx[None],
            torch.zeros_like(cy)[None].bool(),
        )
        p = torch.softmax(cls_logit[0].float(), -1)
    return CandidateProbabilities(
        cy, cx, scores.float(), p[:, : m.n_cls].detach(), p[:, m.n_cls]
    )


def run_array_maps(
    det: Detector,
    arr: np.ndarray,
    s: float,
    conf: float = 0.05,
    map_thresh: float = 0.03,
) -> tuple[list[Detection], DetectorMaps]:
    """Return detections and the model's soft maps for one prepared page.

    Detections are decoded at ``conf`` and are in the same format as ``Detector.run_array``.
    The returned maps retain dense objectness and proposal class/background probabilities before
    detection thresholding/NMS, or dense class maps for architectures that provide them. Page
    scale and padded/prepared dimensions accompany the arrays for coordinate conversion.
    """
    o, H, W, h2, w2 = _forward(det, arr)
    dets = det._records(det.M.decode(det.model, o, thresh=conf)[0], s)
    maps = DetectorMaps(
        stride=getattr(det.model, "stride", 4),
        H=H,
        W=W,
        h2=h2,
        w2=w2,
        scale=float(s),
        classes=list(det.classes),
    )
    if "obj" in o and o["obj"] is not None:
        obj = torch.sigmoid(o["obj"][0, 0].float()).cpu().numpy().astype(np.float16)
        valid = np.zeros_like(obj, dtype=np.bool_)
        valid[: math.ceil(h2 / maps.stride), : math.ceil(w2 / maps.stride)] = True
        maps.obj = np.where(valid, obj, np.float16(0))
        if (
            hasattr(det.model, "_run")
            and hasattr(det.model, "n_cls")
            and hasattr(det.model, "k_infer")
        ):
            c = _candidate_probs(det, o, thresh=map_thresh)
            maps.cand_cy = c.cy.cpu().numpy().astype(np.int16)
            maps.cand_cx = c.cx.cpu().numpy().astype(np.int16)
            maps.cand_obj = c.obj.cpu().numpy().astype(np.float16)
            maps.cand_cls_p = c.cls_p.cpu().numpy().astype(np.float16)
            maps.cand_bg_p = c.bg_p.cpu().numpy().astype(np.float16)
    elif "hm" in o and o["hm"].shape[1] == len(det.classes):
        hm = torch.sigmoid(o["hm"][0].float()).cpu().numpy()
        maps.cls_dense = hm.astype(np.float16)
        maps.obj = hm.max(0).astype(np.float16)
    elif "dense" in o:
        p = torch.softmax(o["dense"][0].float(), 0).cpu().numpy()
        maps.cls_dense = p[: len(det.classes)].astype(np.float16)
        maps.obj = (1.0 - p[-1]).astype(np.float16)
    return dets, maps


@overload
def detect(
    png: Path, want_maps: Literal[False] = False
) -> tuple[list[Detection], int]: ...


@overload
def detect(
    png: Path, want_maps: Literal[True]
) -> tuple[tuple[list[Detection], DetectorMaps], int]: ...


def detect(
    png: Path, want_maps: bool = False
) -> tuple[list[Detection] | tuple[list[Detection], DetectorMaps], int]:
    """The page's detections, exactly as the reader's cache holds them, plus the input size they were read at.

    Same reading as ``copisteria.pipeline.detections`` on an uncached page: the staff space from the ink, checked
    against a first read at 2048 px, the page re-read at the size that puts that staff space at 10.6 px.
    With ``want_maps`` returns ``((detections, maps), imgsz)``; otherwise it returns
    ``(detections, imgsz)``. ``maps`` is a :class:`DetectorMaps` instance."""

    page = from_png(png)
    ink = find_staves(page.image()).spacing
    det = Detector()

    def run(arr, scale):
        if want_maps:
            return run_array_maps(det, arr, scale)
        return det.run_array(arr, scale)

    with Image.open(png) as im:
        arr, s = det.prepare(im, 2048)
        result = run(arr, s)
        dets = result[0] if want_maps else result
        imgsz = imgsz_for(
            staff_space(ink, measure_space(dets)), max(im.width, im.height)
        )
        if imgsz != 2048:
            arr, s = det.prepare(im, imgsz)
            result = run(arr, s)
        return result, imgsz


def save_heatmaps(path: Path, maps: DetectorMaps, extra: dict[str, Any]) -> None:
    """Write a run_array_maps result as a compressed .npz with its metadata as JSON under ``meta``."""
    meta = maps.metadata()
    meta.update(extra)
    np.savez_compressed(path, meta=json.dumps(meta), **maps.arrays())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Run the copista symbol detector over a page image and write its "
        "detections as JSON (the format of the reader's "
        "<stem>.dets_v7_<imgsz>.json cache)."
    )
    ap.add_argument("image", nargs="?", help="one page image")
    ap.add_argument("--pdf", help="run over selected pages of a PDF")
    ap.add_argument("--pages", help="PDF pages, e.g. 1-4,7 (default: all)")
    ap.add_argument(
        "--out", "-o", required=True, help="where to write the detections JSON"
    )
    ap.add_argument(
        "--heatmap",
        nargs="?",
        const=True,
        metavar="NPZ",
        help="write heatmaps; in PDF mode use --heatmap without a path",
    )
    ap.add_argument(
        "--force", action="store_true", help="rerun existing PDF page outputs"
    )
    a = ap.parse_args(argv)

    if bool(a.image) == bool(a.pdf):
        ap.error("provide exactly one page image or --pdf")
    if a.pdf:
        if a.heatmap not in (None, True):
            ap.error("PDF mode writes per-page heatmaps; use --heatmap without a path")
        try:
            detect_pdf(Path(a.pdf), Path(a.out), a.pages, a.heatmap is True, a.force)
        except BatchDetectionError as e:
            ap.exit(1, f"{ap.prog}: error: {e}\n")
        return
    if a.pages is not None or a.force or a.heatmap is True:
        ap.error(
            "--pages and --force require --pdf; --heatmap needs a path for image mode"
        )

    png = Path(a.image)
    out = Path(a.out)
    # the detector run is the slow part: fail on a bad output path before it, not after
    if out.is_dir():
        sys.exit(f"{out}: the output is a directory")
    if not out.parent.is_dir():
        sys.exit(f"{out.parent}: no such directory for the output file")
    hm = Path(a.heatmap) if a.heatmap else None
    if hm is not None:
        if hm.is_dir():
            sys.exit(f"{hm}: the output is a directory")
        if not hm.parent.is_dir():
            sys.exit(f"{hm.parent}: no such directory for the heatmap file")

    if hm is not None:
        (dets, maps), imgsz = detect(png, want_maps=True)
        with Image.open(png) as im:
            extra = {
                "imgsz": imgsz,
                "page_w": im.width,
                "page_h": im.height,
                "input_path": str(png.resolve()),
            }
        save_heatmaps(hm, maps, extra)
        payload = {
            "detection": dets,
            "input_path": str(png.resolve()),
            "heatmap": str(hm.resolve()),
        }
        ncand = len(maps.cand_obj) if maps.cand_obj is not None else 0
        obj_shape = maps.obj.shape if maps.obj is not None else ()
        print(
            f"heatmaps: objectness {obj_shape} + {ncand} proposals over "
            f"{len(maps.classes)} classes -> {hm}",
            file=sys.stderr,
        )
    else:
        dets, imgsz = detect(png)
        payload = {"detection": dets, "input_path": str(png.resolve())}
    out.write_text(json.dumps(payload, indent=2))
    fams = len({family(r["cls"]) for r in dets})
    print(
        f"{png.name}: {len(dets)} detections in {fams} families (read at {imgsz} px) -> {out}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()

"""Serve a detections JSON as a web page: the scanned image with every box overlaid, and a checkbox per class.

    python src/tools/visualizer.py detections.json [--port 5000]
    python src/tools/visualizer.py out/score/manifest.json [--port 5000]

Reads the file written by ``src/tools/detector.py``: the ``detection`` list of records and the ``input_path`` of
the page they came from (``--image`` overrides it when the page lives elsewhere; a bare reader-cache list, without
the wrapper, works too). Opens a flask server on 127.0.0.1 that shows the page with the box of every detection
drawn over it, in its class's colour, record i of the file being box i of the page, and opens it in the default
browser (webbrowser, from the standard library: nothing new to install). Hovering a box shows the class and the
detection confidence beside it. A side column lists the classes the file holds, one checkbox each (all checked to
start): only the boxes of the checked classes are drawn, so the overlay can be read class by class;
``show all`` / ``hide all`` toggle them together.

The web source is not in this file: ``templates/visualizer.html`` is the markup, rendered with the detections as
``DATA`` by flask's template engine, and ``static/visualizer.css`` and ``static/visualizer.js`` are the style and
the drawing, hover and checkbox logic (both beside this file, in the repository's ``src/tools/``). A box is drawn
in its class's colour, from ``COLORS`` at the top of this file.

With ``--heatmap NPZ`` (or a ``heatmap`` path recorded in the detections JSON by ``src/tools/detector.py --heatmap``)
the page also shows the detector's dense objectness map and, when the checkpoint has a gathered verifier, the
270 per-class heatmaps built from the verifier's posteriors at the proposal peaks. The maps are overlays on the page
with an opacity/colormap/threshold control and a selector for every class.

Needs flask: pip install -e ".[tools]".
"""

from __future__ import annotations

import argparse
import io
import json
import math
import socket
import sys
import threading
import time
import webbrowser
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from flask import Flask, Response, abort, render_template, request, send_file
except ImportError:
    Flask = Response = abort = render_template = request = send_file = None

try:
    import copisteria  # noqa: F401  (installed editable, per the README)
except ImportError:  # running from the repository without one
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from copisteria.vocab import CLASSES, family

HERE = Path(__file__).resolve().parent

# One colour per class family of the v7 taxonomy, spread over the colour wheel in the golden-ratio order and in
# two brightness levels so neighbours stay apart. Fixed by family name, so a family reads the same colour on
# every page and in every run of this visualizer.
FAM_COLORS = {
    "accid": "#f22424",
    "arpeg": "#113fad",
    "artic": "#9df224",
    "bTrem": "#ad119a",
    "barLine": "#24f2d0",
    "beam": "#ad6611",
    "breath": "#5824f2",
    "caesura": "#18ad11",
    "clef": "#f22469",
    "curve": "#1173ad",
    "dots": "#e1f224",
    "dynam": "#8d11ad",
    "ending": "#24f28b",
    "fTrem": "#ad3211",
    "fermata": "#2436f2",
    "flag": "#4cad11",
    "gliss": "#f224ae",
    "grpSym": "#11a7ad",
    "hairpin": "#f2be24",
    "keySig": "#5811ad",
    "mRest": "#24f246",
    "mRpt": "#ad1125",
    "measure": "#247bf2",
    "meterSig": "#80ad11",
    "mordent": "#f224f2",
    "multiRest": "#11ad7f",
    "multiRpt": "#f27924",
    "note": "#2411ad",
    "octave": "#47f224",
    "pedal": "#ad1159",
    "repeatMark": "#24c0f2",
    "rest": "#ada611",
    "spanEnd": "#ad24f2",
    "trill": "#11ad4b",
    "tuplet": "#f23524",
    "tupletBracket": "#1133ad",
    "tupletNum": "#8cf224",
}

# class -> colour for all 270 v7 classes, taken from the taxonomy before any page is read: a class wears its
# family's colour, so the two readings of one glyph (say a sharp and its accidental) share it.
COLORS = {c: FAM_COLORS[family(c)] for c in CLASSES}


def load(dets_json: Path):
    """(the detection records, the page image the file says it came from) of a detections JSON."""
    d = json.loads(dets_json.read_text())
    if isinstance(d, dict):
        return d["detection"], Path(d.get("input_path", ""))
    return d, None  # the bare reader-cache list: no path in it


def load_heatmap(path: Path):
    """Load a detector heatmap .npz -> (meta dict, maps dict of arrays)."""
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    maps = {k: z[k] for k in z.files if k != "meta"}
    return meta, maps


class HeatmapMaps:
    """Turn an exported detector heatmap .npz into grayscale grids (0..1) and PNG bytes.

    Works for both families the exporter supports:
      * dense per-class maps (`cls_dense`, [C, H, W]) from CenterNet / softmax detectors;
      * sparse proposal maps from the deployed `obj-recall-30m`: the verifier's class posterior `cand_cls_p`
        at each objectness peak, multiplied by the peak's objectness. A class grid has values only at proposal
        cells (which is what that architecture actually predicts).
    """

    def __init__(self, meta: dict, maps: dict):
        self.meta, self.maps = meta, maps
        self.stride = int(meta.get("stride", 4))
        self.H, self.W = int(meta["H"]), int(meta["W"])
        self.h2, self.w2 = int(meta["h2"]), int(meta["w2"])
        self.scale = float(meta.get("scale", 1.0))
        self.classes = list(meta.get("classes", []))
        self.ch = math.ceil(self.h2 / self.stride)
        self.cw = math.ceil(self.w2 / self.stride)
        self.has_dense = "cls_dense" in maps and maps["cls_dense"].shape[0] == len(
            self.classes
        )
        self.has_cands = "cand_cls_p" in maps
        # keep candidate peaks inside the valid, unpadded page area
        if self.has_cands:
            cy, cx = maps["cand_cy"].astype(np.int64), maps["cand_cx"].astype(np.int64)
            self.valid = (cy >= 0) & (cy < self.ch) & (cx >= 0) & (cx < self.cw)
        self._cache: dict = {}

    def grid(self, kind: str, cls: int = 0):
        """float32 [ch, cw] probability grid for 'obj', 'verified' or class index ``cls``."""
        key = (kind, cls)
        if key in self._cache:
            return self._cache[key]
        if kind == "obj":
            obj = self.maps["obj"]
            g = np.zeros((self.ch, self.cw), np.float32)
            h, w = min(self.ch, obj.shape[0]), min(self.cw, obj.shape[1])
            g[:h, :w] = obj[:h, :w]
        elif self.has_dense and kind in ("verified", "cls"):
            dense = self.maps["cls_dense"]
            if kind == "verified":
                g = dense.max(0)
            else:
                g = dense[cls]
            g = np.asarray(g[: self.ch, : self.cw], np.float32)
        elif self.has_cands and kind in ("verified", "cls"):
            g = np.zeros((self.ch, self.cw), np.float32)
            cy = self.maps["cand_cy"][self.valid].astype(np.int64)
            cx = self.maps["cand_cx"][self.valid].astype(np.int64)
            obj = self.maps["cand_obj"][self.valid].astype(np.float32)
            p = self.maps["cand_cls_p"][self.valid].astype(np.float32)
            if kind == "verified":
                val = obj * p.max(-1)
            else:
                val = obj * p[:, cls]
            np.maximum.at(g, (cy, cx), val)
        else:
            g = np.zeros((self.ch, self.cw), np.float32)
        self._cache[key] = g
        return g

    def png(self, kind: str, cls: int = 0) -> bytes:
        key = ("png", kind, cls)
        if key in self._cache:
            return self._cache[key]
        g = self.grid(kind, cls)
        u8 = np.clip(np.rint(g * 255.0), 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(u8, mode="L").save(buf, format="PNG")
        out = buf.getvalue()
        self._cache[key] = out
        return out

    def data(self) -> dict:
        """Metadata the browser needs to place the canvas and populate the class selector."""
        return {
            "classes": self.classes,
            "n_classes": len(self.classes),
            "stride": self.stride,
            "scale": self.scale,
            "cw": self.cw,
            "ch": self.ch,
            "h2": self.h2,
            "w2": self.w2,
            "page_w": self.meta.get("page_w"),
            "page_h": self.meta.get("page_h"),
            "has_dense": self.has_dense,
            "has_verified": bool(self.has_dense or self.has_cands),
            "n_cand": int(self.valid.sum()) if self.has_cands else 0,
        }


def open_browser(port: int, timeout: float = 15.0):
    """Open the page in the default browser (stdlib webbrowser) once the server accepts connections on ``port``."""

    def wait():
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            try:
                with socket.create_connection(("127.0.0.1", port), 0.5):
                    break
            except OSError:
                time.sleep(0.2)
        webbrowser.open(f"http://127.0.0.1:{port}/")

    threading.Thread(target=wait, daemon=True).start()


def main(argv=None):
    if Flask is None:
        sys.exit('the visualizer needs flask: pip install -e ".[tools]"')

    ap = argparse.ArgumentParser(
        description="Show a detections JSON (src/tools/detector.py's output) in the "
        "browser: the page with its boxes overlaid and a checkbox per class."
    )
    ap.add_argument("detections", help="the detections JSON to show")
    ap.add_argument("--image", help="the page image (default: the JSON's input_path)")
    ap.add_argument(
        "--heatmap",
        help="the .npz written by detector.py --heatmap (default: the path recorded in the JSON)",
    )
    ap.add_argument("--port", type=int, default=5000)
    a = ap.parse_args(argv)

    dj = Path(a.detections)
    if not dj.is_file():
        sys.exit(f"{dj}: no such file")
    raw = json.loads(dj.read_text())
    manifest = (
        raw
        if isinstance(raw, dict) and raw.get("kind") == "copisteria.detector.pages"
        else None
    )
    if manifest and (a.image or a.heatmap):
        ap.error(
            "--image/--heatmap are page-specific; use the paths recorded in the manifest"
        )
    page_rows = (
        sorted(manifest["pages"], key=lambda r: int(r["page"])) if manifest else []
    )
    usable_rows = [r for r in page_rows if not r.get("error") and r.get("detections")]
    page_by_no = {int(r["page"]): r for r in page_rows}
    default_page = int(usable_rows[0]["page"]) if usable_rows else 1

    def selected_page():
        if not manifest:
            return None
        try:
            number = int(request.args.get("page", default_page))
        except ValueError:
            abort(404)
        row = page_by_no.get(number)
        if row is None or row.get("error") or not row.get("detections"):
            abort(404)
        return row

    def resolve_entry_path(value):
        p = Path(value)
        return p.resolve() if p.is_absolute() else (dj.parent / p).resolve()

    def page_resources(row):
        if manifest:
            det_path = resolve_entry_path(row["detections"])
            recs, src = load(det_path)
            image_path = (
                resolve_entry_path(row.get("image", "")) if row.get("image") else src
            )
            hm_path = resolve_entry_path(row["heatmap"]) if row.get("heatmap") else None
        else:
            recs, src = load(dj)
            det_path = dj
            image_path = Path(a.image).resolve() if a.image else src
            if image_path is not None and not image_path.is_absolute():
                image_path = resolve_entry_path(image_path)
            hm_path = Path(a.heatmap).resolve() if a.heatmap else None
            if hm_path is None and isinstance(raw, dict) and raw.get("heatmap"):
                hp = Path(raw["heatmap"])
                hm_path = resolve_entry_path(hp)
        if image_path is None or not image_path.is_file():
            raise FileNotFoundError(f"{image_path}: page image not found")
        classes = sorted({r["cls"] for r in recs})
        cid = {c: i for i, c in enumerate(classes)}
        counts = Counter(r["cls"] for r in recs)
        data = {
            "syms": [[cid[r["cls"]], r["conf"]] + list(r["xyxy"]) for r in recs],
            "classes": classes,
            "counts": [counts[c] for c in classes],
            "cols": [COLORS[c] for c in classes],
        }
        hmaps = None
        if hm_path is not None:
            if not hm_path.is_file():
                raise FileNotFoundError(f"{hm_path}: no such heatmap file")
            meta, arrays = load_heatmap(hm_path)
            hmaps = HeatmapMaps(meta, arrays)
            data["heatmap"] = hmaps.data()
        return recs, image_path, hm_path, hmaps, data

    app = Flask(
        __name__,
        template_folder=str(HERE / "templates"),
        static_folder=str(HERE / "static"),
    )

    @app.route("/")
    def index():
        row = selected_page()
        recs, image_path, hm_path, hmaps, data = page_resources(row)
        page_no = int(row["page"]) if row else None
        nav_pages = (
            [{"page": int(r["page"]), "error": r.get("error")} for r in page_rows]
            if manifest
            else []
        )
        data["page_nav"] = (
            {
                "current": page_no,
                "pages": nav_pages,
                "manifest": str(dj.resolve()),
                "total": int(manifest.get("page_count", len(nav_pages))),
            }
            if manifest
            else None
        )
        available = [p["page"] for p in nav_pages if not p["error"]]
        page_i = available.index(page_no) if page_no in available else 0
        prev_page = available[page_i - 1] if page_i > 0 else None
        next_page = available[page_i + 1] if page_i + 1 < len(available) else None
        return render_template(
            "visualizer.html",
            title=image_path.name,
            n=len(recs),
            m=len(data["classes"]),
            data=data,
            page_no=page_no,
            prev_page=prev_page,
            next_page=next_page,
        )

    @app.route("/image")
    def img():
        _, image_path, _, _, _ = page_resources(selected_page())
        return send_file(image_path)

    @app.route("/heatmap/obj.png")
    def hm_obj():
        _, _, _, hmaps, _ = page_resources(selected_page())
        if hmaps is None:
            abort(404)
        return Response(hmaps.png("obj"), mimetype="image/png")

    @app.route("/heatmap/verified.png")
    def hm_verified():
        _, _, _, hmaps, _ = page_resources(selected_page())
        if hmaps is None or not hmaps.has_dense and not hmaps.has_cands:
            abort(404)
        return Response(hmaps.png("verified"), mimetype="image/png")

    @app.route("/heatmap/class/<int:cidx>.png")
    def hm_class(cidx):
        _, _, _, hmaps, _ = page_resources(selected_page())
        if (
            hmaps is None
            or cidx < 0
            or cidx >= len(hmaps.classes)
            or not hmaps.has_dense
            and not hmaps.has_cands
        ):
            abort(404)
        return Response(hmaps.png("cls", cidx), mimetype="image/png")

    if manifest:
        print(
            f"serving {len(usable_rows)} PDF pages from {dj} on http://127.0.0.1:{a.port}/",
            file=sys.stderr,
        )
    else:
        recs, image_path, hm_path, hmaps, _ = page_resources(None)
        extra = f", heatmap {hm_path.name}" if hmaps is not None else ""
        print(
            f"serving {dj.name} ({len(recs)} detections over {image_path.name}{extra}) "
            f"on http://127.0.0.1:{a.port}/",
            file=sys.stderr,
        )
    open_browser(a.port)
    app.run(host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()

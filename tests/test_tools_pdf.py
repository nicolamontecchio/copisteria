import json
import shutil
from pathlib import Path

import pytest

from tools import detector

PDF = Path(__file__).parent / "data" / "rotated.pdf"


def test_page_selection_parses_ranges_and_rejects_bad_values():
    assert detector.parse_pages("1-2,4,2", 4) == [1, 2, 4]
    assert detector.parse_pages(None, 3) == [1, 2, 3]
    with pytest.raises(ValueError):
        detector.parse_pages("0,2", 4)
    with pytest.raises(ValueError):
        detector.parse_pages("3-2", 4)


def test_pdf_page_count_and_ghostscript_render_fallback(tmp_path, monkeypatch):
    if not shutil.which("gs"):
        pytest.skip("Ghostscript is not installed")
    from copisteria.vision.page import scan
    monkeypatch.setattr(scan, "from_pdf", lambda *args: (_ for _ in ()).throw(
        FileNotFoundError("reading a PDF needs poppler-utils")))
    rendered = detector.render_pdf_page(PDF, 1, tmp_path / "pages")
    assert rendered.is_file()
    assert detector.pdf_page_count(PDF) == 4


def test_pdf_batch_writes_relative_manifest_and_skips_existing(tmp_path, monkeypatch):
    calls = []

    def fake_detect(path, want_maps=False):
        calls.append(path)
        return ([{"cls": "note_quarter", "conf": 0.9, "xyxy": [1, 2, 3, 4]}], 1024)

    monkeypatch.setattr(detector, "detect", fake_detect)
    monkeypatch.setattr(detector, "render_pdf_page",
                        lambda pdf, page, pages: _write_page(pages, pdf, page))
    out = tmp_path / "batch"
    assert detector.detect_pdf(PDF, out, "1,3", False) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert [r["page"] for r in manifest["pages"]] == [1, 3]
    assert manifest["pages"][0]["image"] == "pages/rotated_p001.png"
    assert (out / manifest["pages"][0]["detections"]).is_file()
    assert len(calls) == 2
    assert detector.detect_pdf(PDF, out, "1,3", False) == 0
    assert len(calls) == 2


def _write_page(pages, pdf, page):
    from PIL import Image
    pages.mkdir(parents=True, exist_ok=True)
    path = pages / f"{pdf.stem}_p{page:03d}.png"
    Image.new("L", (40, 60), 255).save(path)
    return path

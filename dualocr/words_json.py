"""The words of one image with their positions, as data for other programs.

Never loads the user's settings or calls the AI tie-breaker, and keeps the
Hugging Face library offline, so nothing leaves this computer.
"""
from __future__ import annotations

import os
from pathlib import Path


def read_words(path) -> dict:
    os.environ["HF_HUB_OFFLINE"] = "1"

    from . import ingest, prep
    from .engines import surya
    from .pipeline import PageWork, read_page
    from .structure import PICTURE_LABELS

    path = Path(path)
    if path.suffix.lower() not in ingest.IMAGE_EXT:
        raise ValueError(f"{path.name} is not an image")
    if ingest.count_pages([path]) != 1:
        raise ValueError(f"{path.name} has more than one page")
    img = next(ingest.load_pages([path])).image
    up, notes, rotate, skew = prep.prepare_measured(img)
    low_text = any("little printed text" in n for n in notes)
    surya_notes = [[]]
    pw = PageWork(0, path.name, up)
    pw.blocks = surya.ocr_pages([up], caps=[surya.MAX_TOKENS_LOW_TEXT if low_text else surya.MAX_TOKENS_PRINTED],
                                notes=surya_notes)[0]
    read_page(pw, 0.0)
    words = [{"text": sl.text, "confidence": round(sl.conf, 4),
              "box": [round(v, 1) for v in prep.box_before_prep(sl.bbox, up.size, img.size, rotate, skew)],
              "box_measured": sl.box_measured}
             for pb in sorted(pw.page_blocks, key=lambda b: b.block.order) if pb.block.label not in PICTURE_LABELS
             for sl in pb.slots if sl.bbox]
    return {"width": img.width, "height": img.height, "words": words, "notes": notes + surya_notes[0]}

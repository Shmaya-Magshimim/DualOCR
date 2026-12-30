"""The whole process: import -> turn upright -> Surya -> words -> structure ->
outputs, with progress reporting and cancellation."""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
from PIL import Image

from . import prep
from .config import HIGHLIGHT_THRESHOLDS, Settings
from .model import Block
from .structure import PageLayout, layout_page, numbering_report
from .words import PageBlock, block_slots, estimate_boxes

log = logging.getLogger("dualocr")


class Cancelled(Exception):
    pass


@dataclass
class PageWork:
    index: int
    source: str
    image: Image.Image                 # upright RGB
    blocks: List[Block] = field(default_factory=list)
    page_blocks: List[PageBlock] = field(default_factory=list)
    layout: Optional[PageLayout] = None
    notes: List[str] = field(default_factory=list)


@dataclass
class Progress:
    stage: str
    page: int = 0          # 1-based page currently worked on
    pages: int = 0
    fraction: float = 0.0  # 0..1 overall
    detail: str = ""


STAGE_WEIGHTS = [("prepare", 0.10), ("read", 0.80), ("check", 0.05), ("write", 0.05)]


def _overall(stage: str, frac: float) -> float:
    done = 0.0
    for name, w in STAGE_WEIGHTS:
        if name == stage:
            return done + w * max(0.0, min(1.0, frac))
        done += w
    return done


def read_page(pw: PageWork, threshold: float) -> None:
    """Surya's blocks -> words with boxes and flags -> paragraphs."""
    gray = np.asarray(pw.image.convert("L"))
    pw.page_blocks = []
    for k, b in enumerate(pw.blocks):
        slots = block_slots(b)
        estimate_boxes(slots, b.bbox, gray)
        for sl in slots:
            sl.status = "uncertain" if sl.conf < threshold else "ok"
        pw.page_blocks.append(PageBlock(b, slots, k))
    pw.layout = layout_page(pw.index, pw.page_blocks)


def page_text(pl: PageLayout) -> str:
    out = []
    for p in pl.paras:
        if p.kind == "picture" or not p.text:
            continue
        out.append(("# " if p.kind == "heading" else "") + p.text)
    return "\n".join(out)


def text_from_blocks(blocks: List[Block], image: Image.Image) -> str:
    """The text DualOCR writes for one page, from saved Surya output (evaluation)."""
    pw = PageWork(0, "", image, blocks)
    read_page(pw, 0.0)
    return page_text(pw.layout)


# ---------------------------------------------------------------- full run

def _unique(path: Path) -> Path:
    if not path.exists():
        return path
    k = 2
    while True:
        p = path.with_name(f"{path.stem} ({k}){path.suffix}")
        if not p.exists():
            return p
        k += 1


def _llm_pass(works: List[PageWork], settings: Settings, report: Callable, cancelled: Callable) -> int:
    from . import llm, rules as R
    key = llm.get_key(settings.llm_provider)
    if not key:
        return 0
    todo = []
    for pw in works:
        for ab in pw.page_blocks:
            for sl in ab.slots:
                if sl.status == "uncertain" and sl.bbox and sl.text:
                    todo.append((sl.conf, pw, sl))
    todo.sort(key=lambda x: x[0])
    todo = todo[: max(0, settings.llm_max_words)]
    done = 0
    for k, (_, pw, sl) in enumerate(todo):
        if cancelled and cancelled():
            raise Cancelled()
        if report:
            report(Progress("check", pw.index + 1, len(works), _overall("check", 0.5),
                            f"Asking the AI tie-breaker about word {k + 1} of {len(todo)}"))
        cands = list(sl.readings.get("_cands") or {sl.text: sl.conf})
        try:
            ans = llm.ask(settings.llm_provider, key, settings.llm_model,
                          llm.marked_crop(pw.image, sl.line_box or sl.bbox, sl.bbox), cands)
        except Exception as e:
            log.warning("tie-breaker failed: %s", e)
            continue
        if not ans:
            continue
        ans = R.norm(ans)
        sl.readings["llm"] = ans
        if ans in cands or ans == sl.text:
            sl.text, sl.conf, sl.status = ans, max(sl.conf, 0.9), "resolved"
            sl.reason = "confirmed by AI tie-breaker"
            done += 1
    return done


def process(paths, settings: Optional[Settings] = None, out_dir: Optional[Path] = None,
            report: Callable = None, cancelled: Callable = None, out_path: Optional[str] = None) -> dict:
    """Run everything and write the outputs. Returns paths and statistics."""
    from . import docx_writer, ingest
    from . import report as rep_mod
    from .engines import surya as SU

    settings = settings or Settings.load()
    t0 = time.time()
    paths = [Path(p) for p in paths]
    total = ingest.count_pages(paths)

    def say(stage, page, frac, detail):
        if report:
            report(Progress(stage, page, total, _overall(stage, frac), detail))

    def check():
        if cancelled and cancelled():
            raise Cancelled()

    # 1. prepare pages
    works: List[PageWork] = []
    for p in ingest.load_pages(paths):
        check()
        say("prepare", p.index + 1, p.index / max(1, total), f"Page {p.index + 1} of {total}: turning upright")
        up, notes, _rot = prep.prepare(p.image, settings.languages)
        works.append(PageWork(p.index, p.source, up, notes=list(p.notes) + notes))
    total = len(works)
    if not works:
        raise ValueError("No pages found in the selected files.")

    # 2. read with Surya
    say("read", 1, 0.0, f"Starting Surya (page 1 of {total})")

    def page_done(k):
        check()
        say("read", k, k / total, f"Surya has read {k} of {total} pages")
    caps = [SU.MAX_TOKENS_LOW_TEXT if any("little printed text" in n for n in pw.notes)
            else SU.MAX_TOKENS_PRINTED for pw in works]
    su_notes = [[] for _ in works]
    for pw, blocks, extra in zip(works, SU.ocr_pages([pw.image for pw in works], on_page=page_done, caps=caps,
                                                     notes=su_notes), su_notes):
        pw.blocks = blocks
        pw.notes.extend(extra)
    check()

    # 3. words, flags, structure
    threshold = HIGHLIGHT_THRESHOLDS.get(settings.highlight_level, HIGHLIGHT_THRESHOLDS["rare"])
    for n, pw in enumerate(works):
        read_page(pw, threshold)
        say("check", n + 1, (n + 1) / total * 0.5, f"Page {n + 1} of {total} checked")
    llm_fixed = 0
    if settings.llm_enabled:
        llm_fixed = _llm_pass(works, settings, report, cancelled)
    layouts = [pw.layout for pw in works]
    numbering = numbering_report(layouts)

    # 4. write outputs
    check()
    say("write", total, 0.1, "Writing the Word document")
    first = paths[0]
    if out_path:
        # the name the user typed in the Save panel (it already asked about replacing)
        target = Path(out_path).expanduser()
        if target.suffix.lower() != ".docx":
            target = target.with_name(target.name + ".docx")
        out_dir, stem = target.parent, target.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        named = lambda p: p          # noqa: E731  (overwrite: the user chose this name)
    else:
        out_dir = Path(out_dir or settings.output_dir or first.parent)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = first.stem + (f" +{len(paths) - 1}" if len(paths) > 1 else "")
        named = _unique
    out = {"docx": str(named(out_dir / f"{stem}.docx"))}
    images = [pw.image for pw in works]
    docx_writer.write_docx(out["docx"], layouts, images, title=stem, review=settings.review_highlights,
                           include_pictures=settings.include_pictures)
    if settings.write_txt:
        out["txt"] = str(named(out_dir / f"{stem}.txt"))
        docx_writer.write_txt(out["txt"], layouts)
    seconds = time.time() - t0
    if settings.write_report:
        say("write", total, 0.6, "Writing the review report")
        out["report"] = str(named(out_dir / f"{stem} - OCR report.html"))
        stats = rep_mod.write_report(out["report"], layouts, images, [p.name for p in paths], seconds, numbering,
                                     {pw.index: pw.notes for pw in works},
                                     "AI tie-breaker on" if settings.llm_enabled else "")
    else:
        stats = {}
    stats["llm_fixed"] = llm_fixed
    # keep everything needed to review and fix flagged words later
    try:
        from . import review as RV
        from .config import DATA
        rdir = DATA / "reviews" / (time.strftime("%Y%m%d-%H%M%S-") + re.sub(r"[^\w.-]+", "_", stem)[:60])
        out["review"] = str(RV.save(rdir, layouts, images, {
            "inputs": [str(p) for p in paths], "outputs": dict(out), "title": stem,
            "include_pictures": settings.include_pictures, "stats": stats, "numbering": numbering}))
    except Exception as e:  # reviewing is a convenience; never fail the job over it
        log.warning("could not save review data: %s", e)
    say("write", total, 1.0, "Done")
    return {"outputs": out, "stats": stats, "numbering": numbering, "pages": total,
            "seconds": round(time.time() - t0, 1)}

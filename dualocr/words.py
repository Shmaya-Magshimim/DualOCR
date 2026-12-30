"""Surya's words as the document text: one Slot per word, with Surya's own
confidence, the other letters it considered, bold/underline, and a box on the
page estimated from the ink inside Surya's block."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np

from . import rules as R
from .model import Block

_INVIS = re.compile(r"[‎‏‪-‮⁦-⁩]")


@dataclass
class Slot:
    surya: Optional[str] = None      # the word as Surya wrote it
    text: str = ""                   # the word in the document
    conf: float = 1.0                # Surya's probability for its least sure letter
    status: str = ""                 # ok | uncertain | resolved | reviewed
    bbox: Optional[tuple] = None
    line: int = 0                    # line index inside the Surya block
    alts: list = field(default_factory=list)     # [(letter index, [(letter, prob)])]
    readings: dict = field(default_factory=dict)
    reason: str = ""
    bold: bool = False
    underline: bool = False
    line_box: Optional[tuple] = None
    box_measured: bool = False       # box edges are real gaps in the print, not an estimate


@dataclass
class PageBlock:
    block: Block
    slots: List[Slot]
    index: int


def clean_word(w: str, line_script: str) -> str:
    t = R.norm(_INVIS.sub("", w))
    if line_script == "en":
        t = R.fix_bidi_punct(t, "en")
    return R.hard_fixes(t, line_script)


def line_script(words: List[str]) -> str:
    he = sum(1 for w in words if R.script_of(w) == "he")
    en = sum(1 for w in words if R.script_of(w) == "en")
    return "he" if he >= en else "en"


def alternatives(word: str, alts: list, ls: str) -> Dict[str, float]:
    """Words that differ from Surya's in one letter Surya also considered."""
    out: Dict[str, float] = {}
    for pos, opts in alts or []:
        for tok, p in opts:
            if p < 0.05 or len(tok) != 1 or not tok.isalpha() or pos >= len(word) or not word[pos].isalpha() \
                    or tok == word[pos]:
                continue
            v = clean_word(word[:pos] + tok + word[pos + 1:], ls)
            out[v] = max(out.get(v, 0.0), float(p))
    return out


def block_slots(block: Block) -> List[Slot]:
    from .engines.surya import html_token_styles

    probs = block.token_probs or []
    tokens = block.text.split()
    st = html_token_styles(block.html or "")
    styles = [(b, u) for _, b, u in st] if [x[0] for x in st] == tokens else []
    slots, k = [], 0
    for li, line in enumerate(block.text.split("\n")):
        words = line.split()
        ls = line_script(words)
        for w in words:
            info = probs[k] if k < len(probs) else None
            bold, und = styles[k] if k < len(styles) else (False, False)
            k += 1
            text = clean_word(w, ls)
            if not text:
                continue
            p = info[1] if info and info[1] is not None else block.conf
            sl = Slot(surya=w, text=text, conf=float(p), line=li, bold=bold, underline=und,
                      alts=list(info[2]) if info and len(info) > 2 and info[2] else [])
            cands = alternatives(w, sl.alts, ls)
            if cands:
                sl.readings["_cands"] = {text: round(sl.conf, 3), **{c: round(v, 3) for c, v in cands.items()
                                                                       if c != text}}
            slots.append(sl)
    return slots


# ---------------------------------------------------------------- word boxes

def _runs(mask: np.ndarray) -> List[list]:
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append([start, i])
            start = None
    if start is not None:
        out.append([start, len(mask)])
    return out


def _text_lines(ink: np.ndarray) -> List[list]:
    """Row bands of ink, with thin bands (vowel points, underlines) merged
    into the line next to them."""
    bands = _runs(ink.sum(axis=1) > max(1, 0.005 * ink.shape[1]))
    if not bands:
        return []
    med = float(np.median([b - a for a, b in bands]))
    merged = True
    while merged and len(bands) > 1:
        merged = False
        for i, (a, b) in enumerate(bands):
            if b - a >= 0.45 * med:
                continue
            gap_up = a - bands[i - 1][1] if i > 0 else 1e9
            gap_dn = bands[i + 1][0] - b if i + 1 < len(bands) else 1e9
            j = i - 1 if gap_up <= gap_dn else i + 1
            lo, hi = min(i, j), max(i, j)
            bands[lo] = [bands[lo][0], bands[hi][1]]
            del bands[hi]
            merged = True
            break
    return bands


_NARROW, _WIDE = set("iljIftr1.,:;'|!()[]-\"וינזןג׳״"), set("mwMW@%")


def _units(word: str) -> float:
    """Rough printed width of a word, in average letters."""
    return sum(0.55 if c in _NARROW else 1.5 if c in _WIDE else 1.25 if c.isupper() else 1.0 for c in word)


def _spread(sizes: List[float], total: float) -> List[tuple]:
    """Split [0, total] in proportion to the word sizes, with a space between."""
    s = sum(sizes) + 0.5 * (len(sizes) - 1) or 1.0
    out, pos = [], 0.0
    for n in sizes:
        out.append((total * pos / s, total * (pos + n) / s))
        pos += n + 0.5
    return out


def _fit(sizes: List[float], segs: List[tuple], height: int) -> tuple:
    """Match words to the pieces of ink on one line, both in reading order:
    split at the widest gaps, then check that every word gets a believable
    width. Returns (misfit, spans, measured)."""
    n = len(sizes)
    total = max(e for _, e in segs)
    best = (4.0, _spread(sizes, total), False)
    for skip in (0, 1):                     # 1: a checkbox or bullet Surya left out
        part = segs[skip:]
        if len(part) < n:
            break
        gaps = [part[k + 1][0] - part[k][1] for k in range(len(part) - 1)]
        cuts = sorted(sorted(range(len(gaps)), key=lambda k: -gaps[k])[:n - 1])
        starts, ends = [0] + [k + 1 for k in cuts], cuts + [len(part) - 1]
        spans = [(part[a][0], part[b][1]) for a, b in zip(starts, ends)]
        scale = np.array([e - s for s, e in spans]) / np.array(sizes)
        mid = float(np.median(scale))
        off = np.abs(np.log(scale / mid))
        chosen = min((gaps[k] for k in cuts), default=0.35 * height)
        rest = max((g for k, g in enumerate(gaps) if k not in cuts), default=0)
        if skip and segs[1][0] - segs[0][1] < 0.6 * chosen:
            continue
        clear = bool(chosen >= 1.15 * rest and off.max() < np.log(1.9) and 0.2 < mid / height < 1.2)
        cost = float(np.mean(np.minimum(off, 2) ** 2)) + (0 if clear else 1.0) + 0.1 * skip
        if cost < best[0]:
            best = (cost, spans, clear)
    return best


def _printed_lines(crop: np.ndarray) -> List[tuple]:
    """(top, bottom, left, right, column has ink) for each printed line."""
    _, ink = cv2.threshold(crop, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    out = []
    for a, b in _text_lines(ink):
        band = ink[a:b]
        if band.mean() > 0.5:               # light text on a dark bar
            m = max(2, (b - a) // 12)
            _, band = cv2.threshold(crop[a + m:b - m, m:-m], 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU) \
                if b - a > 4 * m and crop.shape[1] > 4 * m else (0, band)
            band = np.pad(band, ((m, m), (m, m))) if band.shape[0] != b - a else band
            rows = np.flatnonzero(band.any(axis=1))
            if not rows.size:
                continue
            band, a, b = band[rows[0]:rows[-1] + 1], a + int(rows[0]), a + int(rows[-1]) + 1
        cols = band.any(axis=0)
        xs = np.flatnonzero(cols)
        if xs.size:
            out.append((a, b, int(xs[0]), int(xs[-1]) + 1, cols))
    return out


def _segments(line: tuple, rtl: bool) -> List[tuple]:
    """The line's pieces of ink in reading order, from its reading-side edge."""
    _, _, left, right, cols = line
    segs = [tuple(r) for r in _runs(cols[left:right])]
    return [(right - left - e, right - left - s) for s, e in reversed(segs)] if rtl else segs


def _split_over_lines(sizes: List[float], segs: List[list], heights: List[int]) -> List[int]:
    """How many words each printed line holds: near what the lengths suggest,
    adjusted so that the words fit the gaps on every line."""
    widths = np.array([max(e for _, e in s) for s in segs], dtype=float)
    edges = np.cumsum(widths) / widths.sum()
    mids = (np.cumsum(np.array(sizes) + 0.5) - np.array(sizes) / 2) / (sum(sizes) + 0.5 * len(sizes))
    guess = [int(np.searchsorted(mids, e)) for e in edges]
    n = len(sizes)
    states = {0: (0.0, [])}
    for k, seg in enumerate(segs):
        ends = [n] if k == len(segs) - 1 else range(max(0, guess[k] - 3), min(n, guess[k] + 3) + 1)
        nxt = {}
        for start, (cost, counts) in states.items():
            for end in ends:
                if end < start:
                    continue
                c = cost + (_fit(sizes[start:end], seg, heights[k])[0] if end > start else 2.0)
                if end not in nxt or c < nxt[end][0]:
                    nxt[end] = (c, counts + [end - start])
        states = nxt
    return states[n][1]


def estimate_boxes(slots: List[Slot], bbox: tuple, gray: np.ndarray) -> None:
    """Surya gives one box per block. Find the printed lines and word gaps
    inside it and give each word the box at its place in that order."""
    if not slots:
        return
    H, W = gray.shape
    x0, y0 = max(0, int(bbox[0])), max(0, int(bbox[1]))
    x1, y1 = min(W, int(np.ceil(bbox[2]))), min(H, int(np.ceil(bbox[3])))
    crop = gray[y0:y1, x0:x1]
    lines = _printed_lines(crop) if crop.size and crop.min() < crop.max() else []
    if not lines:
        for sl in slots:
            sl.bbox = sl.line_box = (float(x0), float(y0), float(x1), float(y1))
        return
    rtl = line_script([sl.text for sl in slots]) == "he"
    surya_lines = sorted({sl.line for sl in slots})
    if len(surya_lines) == len(lines):
        groups = [[sl for sl in slots if sl.line == li] for li in surya_lines]
    else:
        counts = _split_over_lines([_units(sl.text) for sl in slots], [_segments(ln, rtl) for ln in lines],
                                   [ln[1] - ln[0] for ln in lines])
        at = np.cumsum([0] + counts)
        groups = [slots[at[k]:at[k + 1]] for k in range(len(lines))]
    for line, group in zip(lines, groups):
        if not group:
            continue
        a, b, left, right, _ = line
        rtl = line_script([sl.text for sl in group]) == "he"
        _, spans, measured = _fit([_units(sl.text) for sl in group], _segments(line, rtl), b - a)
        for sl, (s, e) in zip(group, spans):
            if rtl:
                s, e = right - left - e, right - left - s
            sl.bbox = (x0 + left + s, y0 + a, x0 + left + e, y0 + b)
            sl.line_box = (x0 + left, y0 + a, x0 + right, y0 + b)
            sl.box_measured = measured

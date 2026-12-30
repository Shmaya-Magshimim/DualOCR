"""Fast unit tests (no OCR engines needed)."""
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dualocr import evaluate as E, rules as R  # noqa: E402
from dualocr.align import align_tokens, split_scripts  # noqa: E402
from dualocr.model import Block  # noqa: E402
from dualocr.structure import Para, PageLayout  # noqa: E402
from dualocr.words import PageBlock, Slot, block_slots, estimate_boxes  # noqa: E402


# ---------------------------------------------------------------- alignment
def test_align_one_to_one():
    assert align_tokens(["שלום", "עולם"], ["שלום", "עולם"]) == [([0], [0]), ([1], [1])]


def test_align_glued_words():
    pairs = align_tokens(["זהו", "ביטוי", "למדינת", "ישראל"], ["זהוביטוילמדינת", "ישראל"])
    assert pairs[0] == ([0, 1, 2], [0])


def test_align_missing_word():
    pairs = align_tokens(["a", "b", "c"], ["a", "c"])
    assert ([1], []) in pairs


def test_align_cross_script_pairs_same_word():
    # Surya "מן" vs Tesseract "in" are one word read in two scripts
    pairs = align_tokens(["the", "מן,", "fell"], ["the", "in,", "fell"])
    assert ([1], [1]) in pairs


def test_split_scripts():
    assert split_scripts("Pesukim:ו-ט") == ["Pesukim", ":ו-ט"]
    assert split_scripts("מן-Manna") == ["מן-Manna"]
    assert split_scripts("פרק") == ["פרק"]


# ---------------------------------------------------------------- rules
def test_year_fix():
    assert R.year_fix('חשכ"ב') == 'תשכ"ב'
    assert R.year_fix('בחש"ח') == 'בתש"ח'
    assert R.year_fix("חשבון") is None
    assert R.year_fix('תש"י') is None


def test_bidi_punct_in_english_line():
    assert R.fix_bidi_punct(",מן", "en") == "מן,"
    assert R.fix_bidi_punct(':ל"ג', "en") == 'ל"ג:'
    assert R.fix_bidi_punct("-בקצה", "en") == "בקצה-"
    assert R.fix_bidi_punct(",word", "en") == ",word"      # English token untouched
    assert R.fix_bidi_punct(",מן", "he") == ",מן"          # only in left-to-right lines


def test_unmirror_parens():
    assert R.unmirror_parens(")1959(", "he") == "(1959)"
    assert R.unmirror_parens("(1959)", "he") == "(1959)"


# ---------------------------------------------------------------- scoring
def test_unbalanced_bracket_is_not_a_note():
    # a stray "[" read by an engine must not swallow the rest of the page
    assert E.normalize("בסיס 27[ לבן בין") == "בסיס 27[ לבן בין"
    assert E.normalize("טקסט [הערה] סוף") == "טקסט סוף"


def test_score_counts_all_error_types():
    s = E.score("a b c d", "a x c d e")
    assert s.n == 4 and s.word_errors == 2


# ---------------------------------------------------------------- docx
def _slot(text, status="ok"):
    return Slot(surya=text, text=text, status=status, conf=0.99 if status == "ok" else 0.4)


def test_docx_rtl_mixed_and_flags(tmp_path):
    from docx import Document
    from docx.oxml.ns import qn

    from dualocr.docx_writer import write_docx
    pl = PageLayout(0)
    pl.paras = [Para("heading", [_slot("כותרת"), _slot("ראשית")]),
                Para("text", [_slot("המונח"), _slot("liberty"), _slot("פירושו"), _slot("חופש", "uncertain")]),
                Para("text", [_slot("English"), _slot("line"), _slot("only")])]
    out = tmp_path / "t.docx"
    write_docx(out, [pl], [Image.new("RGB", (100, 100), "white")], review=True)
    d = Document(str(out))
    paras = [p for p in d.paragraphs if p.text.strip()]
    texts = [p.text.strip() for p in paras]
    assert "המונח liberty פירושו חופש" in texts
    heb = paras[texts.index("המונח liberty פירושו חופש")]
    assert heb._p.pPr.find(qn("w:bidi")) is not None                     # right-to-left paragraph
    eng = paras[texts.index("English line only")]
    assert eng._p.pPr.find(qn("w:bidi")) is None                         # left-to-right paragraph
    rtl_runs = [r.text for r in heb.runs if r._r.rPr is not None and r._r.rPr.find(qn("w:rtl")) is not None]
    assert any("המונח" in t for t in rtl_runs) and not any("liberty" in t for t in rtl_runs)
    flagged = [r for r in heb.runs if r.font.highlight_color is not None]
    assert flagged and "חופש" in flagged[0].text
    assert len(list(d.comments)) == 0          # no margin comments, highlight only


# ---------------------------------------------------------------- prep
SERIF_FONTS = [
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",          # macOS
    "C:/Windows/Fonts/times.ttf",                                      # Windows
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",  # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/dejavu-serif-fonts/DejaVuSerif.ttf",
    "/usr/share/fonts/TTF/DejaVuSerif.ttf",
]


def _serif_font(size):
    for f in SERIF_FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    pytest.skip("no serif font found to draw a test page")


def _text_image(rot=0):
    img = Image.new("RGB", (1700, 2200), "white")
    d = ImageDraw.Draw(img)
    f = _serif_font(46)
    y = 150
    for k in range(22):
        d.text((120, y), "The quick brown fox jumps over the lazy dog near the river bank.", font=f, fill="black")
        y += 80
    return img.rotate(-rot, expand=True) if rot else img


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_orientation(rot):
    from dualocr import prep
    o = prep.detect_orientation(_text_image(rot))
    assert (rot + o.rotate) % 360 == 0


def test_blank_page_kept_as_is():
    from dualocr import prep
    o = prep.detect_orientation(Image.new("RGB", (1200, 1600), "white"))
    assert o.rotate == 0


def test_skew_estimate():
    from dualocr import prep
    img = _text_image().rotate(1.5, expand=True, fillcolor="white")
    assert abs(prep.estimate_skew(img) + 1.5) < 0.4


# ---------------------------------------------------------------- AI tie-breaker (no network: faked)
def test_llm_tiebreaker_only_accepts_existing_candidates(monkeypatch):
    from dualocr import llm, pipeline
    from dualocr.config import Settings

    def make(answer):
        sl = Slot(surya="המעון", text="המעון", status="uncertain", conf=0.55, bbox=(100, 100, 200, 140))
        sl.readings["_cands"] = {"המעון": 0.55, "המנון": 0.45}
        ab = PageBlock(Block("Text", (0, 0, 400, 400), "", "המעון", 0), [sl], 0)
        pw = pipeline.PageWork(0, "x", Image.new("RGB", (400, 400), "white"), page_blocks=[ab])
        monkeypatch.setattr(llm, "get_key", lambda p: "test-key")
        monkeypatch.setattr(llm, "ask", lambda *a, **k: answer)
        s = Settings(llm_enabled=True, llm_provider="claude", llm_max_words=5)
        n = pipeline._llm_pass([pw], s, None, None)
        return n, sl

    n, sl = make("המנון")                     # matches a candidate -> accepted
    assert n == 1 and sl.text == "המנון" and sl.status == "resolved"
    n, sl = make("משהו אחר")                  # invented text -> ignored, stays flagged
    assert n == 0 and sl.text == "המעון" and sl.status == "uncertain" and sl.readings["llm"] == "משהו אחר"


def test_llm_prompt_crop_marks_word():
    from dualocr import llm
    page = Image.new("RGB", (800, 300), "white")
    crop = llm.marked_crop(page, (100, 100, 700, 150), (300, 100, 400, 150))
    px = crop.convert("RGB").getdata()
    assert any(p[0] > 200 and p[1] < 60 and p[2] < 60 for p in px)    # red box drawn



def test_highlight_levels_and_old_settings(tmp_path, monkeypatch):
    import json
    from dualocr import config
    assert config.HIGHLIGHT_THRESHOLDS["rare"] < config.HIGHLIGHT_THRESHOLDS["some"] < config.HIGHLIGHT_THRESHOLDS["many"]
    f = tmp_path / "settings.json"
    f.write_text(json.dumps({"highlight_level": "normal", "quality": "fast"}))
    monkeypatch.setattr(config, "SETTINGS_FILE", f)
    s = config.Settings.load()
    assert s.highlight_level == "rare"        # settings of removed options are ignored


def test_chosen_output_name(tmp_path):
    from dualocr import pipeline
    # the name typed in the Save panel is used exactly (no " (2)"), and .docx is added if missing
    p = tmp_path / "My Notes"
    (tmp_path / "My Notes.docx").write_text("old")
    target = pipeline.Path(str(p))
    if target.suffix.lower() != ".docx":
        target = target.with_name(target.name + ".docx")
    assert target.name == "My Notes.docx"


def test_ocr_gray_highlighter_vs_tinted_paper():
    import numpy as np
    from PIL import Image
    from dualocr import prep
    page = np.full((100, 100, 3), 255, np.uint8)
    page[40:60, :] = (255, 240, 60)            # one highlighted line
    page[48:52, 10:90] = (20, 20, 20)          # its text
    g = np.asarray(prep.ocr_gray(Image.fromarray(page)))
    assert g[42, 5] == 255 and g[50, 50] < 40
    sepia = np.empty((100, 100, 3), np.uint8)
    sepia[:] = (225, 195, 140)                 # yellowed paper everywhere
    sepia[48:52, 10:90] = (60, 45, 30)
    img = Image.fromarray(sepia)
    assert np.array_equal(np.asarray(prep.ocr_gray(img)), np.asarray(img.convert("L")))


# ---------------------------------------------------------------- Surya's words
def test_block_slots_confidence_and_alternatives():
    probs = [("המעון", 0.45, [(3, [("נ", 0.4), ("ו", 0.45)])]), ("שר", 0.99, [])]
    a, b = block_slots(Block("Text", (0, 0, 10, 10), "<p>המעון <b>שר</b></p>", "המעון שר", 0, token_probs=probs))
    assert a.conf == 0.45 and b.conf == 0.99 and b.bold and not a.bold
    assert len(a.readings["_cands"]) == 2 and "_cands" not in b.readings


def _drawn_line(words, rtl=False, dark=False):
    """A printed line and the true left edge of each word."""
    import numpy as np
    img = Image.new("L", (1200, 80), 50 if dark else 250)
    d, font, x, lefts = ImageDraw.Draw(img), _serif_font(40), 1150 if rtl else 40, []
    for w in words:
        shown = w[::-1] if rtl else w
        width = d.textlength(shown, font=font)
        x -= width if rtl else 0
        d.text((x, 14), shown, font=font, fill=245 if dark else 15)
        lefts.append(d.textbbox((x, 14), shown, font=font)[0])
        x += -14 if rtl else width + 14
    return np.asarray(img), lefts


@pytest.mark.parametrize("words,rtl,dark", [
    (["Harvest", "of", "17,258", "kg", "in", "October"], False, False),
    (["המדינה", "היא", "מסגרת", "של", "חוק"], True, False),
    (["Credits", "per", "kg"], False, True)])
def test_word_boxes_land_on_the_words(words, rtl, dark):
    gray, lefts = _drawn_line(words, rtl, dark)
    slots = [_slot(w) for w in words]
    estimate_boxes(slots, (0, 0, 1200, 80), gray)
    assert all(s.box_measured for s in slots)
    assert [s.bbox[0] for s in slots] == pytest.approx(lefts, abs=6)


def test_table_cells_are_separate_words():
    from dualocr.engines.surya import html_to_text, html_token_styles
    h = "<table><tr><th>Crop</th><th>Bay</th></tr><tr><td>Basil</td><td>B1</td></tr></table>"
    assert html_to_text(h) == "Crop Bay\nBasil B1"
    assert [t for t, *_ in html_token_styles(h)] == ["Crop", "Bay", "Basil", "B1"]


# ---------------------------------------------------------------- words as JSON
@pytest.mark.parametrize("rotate,skew", [(0, 0.0), (90, 0.0), (180, 1.5), (270, -2.0)])
def test_boxes_map_back_to_the_original_image(rotate, skew):
    import numpy as np
    from dualocr import prep
    img = Image.new("RGB", (900, 600), "white")
    ImageDraw.Draw(img).rectangle((200, 100, 300, 130), fill="black")
    up = prep.deskew(prep.rotate_cw(img, rotate), skew)
    ys, xs = np.nonzero(np.asarray(up.convert("L")) < 128)
    box = prep.box_before_prep((xs.min(), ys.min(), xs.max(), ys.max()), up.size, img.size, rotate, skew)
    assert (box[0] + box[2]) / 2 == pytest.approx(250, abs=2) and (box[1] + box[3]) / 2 == pytest.approx(115, abs=2)
    assert box[0] <= 202 and box[2] >= 298 and box[3] - box[1] < 42


def test_stopped_server_is_an_error_not_a_blank_page(monkeypatch):
    from types import SimpleNamespace as NS
    from dualocr.engines import surya
    gone = NS(backend=NS(handle=NS(base_url="http://127.0.0.1:9/v1")),
              generate=lambda items: [NS(metadata=it.metadata, error=True, raw="") for it in items])
    monkeypatch.setattr(surya, "manager", lambda: gone)
    with pytest.raises(RuntimeError, match="stopped while reading"):
        surya.ocr_pages([Image.new("RGB", (50, 50), "white")])


def test_json_command_stays_local(tmp_path, monkeypatch, capsys):
    import json
    from dualocr import __main__ as cli, config, llm, prep
    from dualocr.engines import surya

    def never(*a, **k):
        raise AssertionError("must not be used")
    monkeypatch.setattr(llm, "ask", never)
    monkeypatch.setattr(llm, "get_key", never)
    monkeypatch.setattr(config.Settings, "load", never)         # so a saved "AI on" has no effect
    monkeypatch.setattr(prep, "prepare_measured", lambda img, langs="": (img, [], 0, 0.0))
    monkeypatch.setattr(surya, "ocr_pages", lambda images, **kw: [
        [Block("Text", (0, 0, 1200, 80), "", "Credits per kg", 0,
               token_probs=[("Credits", .9, []), ("per", .2, []), ("kg", .9, [])])]])
    f = tmp_path / "a.png"
    Image.fromarray(_drawn_line(["Credits", "per", "kg"])[0]).save(f)
    before = set(tmp_path.rglob("*"))
    assert cli.main(["--json", str(f)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [(w["text"], w["confidence"]) for w in out["words"]] == [("Credits", .9), ("per", .2), ("kg", .9)]
    assert (out["width"], out["height"]) == (1200, 80) and set(tmp_path.rglob("*")) == before
    for extra in (["--ai", "claude"], ["--background"], [str(f)]):
        with pytest.raises(SystemExit):
            cli.main(["--json", str(f), *extra])


# ---------------------------------------------------------------- whole run (Surya faked)
def test_whole_run_without_the_model(tmp_path, monkeypatch):
    from docx import Document
    from dualocr import config, pipeline, prep, review
    from dualocr.engines import surya
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(prep, "prepare", lambda img, langs="": (img.convert("RGB"), [], 0))
    blocks = [Block("SectionHeader", (100, 100, 900, 160), "<h2>כותרת ראשית</h2>", "כותרת ראשית", 0),
              Block("Text", (100, 200, 900, 260), "<p>המונח liberty פירושו חופש</p>", "המונח liberty פירושו חופש", 1,
                    token_probs=[("המונח", .99, []), ("liberty", .99, []), ("פירושו", .99, []), ("חופש", .3, [])])]
    monkeypatch.setattr(surya, "ocr_pages", lambda images, **kw: [blocks for _ in images])
    src = tmp_path / "scan.png"
    _text_image().save(src)
    res = pipeline.process([src], config.Settings(), out_dir=tmp_path / "out", report=lambda p: None)
    assert res["stats"]["words"] == 6 and res["stats"]["uncertain"] == 1
    assert "המונח liberty פירושו חופש" in Path(res["outputs"]["txt"]).read_text(encoding="utf-8")
    assert "חופש" in Path(res["outputs"]["report"]).read_text(encoding="utf-8")

    path = Path(res["outputs"]["review"])
    _, layouts, _ = review.load(path)
    word = next(s for pl in layouts for p in pl.paras for s in p.words if s.status == "uncertain")
    word.text, word.status, word.reviewed = "חירות", "reviewed", True
    review.write_back(path, layouts)
    review.rewrite_outputs(path)
    assert any("חירות" in p.text for p in Document(res["outputs"]["docx"]).paragraphs)


def test_review_data_from_the_two_engine_version_still_opens(tmp_path):
    import json
    from dualocr import review
    word = {"text": "לאומים", "status": "source_typo", "conf": 0.9, "bbox": [1, 2, 3, 4], "surya": "לאומים",
            "tess": "לאומים", "kinds": {"surya": "letters"}, "readings": {"tess_split": "x"}}
    f = tmp_path / "review.json"
    f.write_text(json.dumps({"pages": [{"index": 0, "image": "p.jpg", "paras": [{"kind": "text", "words": [word]}]}]}),
                 encoding="utf-8")
    _, layouts, _ = review.load(f)
    assert layouts[0].paras[0].words[0].text == "לאומים"

"""Small text fixes applied to every word Surya reads."""
from __future__ import annotations

import re

QUOTE_MAP = str.maketrans({"״": '"', "”": '"', "“": '"', "„": '"', "׳": "'", "’": "'", "‘": "'",
                           "‏": "", "‎": "", " ": " "})
HEB_LETTER = re.compile(r"[א-ת]")
_LAT = re.compile(r"[A-Za-z]")


def script_of(word: str) -> str:
    h, l = bool(HEB_LETTER.search(word)), bool(_LAT.search(word))
    return "mixed" if h and l else "he" if h else "en" if l else "other"


def norm(t: str) -> str:
    return t.translate(QUOTE_MAP).strip()


_LEAD = re.compile(r"^([,.:;!?-]+)(.+)$")


def fix_bidi_punct(token: str, line_script: str) -> str:
    """A Hebrew word inside an English (left-to-right) line often comes back
    with its trailing punctuation in front: ",מן" -> "מן,", ":ל"ג" -> "ל"ג:"."""
    if line_script != "en":
        return token
    m = _LEAD.match(token)
    if m and HEB_LETTER.search(m.group(2)) and not re.search(r"[,.:;!?-]$", m.group(2)) \
            and not _LAT.search(m.group(2)):
        return m.group(2) + m.group(1)
    return token


# Hebrew years are written in letters and always start with ת (400) for
# 5400+ (e.g. תש"ח, תשכ"ב, תשע"ח). In bold fonts ת is often read as ח.
YEAR = re.compile(r'^([בהומלכש]?)ח(ש[א-ת]{0,2}"[א-ת])(.*)$')


def year_fix(token: str):
    m = YEAR.match(token)
    if m:
        return m.group(1) + "ת" + m.group(2) + m.group(3)
    return None


_MIRROR = re.compile(r"^\)([^()]*)\(([.,:;]?)$")


def unmirror_parens(token: str, line_script: str) -> str:
    """Right-to-left lines: ')1959(' comes back for '(1959)'."""
    m = _MIRROR.match(token)
    if m and line_script == "he":
        return "(" + m.group(1) + ")" + m.group(2)
    return token


def hard_fixes(text: str, line_script: str) -> str:
    out = []
    for tok in text.split():
        tok = year_fix(tok) or tok
        out.append(unmirror_parens(tok, line_script))
    return " ".join(out)

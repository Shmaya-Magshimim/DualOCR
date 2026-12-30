# DualOCR

Turns scanned PDFs and photos (Hebrew, English, or both mixed) into Word
documents, word for word. It reads every page with
[Surya](https://github.com/datalab-to/surya), a vision model, and applies a few
fixes for Hebrew. [Tesseract](https://github.com/tesseract-ocr/tesseract) is
used only to turn pages upright. Everything runs on your own computer.

Works on **macOS, Windows and Linux**. There's a desktop app (drop files on the
window) and a command line.

## Install

You need `git` and an internet connection. Setup downloads about 2 GB the
first time (mostly Surya's model) and takes 5 to 15 minutes.

**macOS / Linux** (Terminal):

```sh
git clone https://github.com/Shmaya-Magshimim/DualOCR.git && cd DualOCR && ./setup.sh
```

**Windows** (PowerShell):

```powershell
git clone https://github.com/Shmaya-Magshimim/DualOCR.git; cd DualOCR; .\setup.cmd
```

No `git` on Windows? Run `winget install Git.Git` first, then open a new
PowerShell window.

That's it. Setup installs and downloads everything DualOCR needs, builds the
app, and adds it to Launchpad (macOS), the Start menu (Windows) or your
applications menu (Linux):

| Step | What | From |
|---|---|---|
| 1 | [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the Python packages | astral.sh, PyPI |
| 2 | Tesseract | Homebrew (macOS), winget (Windows), apt / dnf / pacman / zypper (Linux) |
| 3 | Tesseract's best Hebrew and English models | GitHub, checked against fixed SHA-256 hashes |
| 4 | llama.cpp's server, which runs Surya's model (Metal on Macs, Vulkan on Windows/Linux graphics cards, else CPU) | llama.cpp release `b12359`, checked against its SHA-256 |
| 5 | Surya's model (about 1.4 GB) | Hugging Face, into `~/.cache/huggingface` |
| 6 | Builds the app with PyInstaller and installs it | |

On macOS and Linux it may ask for your password to install system packages.
Run setup again any time: finished steps are skipped, so it just rebuilds the
app (do this after `git pull`).

Setup options (`./setup.sh --help`):

| Option | |
|---|---|
| `--yes` | don't ask before installing system packages |
| `--llama cpu` | use the CPU build of llama.cpp (if Surya fails on your graphics card) |
| `--llama system` | use a `llama-server` you installed yourself |
| `--no-app` | skip building the app; use only the command line |
| `--skip-surya-model` | don't download Surya's model now (it downloads on first use) |

**Hardware:** 8 GB of RAM or more. A Mac with Apple Silicon or a PC with a
graphics card is much faster: on an M4 Pro a page takes about 15-20 seconds.
On CPU only it works, but expect minutes per page.

## Use

**App:** open DualOCR, then drop PDFs or images on the window (or use File →
Open). On macOS you can also drop files on its Dock icon, or right-click a file
in Finder and choose Open With → DualOCR. A Save panel asks where to put the
Word document. Conversions keep running in the background if you close the
window, and you get a notification when each is done.

**Command line** (from the DualOCR folder):

```sh
uv run dualocr scan.pdf [more files] [-o OUTDIR]
uv run dualocr --check        # what's installed and where
```

`uv run dualocr --json page.png` prints the words of one image instead of
writing a document, for use by other programs. It always runs locally (the AI
tie-breaker can't be used with it) and saves nothing:

```json
{"width": 2480, "height": 2250, "notes": [],
 "words": [{"text": "Harvest", "confidence": 0.98, "box": [193.0, 628.0, 363.0, 667.0], "box_measured": true}]}
```

`box` is left, top, right, bottom in pixels of the image as it's displayed.
When `box_measured` is false, the box is an estimate.

Several files given together become one document, in order. Supported: PDF,
JPEG, PNG, TIFF, HEIC, WebP, BMP and GIF.

**Where things go:**

| | macOS | Windows | Linux |
|---|---|---|---|
| App | `~/Applications/DualOCR.app` | `%LOCALAPPDATA%\Programs\DualOCR` | `~/.local/opt/DualOCR` |
| Jobs, settings, review data | `~/Library/Application Support/DualOCR` | `%LOCALAPPDATA%\DualOCR` | `~/.local/share/DualOCR` |

Set `DUALOCR_DATA` to use another data folder. Surya's model is in
`~/.cache/huggingface`, and the llama.cpp server's log in
`~/.cache/datalab/surya`.

## How it works

1. **Import:** PDF pages that are a scanned photo are taken at the photo's
   native resolution. Scanner-app logos and watermarks are skipped.
2. **Page prep:**
   - Orientation is checked with Tesseract's detector. If that isn't sure,
     each of the four directions is test-read and the clearest one wins.
   - Pages with too little printed text, like handwriting, are left as scanned.
   - Tilted pages are straightened.
3. **Reading:** Surya, running locally through llama.cpp, gives the text,
   paragraphs, headings, lists, pictures, reading order, how sure it is of each
   word, and the other letters it considered.
4. **Fixes:** fixed rules (see `dualocr/rules.py`): Hebrew years start with ת,
   punctuation on the wrong side of Hebrew words inside English lines, and
   mirrored parentheses.
5. **Outputs:**
   - **DOCX:** right-to-left Hebrew paragraphs, English kept in the right
     order inside them, headings, lists, and pictures cropped from the page.
     The few words it's really unsure of are highlighted yellow.
   - **Also:** a `.txt`, and an HTML review report with every flagged word,
     and page and list numbering problems.
6. **Review screen:** step through the flagged words next to the scan, pick or
   type the right reading, and save the Word file again.

**Optional AI tie-breaker** (Settings): with a Claude or Gemini API key, only
small crops of the few words still in doubt are sent. The key is stored in the
system's password store (macOS Keychain, Windows Credential Manager, or the
Secret Service keyring on Linux). It's off unless you turn it on.

## Accuracy

Measured on the author's own answer-key documents (not included in this
repository). "Exact" counts every word including its punctuation.

| | Tesseract alone | Surya alone | DualOCR |
|---|---|---|---|
| Hebrew handout, pages 1-10 | 88.8% | 93.1% | **95.4%** |
| Hebrew handout, pages 11-20 | 88.2% | 93.7% | **94.6%** |
| English handout with Hebrew words | 97.4% | 98.1% | 98.1% |
| Blurry phone scan of the English handout | 35.3% | 64.1% | **64.9%** |

Generated mixed Hebrew/English pages (rotated, blurred, JPEG): 97-100% per page.

Earlier versions also voted between Tesseract and Surya. The public benchmarks
in [bench/README.md](bench/README.md) measured that version: it was slightly
better than Surya alone on Hebrew print and slightly worse on English, for
noticeably more work per page.

## Troubleshooting

- **`uv run dualocr --check`** shows what DualOCR found and what's missing.
- **Surya fails or crashes on a Windows/Linux graphics card:** run setup again
  with `--llama cpu`.
- **Linux: "Could not load the Qt platform plugin xcb":** install
  `libxcb-cursor0` (Debian/Ubuntu) or `xcb-util-cursor` (Fedora/Arch).
- **Linux: the downloaded llama.cpp doesn't run** (older distributions): build
  or install llama.cpp yourself and run setup with `--llama system`.
- **Windows: "couldn't replace ... DualOCR":** close DualOCR, wait a couple of
  minutes for background conversions to finish, and run setup again.

## Development

```sh
uv sync --extra dev
uv run pytest tests/test_core.py        # fast unit tests
uv run pytest -m slow                   # real engines (needs eval/synth, see tests/test_e2e.py)
```

`eval/` has the scripts that measured the author's-documents table above
(`run_eval.py`, `errs.py`). They expect your own scans
in `eval/sources/` and answer keys in `eval/gold/`, which are not in the
repository. `bench/` holds the public benchmarks (see
[bench/README.md](bench/README.md)). `bench/run_ocr.py`, `eval/train.py`,
`eval/make_rescans.py` and `eval/flags.py` belong to the earlier two-engine
version: check out commit `0a731a0` to run them.

## Licenses

DualOCR's code is under the [MIT license](LICENSE), except
`bench/olmocr_tests/`, which comes from
[allenai/olmocr](https://github.com/allenai/olmocr) under Apache-2.0. Setup
downloads other projects' files, each under its own license:

- [Surya](https://github.com/datalab-to/surya): code Apache-2.0. The model
  weights have a modified OpenRAIL-M license: free for personal use and
  research, and commercial use is limited for organizations above $5M in
  revenue or funding (see the
  [model's license](https://huggingface.co/datalab-to/surya-ocr-2.5-gguf)).
- [Tesseract](https://github.com/tesseract-ocr/tesseract) and
  [tessdata_best](https://github.com/tesseract-ocr/tessdata_best): Apache-2.0.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): MIT.

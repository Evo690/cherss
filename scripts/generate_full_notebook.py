#!/usr/bin/env python3
"""Generate notebooks/colab_full_maia_speed.ipynb from colab_fast_train.py.

The generated notebook is a *full, standalone* notebook file: open it in
Colab (Runtime -> T4 GPU), change the four settings in the config cell
(username / max games / category / colour), Run All. All trainer code is
embedded in the notebook cells (split at the script's section banners), so
there is no repo clone or file upload step. The recipe is the script's
``fastfull`` preset: full Maia-2 (freeze=none — every weight trains),
3 epochs, torch.compile, early stopping, end-of-run benchmark, ONNX export.

Regenerate after editing colab_fast_train.py:
    python scripts/generate_full_notebook.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BANNER = re.compile(r"^#\s*-{10,}\s*#\s*$")
GUARD = 'if __name__ == "__main__":\n    main()\n'


def split_chunks(text: str) -> list[str]:
    lines = text.splitlines(keepends=True)
    # Banners are 3 lines (sep / title / sep): split only on the FIRST sep line.
    starts = [i for i, l in enumerate(lines)
              if BANNER.match(l.rstrip("\n"))
              and not (i >= 2 and BANNER.match(lines[i - 2].rstrip("\n")))]
    bounds = [0] + starts + [len(lines)]
    chunks = []
    for a, b in zip(bounds, bounds[1:]):
        chunk = "".join(lines[a:b]).rstrip() + "\n"
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def chunk_title(chunk: str, n: int, total: int) -> str:
    lines = chunk.splitlines()
    for i, line in enumerate(lines):
        if BANNER.match(line) and i + 1 < len(lines):
            title = lines[i + 1].lstrip("# ").strip()
            if title:
                return f"Trainer code {n}/{total} — {title}"
    return f"Trainer code {n}/{total}"


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src: str, title: str | None = None) -> dict:
    s = (f"#@title {title}\n" if title else "") + src
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": s.splitlines(keepends=True)}


CONFIG_CELL = '''USERNAME = "uchihamadara_169"  #@param {"type":"string"}  # chess.com player to clone
MAX_GAMES = 1000  #@param {"type":"integer"}  # newest matching games (0 = all) — more games = stronger clone, slower run
CATEGORY = "bullet,blitz,rapid"  #@param ["bullet", "blitz", "rapid", "bullet,blitz", "bullet,blitz,rapid"]
COLOR = "both"  #@param ["both", "white", "black"]
EPOCHS = 3  #@param {"type":"integer"}  # full fine-tune epochs (early stopping usually stops at the best one)
'''

RUNNER_CELL = '''import shutil, subprocess

# Stockfish is only used for the small strength check at the very end.
if not shutil.which("stockfish"):
    subprocess.run("apt-get -qq install -y stockfish >/dev/null 2>&1", shell=True, check=False)

main([
    "--username", USERNAME.strip(),
    "--preset", "fastfull",      # simple fast FULL-Maia recipe (see .py --help)
    "--freeze", "none",          # full-fledged Maia-2: ALL weights train, nothing frozen/weakened
    "--epochs", str(int(EPOCHS)),
    "--max-games", str(int(MAX_GAMES)),
    "--time-classes", CATEGORY,
    "--color", COLOR,
    "--compile",                 # faster steps on GPU (trainer auto-falls back if it fails)
    "--bench-stockfish", "auto",
    "--export-onnx",
    # Tip: after a Colab disconnect, add "--resume" to this list and re-run.
])
'''

DOWNLOAD_CELL = '''import glob
from pathlib import Path

for pat in ("output/*_clone/benchmark.md", "/content/output/*_clone/benchmark.md"):
    hits = sorted(glob.glob(pat))
    if hits:
        print(Path(hits[-1]).read_text())
        break
zips = sorted(glob.glob("output/*_clone/clone_artifacts.zip")) + sorted(glob.glob("/content/output/*_clone/clone_artifacts.zip"))
if zips:
    print("artifact zip:", zips[-1])
    try:
        from google.colab import files
        files.download(zips[-1])
    except Exception:
        print("(download manually from the file browser — the zip is in output/<user>_clone/)")
else:
    print("no zip found yet — check the training cell output above")
'''

INTRO_MD = """# ⚡ Speed-train a FULL Maia-2 clone — simple notebook

**Just change the 4 settings in the next cell (username, how many games, category, colour) and Run All.**
Runtime → **Change runtime type → T4 GPU** first (free tier is fine).

What happens, in one run:
1. downloads that player's newest games (stops at your game limit — fast),
2. **fine-tunes the full Maia-2 network — every weight trains (`freeze=none`), nothing weakened or frozen** — on the player's own moves only,
3. prints a small benchmark on held-out games the clone never saw (move prediction vs stock Maia-2, Stockfish strength check, speed),
4. exports a browser-ready ONNX model and downloads `clone_artifacts.zip`
   (`best.pt` PyTorch clone + `model.onnx`/`meta.json` for this repo's website).

All trainer code is embedded below in this notebook (generated from
`colab_fast_train.py` in the repo — maintainers: `python scripts/generate_full_notebook.py`).
No repo clone or file upload needed.
"""

OUTRO_MD = """## Next steps
1. Unzip `clone_artifacts.zip` into the repo root — it fills `public/model/` for the website (`git add public/model && git commit && git push`), or use `best.pt` from Python (`model_state_dict` + `meta`).
2. **Disconnected mid-run?** Add `"--resume"` to the training cell's `main([...])` list and re-run — a checkpoint is saved every epoch.
3. Want it stronger? Raise `MAX_GAMES` (or set `0` for all games) and/or `EPOCHS`, then re-run. Narrower clone? Set `CATEGORY`/`COLOR` to a single value.
"""


def build_notebook(src_text: str) -> dict:
    assert GUARD in src_text, "expected the standard __main__ guard in the trainer script"
    src_text = src_text.replace(GUARD, "# (the final cell of this notebook calls main() with your settings)\n")
    chunks = split_chunks(src_text)
    # `from __future__ import annotations` only applies to the notebook cell it
    # appears in, so later cells would evaluate chess/torch annotations while
    # those modules are still None (deps load lazily). Strip such annotations.
    for bad, good in (("(board: chess.Board)", "(board)"),
                      ("-> torch.Tensor:", ":")):
        assert "\n".join(chunks).count(bad) == 1, bad
        chunks = [c.replace(bad, good) for c in chunks]
    cells = [md(INTRO_MD), code(CONFIG_CELL, "⚙️ Settings — change these 4, then Run All")]
    for i, chunk in enumerate(chunks, 1):
        cells.append(code(chunk, chunk_title(chunk, i, len(chunks))))
    cells.append(code(RUNNER_CELL, "🚀 Train FULL Maia-2 clone (all weights train) + benchmark + export"))
    cells.append(code(DOWNLOAD_CELL, "⬇️ Benchmark + download artifacts"))
    cells.append(md(OUTRO_MD))
    return {"cells": cells,
            "metadata": {"accelerator": "GPU",
                         "colab": {"provenance": [], "gpuType": "T4"},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(ROOT / "colab_fast_train.py"))
    ap.add_argument("--out", default=str(ROOT / "notebooks" / "colab_full_maia_speed.ipynb"))
    args = ap.parse_args()
    nb = build_notebook(Path(args.src).read_text(encoding="utf-8"))
    Path(args.out).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()

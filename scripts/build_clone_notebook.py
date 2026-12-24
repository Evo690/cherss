#!/usr/bin/env python3
"""Build the self-contained Maia-2 player-clone Google Colab notebook.

The Python pipeline is embedded into a collapsed %%writefile cell, so the
notebook works from a direct Colab link without a repository URL or upload.
Run this builder after editing scripts/maia2_clone.py.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "scripts" / "maia2_clone.py"
OUTPUT_PATH = ROOT / "notebooks" / "maia2_player_clone_colab.ipynb"


def markdown(source: str, cell_id: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def code(
    source: str, cell_id: str, title: str | None = None, hidden: bool = False
) -> dict:
    metadata: dict = {"id": cell_id}
    if title is not None:
        metadata["cellView"] = "form"
    if hidden:
        metadata["jupyter"] = {"source_hidden": True}
        metadata["collapsed"] = True
    return {
        "cell_type": "code",
        "id": cell_id,
        "metadata": metadata,
        "source": source.splitlines(keepends=True),
        "execution_count": None,
        "outputs": [],
    }


def build_notebook() -> dict:
    pipeline_source = SOURCE_PATH.read_text(encoding="utf-8")
    cells = [
        markdown(
            """# ♟️ Fast Maia-2 player clone — Google Colab

Fine-tune the official **Maia-2** network on one chess.com player's public games, then benchmark how closely the resulting model predicts that player's moves.

**Start here**
1. Open **Runtime → Change runtime type → T4 GPU**. A CPU fallback exists, but a GPU is much faster.
2. Set `USERNAME` and the game filters below, then choose **Runtime → Run all**.
3. The last cells display a **small unseen-game benchmark**, an example prediction, and a downloadable ZIP containing the trained PyTorch model, optional ONNX model, reports, held-out games, and standalone inference code.

**What “clone” means here:** the model learns the player's observed move preferences, repertoire, and common choices. It is not the person, does not guarantee an exact Elo, and does not model premoves or clock handling. Only the target player's moves train the policy; opponent moves are never labels. The newest games are untouched until the final benchmark.

Use public standard-chess games responsibly. Do not impersonate the player or use a clone to cheat in rated games.

Credits: [Maia-2 / CSSLab](https://github.com/CSSLab/maia2) (MIT) and the [official chess.com public-data API](https://www.chess.com/news/view/published-data-api).
""",
            "intro",
        ),
        code(
            """#@title ① Player and game selection { display-mode: "form" }
USERNAME = "uchihamadara_169"  #@param {type:"string"}
TIME_CLASSES = "bullet,blitz,rapid"  #@param {type:"string"}
MAX_GAMES = 500  #@param {type:"integer"}
MAX_GAMES_PER_CATEGORY = 0  #@param {type:"integer"}
RATED_ONLY = True  #@param {type:"boolean"}
PLAYER_COLOR = "both"  #@param ["both", "white", "black"]
START_DATE = ""  #@param {type:"string"}
END_DATE = ""  #@param {type:"string"}
MIN_OPPONENT_RATING = 0  #@param {type:"integer"}
MIN_USABLE_GAMES = 5  #@param {type:"integer"}
REFRESH_RECENT_MONTHS = 1  #@param {type:"integer"}
""",
            "player-config",
            "Player and game selection",
        ),
        markdown(
            """### Data-setting notes

- `TIME_CLASSES`: any comma-separated combination of `bullet`, `blitz`, `rapid`, and `daily`. Standard chess only (`rules = chess`); variants are skipped because Maia-2 does not support their rules/encoding.
- `MAX_GAMES`: download at most this many **newest matching games** and stop early. `0` means all matching games. A lower number is much faster.
- `MAX_GAMES_PER_CATEGORY`: optional second cap for each selected time class. `0` means no separate per-category cap. For a bullet-only clone, use `TIME_CLASSES = "bullet"`.
- Dates are optional `YYYY-MM-DD`; both are inclusive. Empty dates mean no date restriction.
- `RATED_ONLY = False` includes casual games. Valid player/opponent ratings are used for Maia-2's rating conditioning. If the API omits a rating, the pipeline first tries the PGN Elo and otherwise uses 1200; that fallback is marked in the game metadata.
""",
            "data-notes",
        ),
        code(
            """#@title ② Fast Maia-2 fine-tuning { display-mode: "form" }
BASE_MODEL = "auto"  #@param ["auto", "blitz", "rapid"]
ELO_SHIFT = 250  #@param {type:"integer"}
MAX_TRAIN_POSITIONS = 40000  #@param {type:"integer"}
MAX_VAL_POSITIONS = 5000  #@param {type:"integer"}
HOLDOUT_GAMES = 25  #@param {type:"integer"}
VALIDATION_FRACTION = 0.10  #@param {type:"number"}
EPOCHS = 3  #@param {type:"integer"}
PATIENCE = 2  #@param {type:"integer"}
BATCH_SIZE = 0  #@param {type:"integer"}
GRAD_ACCUM = 0  #@param {type:"integer"}
EFFECTIVE_BATCH_SIZE = 512  #@param {type:"integer"}
LEARNING_RATE = 0.00003  #@param {type:"number"}
HEAD_LR_MULTIPLIER = 3.0  #@param {type:"number"}
WEIGHT_DECAY = 0.0001  #@param {type:"number"}
VALUE_LOSS_WEIGHT = 0.1  #@param {type:"number"}
LABEL_SMOOTHING = 0.0  #@param {type:"number"}
FREEZE = "auto"  #@param ["auto", "none", "trunk", "heads"]
PRECISION = "auto"  #@param ["auto", "bf16", "fp16", "fp32"]
COMPILE_MODEL = False  #@param {type:"boolean"}
SEED = 42  #@param {type:"integer"}
""",
            "training-config",
            "Fast Maia-2 fine-tuning",
        ),
        code(
            """#@title ③ Position filters, benchmark, and export { display-mode: "form" }
SKIP_FIRST_PLIES = 0  #@param {type:"integer"}
MIN_CLOCK_SECONDS = 0.0  #@param {type:"number"}
MAX_PLIES = 0  #@param {type:"integer"}
MAX_BENCHMARK_POSITIONS = 4000  #@param {type:"integer"}
SAMPLING_TEMPERATURE = 1.0  #@param {type:"number"}
STOCKFISH_POSITIONS = 0  #@param {type:"integer"}
STOCKFISH_DEPTH = 8  #@param {type:"integer"}
EXPORT_ONNX = True  #@param {type:"boolean"}
QUANTIZE_ONNX = True  #@param {type:"boolean"}
SELFTEST_POSITIONS = 12  #@param {type:"integer"}
SAVE_TO_DRIVE = False  #@param {type:"boolean"}
""",
            "benchmark-config",
            "Position filters, benchmark, and export",
        ),
        markdown(
            """### Training-setting notes

- Defaults are a **bounded fast run**: at most 40,000 training positions, 3 epochs, automatic safe batching, and automatic mixed precision on the GPU. Position caps are deterministic random subsets, but the held-out games are always the newest complete split.
- `BATCH_SIZE = 0` chooses a safe physical batch size; `GRAD_ACCUM = 0` automatically reaches `EFFECTIVE_BATCH_SIZE`. Set either explicitly for finer control. If memory runs out, use `BATCH_SIZE = 128` or `64`.
- `FREEZE = "auto"` trains all weights on a GPU/MPS and only the output/Elo heads on CPU. `none` trains all weights, `trunk` freezes the CNN, and `heads` is the lightest option. More data generally tolerates more unfrozen weights.
- `BASE_MODEL = "auto"` selects the blitz model for bullet/blitz/mixed data and the rapid model when only rapid/daily is selected.
- `ELO_SHIFT` maps chess.com ratings approximately into Maia-2's Lichess-trained buckets. This is a tunable heuristic, not a conversion.
- The default benchmark needs **no Stockfish**. Set `STOCKFISH_POSITIONS = 50` for a small optional centipawn-loss check; it takes longer and is not an Elo measurement.
- `EXPORT_ONNX = True` writes a portable model compatible with this repository's `public/model/` browser app. Disable it for the quickest training-only run.
""",
            "training-notes",
        ),
        code(
            """#@title ④ Install dependencies (keeps Colab's existing PyTorch)
import importlib
import subprocess
import sys

packages = [
    "numpy>=2.1.3,<3",
    "pandas>=2.2.3,<3",
    "chess>=1.10.0,<2",
    "einops>=0.8.0,<1",
    "gdown>=5.2.2,<6",
    "pyzstd>=0.19.1,<0.20",
    "pyyaml>=6.0.2,<7",
    "requests>=2.32,<3",
    "tqdm>=4.66.3,<5",
    "onnx>=1.17,<2",
    "onnxruntime>=1.19,<2",
    "onnxscript>=0.1,<1",
]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])
# Maia-2 pins one exact PyTorch release. Installing it without dependencies
# preserves Colab's CUDA-compatible torch instead of downloading a new build.
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "--no-deps",
    "--ignore-requires-python", "maia2==0.11.0",
])
torch = importlib.import_module("torch")
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
""",
            "install",
            "Install dependencies",
        ),
        code(
            "%%writefile /content/maia2_clone.py\n" + pipeline_source,
            "pipeline-source",
            "Standalone pipeline source (collapsed; no edits needed)",
            True,
        ),
        code(
            """#@title ⑤ Validate settings and detect hardware
import json
import re
import sys
from pathlib import Path

assert re.fullmatch(r"[A-Za-z0-9_-]{2,50}", USERNAME), "Enter a valid chess.com USERNAME."
categories = tuple(x.strip().lower() for x in TIME_CLASSES.split(",") if x.strip())
assert categories and all(x in {"bullet", "blitz", "rapid", "daily"} for x in categories), \
    "TIME_CLASSES must contain bullet, blitz, rapid, and/or daily."
assert HOLDOUT_GAMES >= 1, "Keep at least one held-out game for the benchmark."

WORK_DIR = "/content/maia2_clone_work"
OUTPUT_DIR = "/content/maia2_clone_artifacts"
config = {
    "username": USERNAME,
    "work_dir": WORK_DIR,
    "output_dir": OUTPUT_DIR,
    "time_classes": categories,
    "max_games": MAX_GAMES,
    "max_games_per_category": MAX_GAMES_PER_CATEGORY,
    "rated_only": RATED_ONLY,
    "player_color": PLAYER_COLOR,
    "start_date": START_DATE,
    "end_date": END_DATE,
    "min_opponent_rating": MIN_OPPONENT_RATING,
    "min_usable_games": MIN_USABLE_GAMES,
    "refresh_recent_months": REFRESH_RECENT_MONTHS,
    "skip_first_plies": SKIP_FIRST_PLIES,
    "min_clock_seconds": MIN_CLOCK_SECONDS,
    "max_plies": MAX_PLIES,
    "holdout_games": HOLDOUT_GAMES,
    "validation_fraction": VALIDATION_FRACTION,
    "base_model": BASE_MODEL,
    "elo_shift": ELO_SHIFT,
    "max_train_positions": MAX_TRAIN_POSITIONS,
    "max_val_positions": MAX_VAL_POSITIONS,
    "epochs": EPOCHS,
    "patience": PATIENCE,
    "batch_size": BATCH_SIZE,
    "grad_accum": GRAD_ACCUM,
    "effective_batch_size": EFFECTIVE_BATCH_SIZE,
    "lr": LEARNING_RATE,
    "head_lr_multiplier": HEAD_LR_MULTIPLIER,
    "weight_decay": WEIGHT_DECAY,
    "value_loss_weight": VALUE_LOSS_WEIGHT,
    "label_smoothing": LABEL_SMOOTHING,
    "freeze": FREEZE,
    "precision": PRECISION,
    "compile_model": COMPILE_MODEL,
    "seed": SEED,
    "max_benchmark_positions": MAX_BENCHMARK_POSITIONS,
    "stockfish_path": "/usr/games/stockfish" if STOCKFISH_POSITIONS else "",
    "stockfish_positions": STOCKFISH_POSITIONS,
    "stockfish_depth": STOCKFISH_DEPTH,
    "sampling_temperature": SAMPLING_TEMPERATURE,
    "export_onnx": EXPORT_ONNX,
    "quantize_onnx": QUANTIZE_ONNX,
    "selftest_positions": SELFTEST_POSITIONS,
}
CONFIG_PATH = Path("/content/maia2_clone_config.json")
CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")
slug = re.sub(r"[^A-Za-z0-9_-]+", "_", USERNAME).strip("_").lower()
RUN_DIR = Path(OUTPUT_DIR) / slug
CHECKPOINT_PATH = RUN_DIR / "player_clone.pt"
BENCHMARK_PATH = RUN_DIR / "benchmark.md"
BUNDLE_PATH = Path(OUTPUT_DIR) / f"{slug}_maia2_clone.zip"

print(json.dumps({k: config[k] for k in (
    "username", "time_classes", "max_games", "max_games_per_category",
    "holdout_games", "max_train_positions", "epochs", "freeze", "export_onnx"
)}, indent=2))
if torch.cuda.is_available():
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU ready: {torch.cuda.get_device_name(0)} ({total_gb:.1f} GB)")
else:
    print("WARNING: no GPU detected. The automatic CPU recipe trains only the heads. "
          "For the full fast recipe, select Runtime → Change runtime type → T4 GPU and reconnect.")

if STOCKFISH_POSITIONS:
    print("Installing optional Stockfish...")
    subprocess.check_call(["apt-get", "-qq", "update"], stdout=subprocess.DEVNULL)
    subprocess.check_call(["apt-get", "-qq", "install", "-y", "stockfish"], stdout=subprocess.DEVNULL)
print("Configuration ready:", CONFIG_PATH)
""",
            "validate",
            "Validate settings and detect hardware",
        ),
        code(
            """#@title ⑥ Download games → fine-tune → benchmark → export
print("This cell streams progress. The first Maia-2 run also downloads official pretrained weights.")
subprocess.run([
    sys.executable, "/content/maia2_clone.py", "all", "--config", str(CONFIG_PATH),
], check=True)
""",
            "run-all",
            "Download, train, benchmark, and export",
        ),
        code(
            """#@title ⑦ Small benchmark results (and optional rerun)
RERUN_BENCHMARK = False  #@param {type:"boolean"}
RERUN_BENCHMARK_POSITIONS = 2000  #@param {type:"integer"}

if RERUN_BENCHMARK:
    command = [
        sys.executable, "/content/maia2_clone.py", "benchmark",
        "--checkpoint", str(CHECKPOINT_PATH),
        "--heldout", str(RUN_DIR / "heldout_positions.npz"),
        "--benchmark-positions", str(RERUN_BENCHMARK_POSITIONS),
        "--out", str(RUN_DIR),
    ]
    if STOCKFISH_POSITIONS:
        command += [
            "--stockfish", "/usr/games/stockfish",
            "--stockfish-positions", str(STOCKFISH_POSITIONS),
            "--stockfish-depth", str(STOCKFISH_DEPTH),
        ]
    subprocess.run(command, check=True)

from IPython.display import Markdown, display
import json
import pandas as pd

report = json.loads((RUN_DIR / "benchmark.json").read_text(encoding="utf-8"))
display(Markdown(BENCHMARK_PATH.read_text(encoding="utf-8")))
rows = []
for name, metrics in report["models"].items():
    rows.append({
        "model": name,
        "moves": metrics["n"],
        "top1": 100 * metrics["top1"],
        "top3": 100 * metrics["top3"],
        "top5": 100 * metrics["top5"],
        "perplexity": metrics["perplexity"],
    })
display(pd.DataFrame(rows).style.format({
    "top1": "{:.2f}%", "top3": "{:.2f}%", "top5": "{:.2f}%", "perplexity": "{:.3f}"
}))
card = json.loads((RUN_DIR / "model_card.json").read_text(encoding="utf-8"))
if card["base_weights_selected"]:
    print("NOTE: the stock base model had the best validation loss, so base weights were kept. "
          "Try more relevant games or different training settings before calling this a successful clone.")
print("Benchmark and model files:", RUN_DIR)
""",
            "benchmark",
            "Small benchmark results",
        ),
        code(
            """#@title ⑧ Ask the trained model for moves in one position
FEN = "start"  #@param {type:"string"}
PREDICTION_TIME_CLASS = "default"  #@param ["default", "bullet", "blitz", "rapid", "daily"]
OPPONENT_ELO = 0  #@param {type:"integer"}
PREDICTION_TEMPERATURE = 1.0  #@param {type:"number"}

command = [
    sys.executable, "/content/maia2_clone.py", "predict",
    "--checkpoint", str(CHECKPOINT_PATH), "--fen", FEN,
    "--temperature", str(PREDICTION_TEMPERATURE), "--top-k", "8", "--json",
]
if PREDICTION_TIME_CLASS != "default":
    command += ["--time-class", PREDICTION_TIME_CLASS]
if OPPONENT_ELO:
    command += ["--opponent-elo", str(OPPONENT_ELO)]
prediction = json.loads(subprocess.check_output(command, text=True))
print("Player:", prediction["username"], "| profile:", prediction["time_class"],
      "| own rating:", prediction["elo_self"], "| opponent rating:", prediction["elo_oppo"])
print("Sampled at temperature", PREDICTION_TEMPERATURE, ":", prediction["sampled_move"])
print("Value-head win probability for side to move:",
      round(100 * prediction["win_probability_side_to_move"], 1), "%")
display(pd.DataFrame(prediction["top_moves"]))
""",
            "predict",
            "Try the trained player clone",
        ),
        code(
            """#@title ⑨ Download the model bundle (and optionally save to Drive)
DOWNLOAD_PYTORCH_ONLY = False  #@param {type:"boolean"}
from google.colab import files
import shutil

if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    drive_dir = Path("/content/drive/MyDrive/maia2_clones")
    drive_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(RUN_DIR, drive_dir / RUN_DIR.name, dirs_exist_ok=True)
    shutil.copy2(BUNDLE_PATH, drive_dir / BUNDLE_PATH.name)
    print("Saved to Drive:", drive_dir)

print("ZIP:", BUNDLE_PATH, f"({BUNDLE_PATH.stat().st_size / 1e6:.1f} MB)")
if (RUN_DIR / "web_model" / "model.onnx").exists():
    print("Browser model:", RUN_DIR / "web_model" / "model.onnx")
files.download(str(BUNDLE_PATH))
if DOWNLOAD_PYTORCH_ONLY:
    files.download(str(CHECKPOINT_PATH))
""",
            "download",
            "Download model artifacts",
        ),
        markdown(
            """## Quick recipes and interpretation

**Quick test:** `MAX_GAMES = 100`, `MAX_TRAIN_POSITIONS = 8000`, `EPOCHS = 2`, `FREEZE = "heads"`, `HOLDOUT_GAMES = 10`, `EXPORT_ONNX = False`.

**Bullet-only player:** `TIME_CLASSES = "bullet"`. The automatic base is Maia-2 blitz, which is fine-tuning rather than training from scratch.

**Rapid-only player:** `TIME_CLASSES = "rapid"`; `BASE_MODEL = "auto"` selects the official rapid weights.

**More history:** set `MAX_GAMES = 2000` and `MAX_TRAIN_POSITIONS = 100000`. Use a GPU and remember that more data is not automatically better if old games no longer represent the player.

**Mixed categories:** leave `MAX_GAMES_PER_CATEGORY = 0` for the newest games across all selected classes, or set it to (for example) `200` to prevent one category from dominating. Very small category samples will have weak profiles.

**Low-clock filtering:** `MIN_CLOCK_SECONDS > 0` keeps only moves with a parsed clock at or above that value. Daily games without clock annotations are skipped by such a filter.

**Benchmark honesty:** top-k agreement and perplexity measure held-out move imitation. Whole-game bootstrap intervals are included when enough unseen games exist. Stockfish CPL is optional and is not an Elo measurement. A clone can improve on Maia-2 and still differ from the player in unfamiliar positions.

The downloaded `README.md` includes local prediction commands. `web_model/model.onnx` and `web_model/meta.json` can replace `public/model/` in this repository.
""",
            "recipes",
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "provenance": [],
                "gpuType": "T4",
                "name": "maia2_player_clone_colab.ipynb",
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    notebook = build_notebook()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size:,} bytes, {len(notebook['cells'])} cells)"
    )


if __name__ == "__main__":
    main()

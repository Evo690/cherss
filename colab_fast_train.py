#!/usr/bin/env python3
"""Fast, one-file Maia-2 player-clone trainer for Google Colab.

Fine-tunes the pretrained Maia-2 network (CSSLab, NeurIPS 2024) on ONE
chess.com player's own moves, so the resulting model "clones" that player:
their openings, habits and typical mistakes, at their rating level.

This file is deliberately STANDALONE: upload/paste just this one file into a
Colab notebook and run it. It does not import anything from this repo's
scripts/ directory (the board encoding is embedded, bit-identical to
scripts/common.py). Launcher notebook: notebooks/colab_fast_clone.ipynb

Usage (Colab cell or CLI) — all the knobs a user actually wants:
    %cd /content
    !python colab_fast_train.py --username uchihamadara_169 \
        --max-games 500 --time-classes bullet \
        --preset balanced --color both
    # SIMPLEST / FASTEST FULL-MAIA RUN (no frozen weights at all):
    !python colab_fast_train.py --username uchihamadara_169 --preset fastfull
    # …or just open notebooks/colab_full_maia_speed.ipynb and Run All.
    # outputs: output/<user>_clone/best.pt          (PyTorch clone)
    #          output/<user>_clone/{model.onnx,meta.json}  (browser-ready)
    #          output/<user>_clone/benchmark.{json,md}     (small benchmark)
    #          output/<user>_clone/clone_artifacts.zip

Key adjustables (see --help for all):
    --username          chess.com username to clone          (required)
    --max-games N       newest N games matching the filters  (0 = all; fast!)
    --time-classes      bullet|blitz|rapid|daily, comma list (category)
    --game-selection    newest | oldest | random             (newest = fastest)
    --color             both | white | black                 (clone one side only)
    --rated-only        drop unrated games
    --holdout-games N   newest N games never trained on (benchmark only)
    --preset            quick | balanced | full  (epochs / freeze / lr / batch)
    --epochs/--lr/--freeze/--batch-size  train knobs (batch-size 0 = auto by GPU)
    --elo-shift N       chess.com->Lichess rating shift before bucketing
    --since/--until     date window YYYY-MM-DD
    --export-onnx / --no-quantize, --bench-stockfish auto|on|off,
    --save-to-drive, --download-zip, --resume, --prepare-only, --selftest

Speed tricks vs. the multi-script pipeline:
  * newest-first streaming of monthly archives: stops downloading as soon
    as --max-games is reached (a 500-game bullet clone touches ~2 months);
  * cheap JSON filters (category/colour/rating/date) BEFORE any PGN parsing;
  * positions encoded once, kept as uint8 planes; the whole split is held as
    GPU-resident tensors (precomputed Elo buckets + legal-move masks) when
    it fits, so training batches are a single GPU index + cast;
  * auto batch size from GPU VRAM, bf16/fp16 autocast, fused AdamW, TF32,
    capped validation set, early stopping, optional torch.compile;
  * a `last.pt` checkpoint every epoch so a Colab disconnect is not fatal
    (re-run with --resume).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

# Heavy / third-party imports are lazy (see ensure_deps): this file must at
# least parse and show --help on a bare Colab CPU runtime.
np = None          # numpy, set by ensure_deps()
chess = None       # python-chess
requests = None    # requests
torch = None       # torch (training only)

API = "https://api.chess.com/pub/player"
N_CHANNELS = 18
MAX_LEGAL = 256
ELO_START, ELO_END, ELO_STEP, N_ELO_CATEGORIES = 1100, 2000, 100, 11
VALID_TIME_CLASSES = ("bullet", "blitz", "rapid", "daily")
ALL_MOVES: list[str] = []
MOVE_TO_IDX: dict[str, int] = {}
PIECE_TYPES: list[int] = []          # filled by ensure_deps (needs chess)
RESULT_SCORE = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}
HEAD_PREFIXES = ("fc_1", "fc_2", "fc_3", "last_ln", "elo_embedding")
_CLK_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")


# --------------------------------------------------------------------------- #
# Presets / config resolution (pure stdlib — unit-testable without torch)
# --------------------------------------------------------------------------- #
PRESETS = {
    #            epochs freeze   lr      patience max-val   compile
    "quick":    dict(epochs=2, freeze="trunk", lr=5e-5, patience=2, max_val=2000),
    # fastfull = the SIMPLE FAST FULL-MAIA recipe: every one of the ~23M
    # weights trains (freeze=none, nothing weakened/frozen), 3 epochs with
    # cosine decay + early stopping, torch.compile on (auto-fallback).
    "fastfull": dict(epochs=3, freeze="none",  lr=3e-5, patience=2, max_val=4096, compile=True),
    "balanced": dict(epochs=4, freeze="none",  lr=3e-5, patience=2, max_val=4096),
    "full":     dict(epochs=6, freeze="none",  lr=3e-5, patience=3, max_val=8192),
}
PRESET_MAX_GAMES = {"quick": 300, "fastfull": 1500, "balanced": 1000, "full": 0}  # 0 = all games


def parse_time_classes(text: str) -> list[str]:
    out = []
    for c in (text or "").split(","):
        c = c.strip().lower()
        if not c:
            continue
        if c not in VALID_TIME_CLASSES:
            raise SystemExit(f"unknown time class {c!r} (valid: {', '.join(VALID_TIME_CLASSES)})")
        if c not in out:
            out.append(c)
    if not out:
        raise SystemExit("--time-classes must name at least one of bullet,blitz,rapid,daily")
    return out


def _date_to_ts(text: str, end_of_day: bool) -> int:
    try:
        dt = datetime.strptime(text.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except (ValueError, AttributeError):
        raise SystemExit(f"bad date {text!r} (expected YYYY-MM-DD)")
    return int(dt.timestamp()) + (86400 if end_of_day else 0)


def resolve_config(args: argparse.Namespace) -> dict:
    """Turn parsed CLI args into a plain, JSON-serialisable config dict."""
    preset = PRESETS[args.preset]
    cfg = {
        "username": (args.username or "").strip().lower(),
        "preset": args.preset,
        "max_games": args.max_games if args.max_games is not None else PRESET_MAX_GAMES[args.preset],
        "time_classes": parse_time_classes(args.time_classes),
        "game_selection": args.game_selection,
        "color": args.color,
        "rated_only": bool(args.rated_only),
        "holdout_games": int(args.holdout_games),
        "val_frac": float(args.val_frac),
        "min_clock": float(args.min_clock),
        "skip_first_plies": int(args.skip_first_plies),
        "max_ply": int(args.max_ply),
        "since": args.since or "", "until": args.until or "",
        "since_ts": _date_to_ts(args.since, False) if args.since else 0,
        "until_ts": _date_to_ts(args.until, True) if args.until else 0,
        "min_player_rating": int(args.min_player_rating),
        "max_player_rating": int(args.max_player_rating),
        "games_file": args.games_file or "",
        "cache_dir": args.cache_dir,
        "refresh_cache": bool(args.refresh_cache),
        "out_dir": args.out_dir or f"output/{(args.username or 'player').strip().lower()}_clone",
        "base": args.base,
        "base_checkpoint": args.base_checkpoint or "",
        "epochs": args.epochs if args.epochs is not None else preset["epochs"],
        "lr": args.lr if args.lr is not None else preset["lr"],
        "head_lr_mult": float(args.head_lr_mult),
        "freeze": args.freeze or preset["freeze"],
        "batch_size": int(args.batch_size),                     # 0 = auto
        "patience": args.patience if args.patience is not None else preset["patience"],
        "max_train_positions": int(args.max_train_positions),
        "max_val_positions": args.max_val_positions if args.max_val_positions is not None else preset["max_val"],
        "label_smoothing": float(args.label_smoothing),
        "value_coef": float(args.value_coef),
        "wd": float(args.wd),
        "elo_shift": int(args.elo_shift),
        "device": args.device,
        "compile": (args.compile if getattr(args, "compile", None) is not None
                    else bool(preset.get("compile", False))),
        "seed": int(args.seed),
        "resume": bool(args.resume),
        "save_last": bool(args.save_last),
        "skip_train": bool(args.skip_train),
        "prepare_only": bool(args.prepare_only),
        "export_onnx": bool(args.export_onnx),
        "quantize": bool(args.quantize),
        "bench_stockfish": args.bench_stockfish,
        "bench_sf_positions": int(args.bench_sf_positions),
        "bench_sf_depth": int(args.bench_sf_depth),
        "bench_temperature": float(args.bench_temperature),
        "bench_max_positions": int(args.bench_max_positions),
        "stockfish": args.stockfish or "",
        "save_to_drive": bool(args.save_to_drive),
        "download_zip": bool(args.download_zip),
    }
    if not cfg["username"] and not (getattr(args, "selftest", False) or args.prepare_only):
        raise SystemExit("provide a chess.com username: --username <name>  (try --help)")
    if cfg["max_games"] < 0 or cfg["holdout_games"] < 1:
        raise SystemExit("--max-games must be >= 0 and --holdout-games >= 1")
    if not (0.0 <= cfg["val_frac"] < 0.5):
        raise SystemExit("--val-frac must be in [0, 0.5)")
    if cfg["epochs"] < 1 and not cfg["skip_train"]:
        raise SystemExit("--epochs must be >= 1 (or use --skip-train)")
    if cfg["min_player_rating"] and cfg["max_player_rating"] and \
            cfg["min_player_rating"] > cfg["max_player_rating"]:
        raise SystemExit("--min-player-rating > --max-player-rating")
    return cfg


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Clone one chess.com player by fine-tuning Maia-2. "
                    "Optimised for a single run in Google Colab (GPU recommended).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = ap.add_argument_group("who / which games")
    g.add_argument("--username", default="", help="chess.com username to clone")
    g.add_argument("--max-games", type=int, default=None,
                   help="how many matching games to use, newest first (0 = all). Default by preset: quick 300, balanced 1000, full all")
    g.add_argument("--time-classes", default="bullet,blitz,rapid",
                   help="category filter: bullet,blitz,rapid,daily (comma list)")
    g.add_argument("--game-selection", choices=["newest", "oldest", "random"], default="newest",
                   help="newest = stream recent months and stop early (fastest)")
    g.add_argument("--color", choices=["both", "white", "black"], default="both",
                   help="clone only moves played with this colour (both = whole player)")
    g.add_argument("--rated-only", action="store_true", help="drop unrated games")
    g.add_argument("--holdout-games", type=int, default=25,
                   help="newest N games held out of training for the benchmark")
    g.add_argument("--val-frac", type=float, default=0.05, help="fraction of remaining games used for early stopping")
    g.add_argument("--since", default="", help="only games ending on/after YYYY-MM-DD")
    g.add_argument("--until", default="", help="only games ending on/before YYYY-MM-DD")
    g.add_argument("--min-player-rating", type=int, default=0, help="drop games where the player was rated below this (0 = any)")
    g.add_argument("--max-player-rating", type=int, default=0, help="drop games where the player was rated above this (0 = any)")
    g.add_argument("--games-file", default="", help="local games.jsonl instead of the chess.com API (same schema as scripts/download_games.py)")
    g.add_argument("--cache-dir", default="", help="monthly-archive JSON cache (default: <out-dir>/raw_cache)")
    g.add_argument("--refresh-cache", action="store_true", help="re-fetch monthly archives instead of using the cache")
    g.add_argument("--out-dir", default="", help="artifact directory (default: output/<username>_clone)")
    g = ap.add_argument_group("move filters (dataset quality)")
    g.add_argument("--min-clock", type=float, default=0.0, help="drop moves played with < N seconds left (0 = keep all; high values remove premove chaos)")
    g.add_argument("--skip-first-plies", type=int, default=0, help="ignore the first N plies of every game")
    g.add_argument("--max-ply", type=int, default=0, help="only learn from plies < N (0 = all; e.g. 40 = opening/middlegame specialist)")
    g = ap.add_argument_group("training")
    g.add_argument("--preset", choices=sorted(PRESETS), default="balanced",
                   help="fastfull = SIMPLE FAST FULL Maia: all weights train (freeze none), 3 epochs, compile on; "
                        "quick = frozen trunk, 2 epochs (fastest smoke-test); balanced = full fine-tune 4 epochs; "
                        "full = 6 epochs, all games")
    g.add_argument("--base", choices=["blitz", "rapid"], default="blitz", help="pretrained Maia-2 to start from")
    g.add_argument("--base-checkpoint", default="", help="local maia2 .pt (if the weights download is rate-limited)")
    g.add_argument("--epochs", type=int, default=None, help="override preset")
    g.add_argument("--lr", type=float, default=None, help="trunk lr (override preset; heads learn lr x --head-lr-mult)")
    g.add_argument("--head-lr-mult", type=float, default=3.0)
    g.add_argument("--freeze", choices=["none", "trunk", "heads"], default=None,
                   help="none = train all weights; trunk = CNN frozen (fast, small data); heads = CNN+transformer frozen")
    g.add_argument("--batch-size", type=int, default=0, help="0 = auto from GPU VRAM (T4 -> 512)")
    g.add_argument("--patience", type=int, default=None, help="early-stop after N epochs without val improvement")
    g.add_argument("--max-train-positions", type=int, default=0, help="cap training positions (0 = all)")
    g.add_argument("--max-val-positions", type=int, default=None, help="cap validation positions for speed (0 = all)")
    g.add_argument("--label-smoothing", type=float, default=0.0)
    g.add_argument("--value-coef", type=float, default=0.1, help="weight of auxiliary outcome (value) loss")
    g.add_argument("--wd", type=float, default=1e-4, help="AdamW weight decay")
    g.add_argument("--elo-shift", type=int, default=250,
                   help="added to chess.com ratings before Elo bucketing (Maia-2 was trained on Lichess ratings)")
    g.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="auto = CUDA if present else CPU")
    g.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                   help="torch.compile the model (on by default for --preset fastfull; auto-falls back on error; use --no-compile to disable)")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--resume", action="store_true", help="resume from <out-dir>/last.pt (after a Colab disconnect)")
    g.add_argument("--save-last", action=argparse.BooleanOptionalAction, default=True, help="save last.pt every epoch")
    g.add_argument("--skip-train", action="store_true", help="skip fine-tuning (benchmark = stock Maia-2 vs itself; smoke test)")
    g.add_argument("--prepare-only", action="store_true", help="download + encode + split only, then exit")
    g = ap.add_argument_group("benchmark / export / delivery")
    g.add_argument("--export-onnx", action=argparse.BooleanOptionalAction, default=True, help="export browser model (model.onnx + meta.json)")
    g.add_argument("--quantize", action=argparse.BooleanOptionalAction, default=True, help="int8-quantise ONNX matmuls (~90MB -> ~40MB)")
    g.add_argument("--bench-stockfish", choices=["auto", "on", "off"], default="auto",
                   help="small Stockfish strength check at the end (auto = only if a stockfish binary is found)")
    g.add_argument("--bench-sf-positions", type=int, default=50, help="held-out positions for the Stockfish check")
    g.add_argument("--bench-sf-depth", type=int, default=8)
    g.add_argument("--bench-temperature", type=float, default=1.0, help="temperature for sampled clone moves in the Stockfish check")
    g.add_argument("--bench-max-positions", type=int, default=0, help="cap held-out positions used in move-prediction benchmark (0 = all)")
    g.add_argument("--stockfish", default="", help="path to stockfish binary")
    g.add_argument("--save-to-drive", action="store_true", help="copy artifacts to /content/drive/MyDrive/maia2_clones/<user>/ if Drive is mounted")
    g.add_argument("--download-zip", action="store_true", help="in Colab, download clone_artifacts.zip to your machine")
    g = ap.add_argument_group("misc")
    g.add_argument("--no-install-deps", action="store_true", help="never pip-install; fail if a package is missing")
    g.add_argument("--selftest", action="store_true", help="run encoding/filter/split sanity checks and exit (no network, no weights)")
    return ap


# --------------------------------------------------------------------------- #
# Dependencies (lazy; Colab already has torch/numpy — never reinstall torch)
# --------------------------------------------------------------------------- #
def _pip(args: list[str]) -> None:
    print("  installing:", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=False)


def _missing(mod: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(mod) is None


def ensure_deps(need_model: bool, need_onnx: bool, install: bool = True) -> None:
    global np, chess, requests, torch, PIECE_TYPES
    import importlib
    todo = [m for m in ("numpy", "chess", "requests") if _missing(m)]
    if todo:
        if not install:
            raise SystemExit(f"missing packages {todo}; pip install numpy python-chess requests")
        _pip(["numpy", "python-chess", "requests"])
    np = importlib.import_module("numpy")
    chess = importlib.import_module("chess")
    importlib.import_module("chess.pgn")  # submodule is not auto-imported
    requests = importlib.import_module("requests")
    PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
    if need_model:
        if _missing("torch"):
            raise SystemExit("PyTorch not found. In Colab it is preinstalled — pick a GPU/CPU "
                             "runtime. Locally: pip install torch>=2.2 first.")
        torch = importlib.import_module("torch")
        extra = [m for m in ("einops", "gdown", "yaml", "pyzstd") if _missing(m)]
        if extra:
            if not install:
                raise SystemExit(f"missing maia2 runtime deps {extra}")
            _pip(["einops", "gdown", "pyyaml", "pyzstd"])
        if _missing("maia2"):
            if not install:
                raise SystemExit("missing package maia2 (pip install maia2 --no-deps --ignore-requires-python)")
            _pip(["maia2", "--no-deps", "--ignore-requires-python"])
    if need_onnx:
        miss = [m for m in ("onnx", "onnxruntime") if _missing(m)]
        if miss:
            if not install:
                raise SystemExit(f"missing {miss} for ONNX export")
            _pip(["onnx", "onnxruntime", "onnxscript"])


# --------------------------------------------------------------------------- #
# Board encoding (identical to scripts/common.py, one pass over piece_map)
# --------------------------------------------------------------------------- #
def _generate_pawn_promotions() -> list[str]:
    promos = []
    for f in "abcdefgh":
        for p in "qrbn":
            promos.append(f"{f}7{f}8{p}")
        if f != "a":
            for p in "qrbn":
                promos.append(f"{f}7{chr(ord(f) - 1)}8{p}")
        if f != "h":
            for p in "qrbn":
                promos.append(f"{f}7{chr(ord(f) + 1)}8{p}")
    return promos


def ensure_vocab() -> None:
    if ALL_MOVES:
        return
    moves = []
    for rank in range(8):
        for file in range(8):
            sq = chess.square(file, rank)
            for piece in (chess.QUEEN, chess.KNIGHT):
                b = chess.Board(None)
                b.set_piece_at(sq, chess.Piece(piece, chess.WHITE))
                moves.extend(m.uci() for m in b.legal_moves)
    ALL_MOVES.extend(moves + _generate_pawn_promotions())
    MOVE_TO_IDX.update({m: i for i, m in enumerate(ALL_MOVES)})


def mirror_move(uci: str) -> str:
    return uci[0] + str(9 - int(uci[1])) + uci[2] + str(9 - int(uci[3])) + uci[4:]


_CHAN = None  # (piece_type, colour) -> channel, built once chess is loaded


def board_to_planes(board: chess.Board):
    global _CHAN
    if _CHAN is None:
        _CHAN = {(pt, c): i + off for i, pt in enumerate(PIECE_TYPES)
                 for c, off in ((chess.WHITE, 0), (chess.BLACK, 6))}
    t = np.zeros((N_CHANNELS, 8, 8), dtype=np.uint8)
    for sq, piece in board.piece_map().items():
        r, c = divmod(sq, 8)
        t[_CHAN[(piece.piece_type, piece.color)], r, c] = 1
    if board.turn == chess.WHITE:
        t[12, :, :] = 1
    for i, has in enumerate((board.has_kingside_castling_rights(chess.WHITE),
                             board.has_queenside_castling_rights(chess.WHITE),
                             board.has_kingside_castling_rights(chess.BLACK),
                             board.has_queenside_castling_rights(chess.BLACK))):
        if has:
            t[13 + i, :, :] = 1
    if board.ep_square is not None:
        r, c = divmod(board.ep_square, 8)
        t[17, r, c] = 1
    return t


def encode_position(fen: str):
    """(planes uint8 (18,8,8), legal move indices, flipped) as Maia-2 sees it."""
    ensure_vocab()
    b = chess.Board(fen)
    flipped = b.turn == chess.BLACK
    if flipped:
        b = b.mirror()
    planes = board_to_planes(b)
    legal = [MOVE_TO_IDX[m.uci()] for m in b.legal_moves]
    return planes, legal, flipped


def elo_to_category(elo: float) -> int:
    if elo < ELO_START:
        return 0
    if elo >= ELO_END:
        return N_ELO_CATEGORIES - 1
    return 1 + int((elo - ELO_START) // ELO_STEP)


def elo_categories_np(elo, shift: int):
    e = np.asarray(elo, dtype=np.int64) + int(shift)
    cat = 1 + (e - ELO_START) // ELO_STEP
    cat = np.where(e < ELO_START, 0, cat)
    cat = np.where(e >= ELO_END, N_ELO_CATEGORIES - 1, cat)
    return cat.astype(np.int64)


def parse_clock(comment: str) -> float:
    m = _CLK_RE.search(comment or "")
    return -1.0 if not m else int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


# --------------------------------------------------------------------------- #
# Step 1 - fetch games (newest-first streaming; filters BEFORE PGN parsing)
# --------------------------------------------------------------------------- #
def player_side(rec: dict, user: str):
    """(colour chess.WHITE/BLACK, my dict, opp dict) or None if user not playing."""
    for colour, key, okey in ((chess.WHITE, "white", "black"), (chess.BLACK, "black", "white")):
        side = rec.get(key) or {}
        if (side.get("username") or "").lower() == user:
            return colour, side, rec.get(okey) or {}
    return None


def record_passes(rec: dict, cfg: dict, user: str) -> tuple[bool, str]:
    if rec.get("rules", "chess") != "chess" or not rec.get("pgn"):
        return False, "not a chess game / no PGN"
    if rec.get("time_class") not in cfg["time_classes"]:
        return False, "time class"
    if cfg["rated_only"] and not rec.get("rated"):
        return False, "unrated"
    end = int(rec.get("end_time") or 0)
    if cfg["since_ts"] and end < cfg["since_ts"]:
        return False, "before --since"
    if cfg["until_ts"] and end >= cfg["until_ts"]:
        return False, "after --until"
    side = player_side(rec, user)
    if side is None:
        return False, "player not in game"
    colour, me, _ = side
    if cfg["color"] == "white" and colour != chess.WHITE:
        return False, "colour filter"
    if cfg["color"] == "black" and colour != chess.BLACK:
        return False, "colour filter"
    rating = int(me.get("rating") or 0)
    if cfg["min_player_rating"] and rating and rating < cfg["min_player_rating"]:
        return False, "below --min-player-rating"
    if cfg["max_player_rating"] and rating and rating > cfg["max_player_rating"]:
        return False, "above --max-player-rating"
    return True, ""


def apply_game_limit(records: list[dict], cfg: dict) -> list[dict]:
    """records -> at most --max-games, honouring --game-selection (sorted asc by time)."""
    recs = sorted(records, key=lambda r: r.get("end_time") or 0)
    n = cfg["max_games"]
    if n and len(recs) > n:
        if cfg["game_selection"] == "newest":
            recs = recs[-n:]
        elif cfg["game_selection"] == "oldest":
            recs = recs[:n]
        else:  # random sample across the player's history, then re-sort
            idx = sorted(random.Random(cfg["seed"]).sample(range(len(recs)), n))
            recs = [recs[i] for i in idx]
    return recs


def _get_json(session, url: str, retries: int = 5):
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
        except requests.RequestException:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"giving up on {url}")


def fetch_games(cfg: dict, out_dir: Path):
    """-> (records asc by end_time, profile_info). Streaming newest-first."""
    user = cfg["username"]
    if cfg["games_file"]:
        path = Path(cfg["games_file"])
        raw = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        keep = [g for g in raw if record_passes(g, cfg, user)[0]]
        kept = apply_game_limit(keep, cfg)
        print(f"games file {path}: {len(raw)} raw -> {len(keep)} pass filters -> {len(kept)} used")
        return kept, {"username": user, "ratings": {}}

    cache = Path(cfg["cache_dir"] or (out_dir / "raw_cache"))
    cache.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers.update({"User-Agent": f"maia2-player-clone/1.0 (colab-fast-train; research)"})
    profile = _get_json(s, f"{API}/{user}")
    if profile is None:
        raise SystemExit(f"chess.com player '{user}' not found")
    stats = _get_json(s, f"{API}/{user}/stats") or {}
    ratings = {}
    for tc in VALID_TIME_CLASSES:
        blk = stats.get(f"chess_{tc}") or {}
        if "last" in blk:
            ratings[tc] = {"rating": blk["last"]["rating"], "best": (blk.get("best") or {}).get("rating"),
                           "record": blk.get("record")}
    info = {"username": profile.get("username", user), "url": profile.get("url"),
            "ratings": ratings, "fetched_at": datetime.now(timezone.utc).isoformat()}
    print(f"Player: {info['username']}"
          + "".join(f" | {tc} {r['rating']}" for tc, r in ratings.items()))

    archives = (_get_json(s, f"{API}/{user}/games/archives") or {}).get("archives", [])
    sel = cfg["game_selection"]
    order = list(reversed(archives)) if sel == "newest" else list(archives)
    if sel == "random":
        random.Random(cfg["seed"]).shuffle(order)
    limit = cfg["max_games"]
    collect_all = sel == "random" or not limit          # random needs the whole history to sample from
    kept: list[dict] = []
    for url in order:
        ym = "-".join(url.split("/")[-2:])
        cpath = cache / f"{ym}.json"
        if cpath.exists() and not cfg["refresh_cache"]:
            payload = json.loads(cpath.read_text(encoding="utf-8"))
        else:
            payload = _get_json(s, url) or {"games": []}
            cpath.write_text(json.dumps(payload), encoding="utf-8")
            time.sleep(0.2)  # be polite to the API
        month = payload.get("games", [])
        month.sort(key=lambda g: g.get("end_time") or 0, reverse=(sel == "newest"))
        for g in month:
            if not record_passes(g, cfg, user)[0]:
                continue
            kept.append({k: g.get(k) for k in
                         ("url", "uuid", "end_time", "time_class", "time_control",
                          "rules", "rated", "white", "black")} | {"pgn": g["pgn"]})
            if not collect_all and limit and len(kept) >= limit:
                break
        print(f"  {ym}: {len(month):4d} games in archive, {len(kept)} kept so far"
              + ("" if collect_all or not limit or len(kept) < limit else "  (limit reached — stopping)"))
        if not collect_all and limit and len(kept) >= limit:
            break
    kept = apply_game_limit(kept, cfg)
    print(f"using {len(kept)} games ({sel}, classes={','.join(cfg['time_classes'])})")
    return kept, info


# --------------------------------------------------------------------------- #
# Step 2 - PGN -> positions, split BY GAME (newest games held out)
# --------------------------------------------------------------------------- #
def extract_player_samples(rec: dict, cfg: dict, profile_ratings: dict):
    """Parse one game; return samples/meta for the cloned player's moves only."""
    user = cfg["username"]
    side = player_side(rec, user)
    if side is None:
        return None
    colour, me, opp = side
    game = chess.pgn.read_game(io.StringIO(rec["pgn"]))
    if game is None:
        return None
    score = RESULT_SCORE.get(game.headers.get("Result", "*"))
    if score is None:
        return None
    value = score if colour == chess.WHITE else -score

    tc = rec.get("time_class")
    prof = int((profile_ratings.get(tc) or {}).get("rating") or 0)
    r_me = int(me.get("rating") or prof or 1200)
    r_opp = int(opp.get("rating") or r_me)
    board, samples, sans, ply = game.board(), [], [], 0
    for node in game.mainline():
        move = node.move
        sans.append(board.san(move))
        if board.turn == colour and ply >= cfg["skip_first_plies"] \
                and (not cfg["max_ply"] or ply < cfg["max_ply"]):
            clk = parse_clock(node.comment)
            if not (cfg["min_clock"] > 0 and 0 <= clk < cfg["min_clock"]):
                samples.append((board.fen(), move.uci(), ply, clk))
        board.push(move)
        ply += 1
    if ply < 2:
        return None
    meta = {"url": rec.get("url"), "endTime": rec.get("end_time"), "timeClass": tc,
            "timeControl": rec.get("time_control"),
            "color": "white" if colour == chess.WHITE else "black",
            "result": game.headers.get("Result"), "playerResult": me.get("result"),
            "playerRating": r_me, "opponent": {"name": opp.get("username"), "rating": r_opp},
            "plies": ply, "moves": sans}
    return {"samples": samples, "meta": meta, "r_me": r_me, "r_opp": r_opp,
            "value": value, "is_white": colour == chess.WHITE, "pgn": rec["pgn"]}


def compute_game_split(n_games: int, cfg: dict):
    """(train, val, heldout) game indices. Held-out = the NEWEST games."""
    n_hold = min(cfg["holdout_games"], max(1, n_games // 5))
    held = list(range(n_games - n_hold, n_games))
    rest = list(range(n_games - n_hold))
    rng = random.Random(cfg["seed"])
    rng.shuffle(rest)
    n_val = int(round(len(rest) * cfg["val_frac"]))
    return sorted(rest[n_val:]), sorted(rest[:n_val]), held


class _Bucket:
    def __init__(self, keep_text=False):
        self.keep_text = keep_text
        self.planes, self.move, self.legal = [], [], []
        self.elo_self, self.elo_oppo, self.value = [], [], []
        self.ply, self.game, self.clock = [], [], []
        self.is_white, self.time_class = [], []
        self.fen, self.uci = [], []

    def add(self, gid, parsed, tc):
        for fen, uci, ply, clk in parsed["samples"]:
            planes, legal, flipped = encode_position(fen)
            self.planes.append(planes)
            self.move.append(MOVE_TO_IDX[mirror_move(uci) if flipped else uci])
            pad = np.full(MAX_LEGAL, -1, dtype=np.int16)
            pad[:len(legal)] = legal
            self.legal.append(pad)
            self.elo_self.append(parsed["r_me"]); self.elo_oppo.append(parsed["r_opp"])
            self.value.append(parsed["value"]); self.ply.append(ply)
            self.game.append(gid); self.clock.append(clk)
            self.is_white.append(parsed["is_white"]); self.time_class.append(tc)
            if self.keep_text:
                self.fen.append(fen); self.uci.append(uci)

    def finalize(self) -> dict:
        n = len(self.move)
        d = dict(
            planes=np.stack(self.planes) if n else np.zeros((0, 18, 8, 8), np.uint8),
            move=np.array(self.move, dtype=np.int64),
            legal=np.stack(self.legal) if n else np.zeros((0, MAX_LEGAL), np.int16),
            elo_self=np.array(self.elo_self, dtype=np.int64),
            elo_oppo=np.array(self.elo_oppo, dtype=np.int64),
            value=np.array(self.value, dtype=np.float32),
            ply=np.array(self.ply, dtype=np.int64),
            game=np.array(self.game, dtype=np.int64),
            clock=np.array(self.clock, dtype=np.float32),
            is_white=np.array(self.is_white, dtype=bool),
            time_class=np.array(self.time_class, dtype="U8"),
        )
        if self.keep_text:
            d["fen"] = np.array(self.fen, dtype="U110")
            d["uci"] = np.array(self.uci, dtype="U6")
        return d

    def __len__(self):
        return len(self.move)


def build_splits(records, cfg, profile_ratings, out_dir: Path):
    """Parse + encode + save train/val/heldout .npz (schema-compatible with scripts/)."""
    t0 = time.time()
    parsed = []
    for i, rec in enumerate(records):
        r = extract_player_samples(rec, cfg, profile_ratings)
        if r is not None and r["samples"]:
            parsed.append(r)
        if (i + 1) % 500 == 0:
            print(f"  parsed {i + 1}/{len(records)}")
    n = len(parsed)
    if n < 10:
        raise SystemExit(f"only {n} usable games after parsing/filters — loosen filters, "
                         "pick another category (--time-classes) or raise --max-games.")
    train_idx, val_idx, held_idx = compute_game_split(n, cfg)
    print(f"{n} usable games -> train {len(train_idx)} | val {len(val_idx)} | "
          f"held-out {len(held_idx)} (newest, never trained on)")

    buckets = {"train": _Bucket(), "val": _Bucket(), "heldout": _Bucket(keep_text=True)}
    assignment = {**{i: "train" for i in train_idx}, **{i: "val" for i in val_idx},
                  **{i: "heldout" for i in held_idx}}
    profiles: dict[str, dict] = {}
    for tc in cfg["time_classes"]:
        games = [parsed[i] for i in range(n) if assignment[i] != "heldout"
                 and parsed[i]["meta"]["timeClass"] == tc]
        if games:
            profiles[tc] = {"rating": games[-1]["r_me"], "games": len(games),
                            "positions": sum(len(g["samples"]) for g in games)}
    for gid, p in enumerate(parsed):
        buckets[assignment[gid]].add(gid, p, p["meta"]["timeClass"])

    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    for name, b in buckets.items():
        splits[name] = b.finalize()
        np.savez(data_dir / f"{name}.npz", **splits[name])   # uncompressed = fast
        print(f"  {name:8s}: {len(b):7d} positions")
    (data_dir / "heldout.pgn").write_text("\n\n".join(parsed[i]["pgn"] for i in held_idx), encoding="utf-8")
    summary = {"username": cfg["username"], "generated_at": datetime.now(timezone.utc).isoformat(),
               "time_classes": cfg["time_classes"],
               "games": {"train": len(train_idx), "val": len(val_idx), "heldout": len(held_idx)},
               "positions": {k: len(v["move"]) for k, v in splits.items()},
               "profiles": profiles, "min_clock": cfg["min_clock"], "seed": cfg["seed"],
               "config": {k: cfg[k] for k in ("max_games", "color", "rated_only", "game_selection",
                                               "skip_first_plies", "max_ply", "since", "until")}}
    (data_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    held_games = [{"id": i, **parsed[i]["meta"]} for i in held_idx]
    (out_dir / "heldout.json").write_text(json.dumps(
        {"username": cfg["username"], "generatedAt": summary["generated_at"], "games": held_games}),
        encoding="utf-8")
    print(f"encoded {sum(len(p['samples']) for p in parsed)} positions in {time.time() - t0:.1f}s")
    return splits, summary


# --------------------------------------------------------------------------- #
# GPU-resident tensors: batches are one index + cast, no DataLoader overhead
# --------------------------------------------------------------------------- #
def evenly_index(n: int, max_n: int):
    if not max_n or max_n >= n:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_n).round().astype(int))


def slice_rows(data: dict, idx) -> dict:
    return {k: (v[idx] if hasattr(v, "__len__") and len(v) == len(data["move"]) else v)
            for k, v in data.items()}


class TensorSplit:
    """Numeric split as tensors. On CUDA keeps uint8 planes (+ optional full
    legal masks) on the GPU; otherwise converts numpy batches on the fly."""

    def __init__(self, data: dict, device, elo_shift: int, gpu_resident: bool = True):
        self.data = data
        self.device = device
        self.n = len(data["move"])
        self.resident = bool(gpu_resident and str(device).startswith("cuda") and self.n)
        self.elo_self = elo_categories_np(data["elo_self"], elo_shift)
        self.elo_oppo = elo_categories_np(data["elo_oppo"], elo_shift)
        self.legal_mask_t = None
        if self.resident:
            t = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(device, dtype=dt, non_blocking=True)
            self.planes_t = t(data["planes"], torch.uint8)
            self.move_t = t(data["move"], torch.int64)
            self.value_t = t(data["value"], torch.float32)
            self.elo_self_t = t(self.elo_self, torch.int64)
            self.elo_oppo_t = t(self.elo_oppo, torch.int64)
            self.legal_t = t(data["legal"], torch.int64)
            mask_bytes = self.n * len(ALL_MOVES)
            free = torch.cuda.mem_get_info()[0] if str(device).startswith("cuda") else 0
            if mask_bytes <= 512 * 1024 * 1024 and mask_bytes < free * 0.25:
                m = torch.zeros(self.n, len(ALL_MOVES), dtype=torch.bool)
                idx = np.where(data["legal"] >= 0, data["legal"], 0)
                rows = np.repeat(np.arange(self.n), data["legal"].shape[1])
                valid = data["legal"].ravel() >= 0
                m[rows[valid], idx.ravel()[valid]] = True
                self.legal_mask_t = m.to(device, non_blocking=True)
                del self.legal_t  # mask replaces padded indices
            print(f"  GPU-resident split: {self.n} positions"
                  + (" (+ legal masks)" if self.legal_mask_t is not None else ""))

    def _mask_from_padded(self, legal_idx) -> torch.Tensor:
        b = legal_idx.shape[0]
        mask = torch.zeros(b, len(ALL_MOVES) + 1, dtype=torch.bool, device=legal_idx.device)
        idx = torch.where(legal_idx < 0, torch.full_like(legal_idx, len(ALL_MOVES)), legal_idx)
        mask.scatter_(1, idx, True)
        return mask[:, :len(ALL_MOVES)]

    def batch(self, idx) -> dict:
        if self.resident:
            it = idx if isinstance(idx, torch.Tensor) else torch.as_tensor(np.asarray(idx), device=self.device)
            mask = self.legal_mask_t[it] if self.legal_mask_t is not None \
                else self._mask_from_padded(self.legal_t[it])
            return dict(boards=self.planes_t[it].float(), move=self.move_t[it],
                        elo_self=self.elo_self_t[it], elo_oppo=self.elo_oppo_t[it],
                        legal_mask=mask, value=self.value_t[it])
        t = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(
            self.device, dtype=dt, non_blocking=True)
        mask = self._mask_from_padded(t(self.data["legal"][idx], torch.int64))
        return dict(boards=t(self.data["planes"][idx], torch.float32),
                    move=t(self.data["move"][idx], torch.int64),
                    elo_self=t(self.elo_self[idx], torch.int64),
                    elo_oppo=t(self.elo_oppo[idx], torch.int64),
                    legal_mask=mask, value=t(self.data["value"][idx], torch.float32))


def get_device(name: str):
    if name == "cuda" and not torch.cuda.is_available():
        print("  ! --device cuda requested but no GPU visible; falling back to CPU")
        name = "auto"
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name), name


def autocast_ctx(kind: str, enabled: bool = True):
    if not enabled or kind == "cpu":
        return contextlib.nullcontext(), None
    if torch.cuda.get_device_capability()[0] >= 8:   # Ampere+: bf16, no scaler
        return torch.autocast("cuda", dtype=torch.bfloat16), None
    return (torch.autocast("cuda", dtype=torch.float16),
            torch.amp.GradScaler("cuda"))            # T4 / older: fp16 + scaler


def _sync(kind):
    if kind == "cuda":
        torch.cuda.synchronize()


def build_maia2():
    from importlib.resources import as_file, files
    from maia2.main import MAIA2Model
    from maia2.utils import create_elo_dict, parse_args
    with as_file(files("maia2.configs").joinpath("maia2-training.yaml")) as p:
        cfg = parse_args(p)
    return MAIA2Model(len(ALL_MOVES), create_elo_dict(), cfg)


def _strip(sd):
    return {k.removeprefix("module."): v for k, v in sd.items()}


def load_base(cfg: dict):
    if cfg["base_checkpoint"]:
        model = build_maia2()
        ck = torch.load(cfg["base_checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(_strip(ck.get("model_state_dict", ck)))
        return model
    from maia2 import model as maia_model
    return maia_model.from_pretrained(type=cfg["base"], device="cpu",
                                      save_root=str(Path(cfg["out_dir"]) / "models"))


def evaluate_details(model, split: TensorSplit, kind: str, bs: int, amp: bool = True):
    """Move-prediction metrics (+ per-position rank/NLL arrays)."""
    model.eval()
    ranks, nlls = [], []
    ctx, _ = autocast_ctx(kind, amp)
    with torch.no_grad():
        for s in range(0, split.n, bs):
            b = split.batch(np.arange(s, min(s + bs, split.n)))
            with ctx:
                logits, _, _ = model(b["boards"], b["elo_self"], b["elo_oppo"])
            lg = logits.float().masked_fill(~b["legal_mask"], -1e9)
            true = lg.gather(1, b["move"][:, None])
            ranks.append(((lg > true).sum(1) + 1).cpu())
            nlls.append((-(true.squeeze(1) - torch.logsumexp(lg, dim=1))).cpu())
            _sync(kind)
    if not ranks:  # empty split
        z = np.zeros(0)
        return dict(n=0, top1=0.0, top3=0.0, top5=0.0, nll=0.0, perplexity=0.0), z, z
    rank = torch.cat(ranks).numpy()
    nll = torch.cat(nlls).numpy()
    return metrics_from_arrays(rank, nll), rank, nll


def metrics_from_arrays(rank, nll, mask=None) -> dict:
    rank = np.asarray(rank) if mask is None else np.asarray(rank)[mask]
    nll = np.asarray(nll) if mask is None else np.asarray(nll)[mask]
    if len(rank) == 0:
        return {"n": 0, "top1": 0.0, "top3": 0.0, "top5": 0.0, "nll": 0.0, "perplexity": 0.0}
    return {"n": int(len(rank)), "top1": float((rank <= 1).mean()),
            "top3": float((rank <= 3).mean()), "top5": float((rank <= 5).mean()),
            "nll": float(nll.mean()), "perplexity": float(np.exp(nll.mean()))}


def set_freeze(model, mode: str):
    for p in model.parameters():
        p.requires_grad = True
    frozen = []
    if mode in ("trunk", "heads"):
        frozen += [model.chess_cnn, model.to_patch_embedding]
        model.pos_embedding.requires_grad = False
    if mode == "heads":
        frozen += [model.transformer]
    for m in frozen:
        for p in m.parameters():
            p.requires_grad = False
    return frozen


def auto_batch_size(cfg: dict, kind: str, n_train: int) -> int:
    if cfg["batch_size"] > 0:
        return cfg["batch_size"]
    if kind != "cuda":
        return min(64, n_train)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bs = 1024 if vram_gb >= 30 else 512 if vram_gb >= 12 else 256 if vram_gb >= 6 else 128
    return max(16, min(bs, n_train))


def _cpu_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def _cpu_clone(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# --------------------------------------------------------------------------- #
# Step 3 - fine-tune (identical objective to scripts/finetune.py, fused steps)
# --------------------------------------------------------------------------- #
def train_clone(cfg: dict, splits: dict, summary: dict, out_dir: Path) -> dict:
    torch.manual_seed(cfg["seed"])
    np_rng = np.random.default_rng(cfg["seed"])
    device, kind = get_device(cfg["device"])
    if kind == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        print(f"device: cuda ({torch.cuda.get_device_name(0)}, "
              f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB)")
    else:
        print("device: cpu (switch to a GPU runtime in Colab for a fast run; "
              "--preset quick is the CPU recipe)")

    val_data = splits["val"]
    if cfg["max_val_positions"]:
        val_data = slice_rows(val_data, evenly_index(len(val_data["move"]), cfg["max_val_positions"]))
    train_split = TensorSplit(splits["train"], device, cfg["elo_shift"])
    val_split = TensorSplit(val_data, device, cfg["elo_shift"])
    n = train_split.n
    if cfg["max_train_positions"] and cfg["max_train_positions"] < n:
        keep = np.sort(np_rng.choice(n, size=cfg["max_train_positions"], replace=False))
        train_split = TensorSplit(slice_rows(splits["train"], keep), device, cfg["elo_shift"])
        n = train_split.n
    bs = auto_batch_size(cfg, kind, n)
    print(f"train {n} positions | val {val_split.n} | batch-size {bs} | preset {cfg['preset']} "
          f"(epochs {cfg['epochs']}, freeze {cfg['freeze']}, lr {cfg['lr']:g})")

    model = load_base(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded Maia-2 '{cfg['base']}' ({n_params / 1e6:.1f}M params)")
    base_state = _cpu_clone(model)
    model.to(device)
    tuned_model = model
    history = []
    start_epoch, best_loss, best_state, best_epoch = 1, math.inf, None, 0

    if cfg["skip_train"]:
        print("--skip-train: saving the stock base model as the 'clone'")
        base_val, _, _ = evaluate_details(model, val_split, kind, bs)
        best_state, best_loss = base_state, base_val["nll"]
        history = [{"epoch": 0, **base_val}]
        final_val = base_val
    else:
        frozen = set_freeze(model, cfg["freeze"])
        base_val, _, _ = evaluate_details(model, val_split, kind, bs)
        print(f"[base ] val top1 {base_val['top1']:.3f}  top3 {base_val['top3']:.3f}  ppl {base_val['perplexity']:.2f}")
        history.append({"epoch": 0, **base_val})
        best_loss = base_val["nll"]

        head, trunk = [], []
        for name, p in model.named_parameters():
            if p.requires_grad:
                (head if name.startswith(HEAD_PREFIXES) else trunk).append(p)
        groups = ([{"params": trunk, "lr": cfg["lr"]}] if trunk else []) + \
                 [{"params": head, "lr": cfg["lr"] * cfg["head_lr_mult"]}]
        try:
            opt = torch.optim.AdamW(groups, weight_decay=cfg["wd"],
                                    fused=(kind == "cuda"))
        except TypeError:
            opt = torch.optim.AdamW(groups, weight_decay=cfg["wd"])
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]

        # Optional torch.compile, warmed up on one batch with safe fallback.
        train_model = model
        if cfg["compile"] and kind == "cuda":
            try:
                cand = torch.compile(model, mode="reduce-overhead")
                b0 = train_split.batch(np.arange(min(bs, n)))
                ctx0, _ = autocast_ctx(kind, True)
                with ctx0:
                    lg0, _, _ = cand(b0["boards"], b0["elo_self"], b0["elo_oppo"])
                    lg0.float().masked_fill(~b0["legal_mask"], -1e9).mean().backward()
                opt.zero_grad(set_to_none=True)
                train_model = cand
                print("torch.compile: on")
            except Exception as e:
                print(f"torch.compile failed ({type(e).__name__}); continuing without it")
                opt.zero_grad(set_to_none=True)
                train_model = model

        steps_per_epoch = max(1, n // bs)
        total = steps_per_epoch * cfg["epochs"]
        warm = max(1, int(0.05 * total))
        ctx, scaler = autocast_ctx(kind, True)

        def lr_at(step):
            if step < warm:
                return (step + 1) / warm
            prog = (step - warm) / max(1, total - warm)
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))

        # Resume (weights + best-tracking only; optimiser/schedule restart —
        # good enough to survive a disconnect, documented behaviour).
        if cfg["resume"]:
            last = out_dir / "last.pt"
            if last.exists():
                ck = torch.load(last, map_location="cpu", weights_only=False)
                model.load_state_dict(_strip(ck["model_state_dict"]))
                start_epoch = int(ck.get("epoch", 0)) + 1
                best_loss = float(ck.get("best_loss", best_loss))
                try:
                    best_state = _strip(ck["best_state_dict"]) if ck.get("best_state_dict") else None
                except Exception:
                    best_state = None
                history = ck.get("history", history)
                print(f"resumed from {last}: next epoch {start_epoch}")
            else:
                print(f"--resume but no {last}; starting fresh")

        bad, step, t0 = 0, (start_epoch - 1) * steps_per_epoch, time.time()
        epoch = start_epoch - 1
        log_every = max(1, steps_per_epoch // 10)
        for epoch in range(start_epoch, cfg["epochs"] + 1):
            train_model.train()
            for m in frozen:
                m.eval()
            perm = np_rng.permutation(n)
            run_loss = run_acc = seen = 0
            for i in range(steps_per_epoch):
                b = train_split.batch(perm[i * bs:(i + 1) * bs])
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * lr_at(step)
                with ctx:
                    logits, _, v_pred = train_model(b["boards"], b["elo_self"], b["elo_oppo"])
                lg = logits.float().masked_fill(~b["legal_mask"], -1e9)
                loss_move = torch.nn.functional.cross_entropy(
                    lg, b["move"], label_smoothing=cfg["label_smoothing"])
                loss = loss_move + cfg["value_coef"] * torch.nn.functional.mse_loss(
                    v_pred.float(), b["value"])
                opt.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                _sync(kind)
                step += 1
                run_loss += float(loss_move.detach().cpu()) * b["move"].shape[0]
                run_acc += float((lg.argmax(1) == b["move"]).float().mean().detach().cpu()) * b["move"].shape[0]
                seen += b["move"].shape[0]
                if (i + 1) % log_every == 0 or i == steps_per_epoch - 1:
                    el = time.time() - t0
                    eta = el / max(step, 1) * (total - step)
                    print(f"  ep {epoch} step {i + 1:4d}/{steps_per_epoch}  "
                          f"loss {run_loss / max(seen, 1):.3f}  acc {run_acc / max(seen, 1):.3f}  "
                          f"({el:.0f}s, ETA {eta:.0f}s)", end="\r", flush=True)
            va, _, _ = evaluate_details(model, val_split, kind, bs)
            history.append({"epoch": epoch, "train_loss": run_loss / max(seen, 1), **va})
            flag = ""
            if va["nll"] < best_loss - 1e-4:
                best_loss, best_epoch, bad = va["nll"], epoch, 0
                best_state = _cpu_clone(model)
                flag = "  * best"
            else:
                bad += 1
            print(f"\n[ep {epoch}] train loss {run_loss / max(seen, 1):.3f} | val top1 {va['top1']:.3f} "
                  f"top3 {va['top3']:.3f} ppl {va['perplexity']:.2f}{flag}")
            if cfg["save_last"]:
                torch.save({"model_state_dict": _cpu_state(model),
                            "best_state_dict": best_state, "epoch": epoch,
                            "best_loss": best_loss, "history": history},
                           out_dir / "last.pt")
            if bad >= cfg["patience"]:
                print(f"early stop (no val improvement for {cfg['patience']} epochs)")
                break
        train_seconds = round(time.time() - t0, 1)
        if best_state is None:
            print("warning: fine-tuning never beat the base on val; saving final weights")
            best_state, best_epoch = _cpu_state(model), epoch
        model.load_state_dict(best_state)
        final_val = evaluate_details(model, val_split, kind, bs)[0]

    meta = {"username": cfg["username"], "base": cfg["base"], "elo_shift": cfg["elo_shift"],
            "profiles": summary["profiles"], "time_classes": cfg["time_classes"],
            "train_positions": n, "params": n_params, "best_epoch": best_epoch,
            "val_base": base_val, "val_finetuned": final_val,
            "device": kind, "config": cfg}
    if not cfg["skip_train"]:
        meta["train_seconds"] = train_seconds
    torch.save({"model_state_dict": best_state, "meta": meta}, out_dir / "best.pt")
    (out_dir / "train_log.json").write_text(
        json.dumps({"meta": meta, "history": history}, indent=2), encoding="utf-8")
    print(f"\nsaved {out_dir / 'best.pt'} (best epoch {best_epoch})")
    print(f"val top-1: base {base_val['top1']:.3f} -> clone {final_val['top1']:.3f}   "
          f"perplexity {base_val['perplexity']:.2f} -> {final_val['perplexity']:.2f}")
    return {"model": tuned_model, "raw_model": model, "device": device, "kind": kind,
            "meta": meta, "history": history, "base_state": base_state, "batch_size": bs}


# --------------------------------------------------------------------------- #
# Step 4 - small benchmark: held-out move prediction + speed + (opt.) Stockfish
# --------------------------------------------------------------------------- #
def _phase_labels(data: dict):
    pieces = data["planes"][:, :12].reshape(len(data["move"]), -1).sum(1)
    return np.where(data["ply"] < 20, "opening",
                    np.where(pieces <= 14, "endgame", "middlegame"))


def _slice_from_details(rank, nll, mask) -> dict:
    return metrics_from_arrays(rank, nll, mask)


def _full_eval(model, data, split: TensorSplit, kind, bs):
    m, rank, nll = evaluate_details(model, split, kind, bs)
    phases = _phase_labels(data)
    out = dict(m)
    out["by_phase"] = {p: _slice_from_details(rank, nll, phases == p)
                       for p in ("opening", "middlegame", "endgame")}
    out["by_color"] = {c: _slice_from_details(rank, nll, data["is_white"] == (c == "white"))
                       for c in ("white", "black")}
    classes = sorted(set(str(x) for x in data["time_class"]))
    if len(classes) > 1:
        out["by_time_class"] = {c: _slice_from_details(rank, nll, data["time_class"] == c)
                                for c in classes}
    return out


def _policy_probs(model, split: TensorSplit, idx, kind, bs, temperature=1.0):
    model.eval()
    ctx, _ = autocast_ctx(kind, True)
    chunks = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            b = split.batch(np.asarray(idx[s:s + bs]))
            with ctx:
                logits, _, _ = model(b["boards"], b["elo_self"], b["elo_oppo"])
            lg = logits.float().masked_fill(~b["legal_mask"], -1e9) / max(temperature, 1e-4)
            chunks.append(torch.softmax(lg, dim=1).cpu())
            _sync(kind)
    return torch.cat(chunks).numpy() if chunks else np.zeros((0, len(ALL_MOVES)), np.float32)


def _speed_bench(model, split: TensorSplit, kind, bs, max_positions=1024):
    idx = np.arange(min(split.n, max_positions))
    if len(idx) == 0:
        return {"n": 0, "positions_per_sec": 0.0, "ms_per_position": 0.0}
    _policy_probs(model, split, idx[:min(bs, len(idx))], kind, bs)  # warm-up
    t0 = time.perf_counter()
    _policy_probs(model, split, idx, kind, bs)
    _sync(kind)
    dt = max(time.perf_counter() - t0, 1e-9)
    return {"n": int(len(idx)), "positions_per_sec": round(len(idx) / dt, 1),
            "ms_per_position": round(1000 * dt / len(idx), 2)}


def _try_install_stockfish() -> str:
    if not sys.platform.startswith("linux") or not shutil.which("apt-get"):
        return ""
    try:
        subprocess.run(["apt-get", "-qq", "update"], timeout=180, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["apt-get", "-qq", "install", "-y", "stockfish"], timeout=300,
                       check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        return ""
    return shutil.which("stockfish") or ""


def _cp_stats(losses) -> dict:
    a = np.asarray(losses, dtype=float)
    if len(a) == 0:
        return {"n": 0, "acpl": 0.0, "inaccuracy": 0.0, "mistake": 0.0, "blunder": 0.0}
    return {"n": int(len(a)), "acpl": float(a.mean()),
            "inaccuracy": float(((a >= 50) & (a < 100)).mean()),
            "mistake": float(((a >= 100) & (a < 200)).mean()),
            "blunder": float((a >= 200).mean())}


def _stockfish_bench(cfg, clone, base_model, held_data, held_split):
    import chess.engine
    path = cfg["stockfish"] or shutil.which("stockfish") or ""
    if not path and cfg["bench_stockfish"] == "on":
        print("  stockfish not found, trying apt-get install…")
        path = _try_install_stockfish()
    if not path:
        return {"skipped": True, "reason": "no stockfish binary found "
                "(install it or pass --stockfish PATH; in Colab: apt-get install -y stockfish)"}
    n = held_split.n
    if n == 0:
        return {"skipped": True, "reason": "no held-out positions"}
    rng = np.random.default_rng(cfg["seed"])
    idx = np.sort(rng.choice(n, size=min(cfg["bench_sf_positions"], n), replace=False))
    device, kind, bs = clone["device"], clone["kind"], clone["batch_size"]
    def sampled(model):
        p = _policy_probs(model, held_split, idx, kind, bs, cfg["bench_temperature"])
        out_s, out_g = [], []
        for row, i in enumerate(idx):
            probs = p[row] / max(p[row].sum(), 1e-12)
            flip = not bool(held_data["is_white"][i])
            conv = (lambda k: mirror_move(ALL_MOVES[k])) if flip else (lambda k: ALL_MOVES[k])
            out_s.append(conv(int(rng.choice(len(probs), p=probs))))
            out_g.append(conv(int(probs.argmax())))
        return out_s, out_g
    clone_s, clone_g = sampled(clone["raw_model"])
    base_s, _ = sampled(base_model)
    engine = chess.engine.SimpleEngine.popen_uci([path])
    limit = chess.engine.Limit(depth=cfg["bench_sf_depth"])
    losses = {"player": [], "clone_sampled": [], "clone_greedy": [], "base_sampled": []}

    def score(board, uci):
        info = engine.analyse(board, limit, root_moves=[chess.Move.from_uci(uci)])
        return max(-1000, min(1000, info["score"].pov(board.turn).score(mate_score=1000)))

    t0 = time.time()
    try:
        for row, i in enumerate(idx):
            board = chess.Board(str(held_data["fen"][i]))
            best = max(-1000, min(1000, engine.analyse(board, limit)["score"]
                                 .pov(board.turn).score(mate_score=1000)))
            for key, mv in (("player", str(held_data["uci"][i])), ("clone_sampled", clone_s[row]),
                            ("clone_greedy", clone_g[row]), ("base_sampled", base_s[row])):
                losses[key].append(max(0, best - score(board, mv)))
            if (row + 1) % 25 == 0:
                print(f"  stockfish {row + 1}/{len(idx)} ({time.time() - t0:.0f}s)")
    finally:
        engine.quit()
    return {"depth": cfg["bench_sf_depth"], "temperature": cfg["bench_temperature"],
            "positions": int(len(idx)), **{k: _cp_stats(v) for k, v in losses.items()}}


def _pct(x):
    return f"{100 * x:.1f}%"


def build_benchmark(cfg, clone: dict, splits: dict, summary: dict, out_dir: Path) -> dict:
    print("\n--- benchmark (held-out games the clone never saw) ---")
    held_data = slice_rows(splits["heldout"], evenly_index(len(splits["heldout"]["move"]),
                                                           cfg["bench_max_positions"]))
    device, kind, bs = clone["device"], clone["kind"], clone["batch_size"]
    held_split = TensorSplit(held_data, device, cfg["elo_shift"])
    base_model = build_maia2()
    base_model.load_state_dict(clone["base_state"])
    base_model.to(device)
    tuned = clone["raw_model"]
    report = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "username": cfg["username"],
        "heldoutGames": int(len(np.unique(held_data["game"]))),
        "heldoutPositions": int(held_split.n),
        "heldoutPositionsTotal": int(len(splits["heldout"]["move"])),
        "eloShift": cfg["elo_shift"], "trainPositions": clone["meta"]["train_positions"],
        "baseModel": f"maia2-{cfg['base']}", "epochs": clone["meta"]["best_epoch"],
        "validation": {"base": clone["meta"]["val_base"], "finetuned": clone["meta"]["val_finetuned"]},
    }
    report["base"] = _full_eval(base_model, held_data, held_split, kind, bs)
    report["finetuned"] = _full_eval(tuned, held_data, held_split, kind, bs)
    for name in ("base", "finetuned"):
        r = report[name]
        print(f"  {name:10s} top1 {_pct(r['top1'])} top3 {_pct(r['top3'])} "
              f"top5 {_pct(r['top5'])} ppl {r['perplexity']:.2f} (n={r['n']})")
    report["speed"] = _speed_bench(tuned, held_split, kind, bs)
    print(f"  speed: {report['speed']['positions_per_sec']:.0f} positions/s "
          f"({report['speed']['ms_per_position']:.2f} ms/position, batch {bs})")

    if cfg["bench_stockfish"] != "off":
        print("  Stockfish strength check (player vs sampled clone)…")
        try:
            report["strength"] = _stockfish_bench(cfg, clone, base_model, held_data, held_split)
        except Exception as e:  # benchmark must never sink a finished training run
            report["strength"] = {"skipped": True, "reason": f"{type(e).__name__}: {e}"}
        s = report.get("strength") or {}
        if not s.get("skipped"):
            for k in ("player", "clone_sampled", "base_sampled"):
                v = s[k]
                print(f"    {k:15s} ACPL {v['acpl']:6.1f}  blunders {100 * v['blunder']:.1f}%")
        else:
            print(f"  strength check skipped: {s.get('reason')}")
    base_model.to("cpu")
    del base_model
    if kind == "cuda":
        torch.cuda.empty_cache()

    verdict = []
    d = report["finetuned"]["top1"] - report["base"]["top1"]
    verdict.append(f"Clone predicts the player's held-out moves at top-1 {_pct(report['finetuned']['top1'])} "
                   f"vs stock Maia-2 {_pct(report['base']['top1'])} ({d * 100:+.1f} pp).")
    op = report["finetuned"].get("by_phase", {}).get("opening") or {}
    opb = report["base"].get("by_phase", {}).get("opening") or {}
    if op.get("n"):
        verdict.append(f"Opening repertoire: top-1 {_pct(op['top1'])} vs base {_pct(opb.get('top1', 0))} "
                       f"(n={op['n']}).")
    s = report.get("strength") or {}
    if not s.get("skipped") and "clone_sampled" in s:
        verdict.append(f"Strength (Stockfish depth {s['depth']}, {s['positions']} positions): clone ACPL "
                       f"{s['clone_sampled']['acpl']:.0f} vs player {s['player']['acpl']:.0f} vs stock "
                       f"{s['base_sampled']['acpl']:.0f} — {s['clone_sampled']['blunder'] * 100:.1f}% clone blunders "
                       f"vs {s['player']['blunder'] * 100:.1f}% for the real player "
                       f"(temperature {s['temperature']} keeps the clone human-weak).")
    if d <= 0 and not cfg["skip_train"]:
        verdict.append("No held-out gain: try more games (--max-games), a single category "
                       "(--time-classes bullet), or --freeze trunk if the data is small.")
    report["verdict"] = verdict
    md = render_benchmark_md(report, cfg)
    (out_dir / "benchmark.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (out_dir / "benchmark.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    return report


def render_benchmark_md(report: dict, cfg: dict) -> str:
    b, f = report["base"], report["finetuned"]
    lines = [f"# Clone benchmark — {report['username']}",
             "",
             f"Held-out: {report['heldoutGames']} newest games, {report['heldoutPositions']} player moves "
             f"(never trained on). Base: {report['baseModel']}.",
             "",
             "| Held-out move prediction | Stock Maia-2 | **Clone** | Δ |",
             "|---|---|---|---|",
             f"| Top-1 (exact move) | {_pct(b['top1'])} | **{_pct(f['top1'])}** | {100 * (f['top1'] - b['top1']):+.1f} pp |",
             f"| Top-3 | {_pct(b['top3'])} | **{_pct(f['top3'])}** | {100 * (f['top3'] - b['top3']):+.1f} pp |",
             f"| Top-5 | {_pct(b['top5'])} | **{_pct(f['top5'])}** | {100 * (f['top5'] - b['top5']):+.1f} pp |",
             f"| Perplexity (↓ better) | {b['perplexity']:.2f} | **{f['perplexity']:.2f}** | {f['perplexity'] - b['perplexity']:+.2f} |",
             ""]
    if f.get("by_phase"):
        lines += ["| Phase | n | Base top-1 | Clone top-1 |", "|---|---|---|---|"]
        for p in ("opening", "middlegame", "endgame"):
            bf, ff = b["by_phase"].get(p) or {}, f["by_phase"].get(p) or {}
            if ff.get("n"):
                lines.append(f"| {p} | {ff['n']} | {_pct(bf.get('top1', 0))} | **{_pct(ff['top1'])}** |")
        lines.append("")
    sp = report.get("speed") or {}
    if sp.get("n"):
        lines += [f"Inference speed: **{sp['positions_per_sec']:.0f} positions/s** "
                  f"({sp['ms_per_position']:.2f} ms/position).", ""]
    s = report.get("strength") or {}
    if s:
        if s.get("skipped"):
            lines += [f"Stockfish strength check: skipped ({s.get('reason')}).", ""]
        else:
            lines += [f"## Strength match (Stockfish depth {s['depth']}, {s['positions']} positions sampled)",
                      "",
                      "| Whose move | ACPL ↓ | Inaccuracies | Mistakes | Blunders |",
                      "|---|---|---|---|---|"]
            for key, label in (("player", "Real player"), ("clone_sampled", "Clone (sampled, T=1)"),
                               ("clone_greedy", "Clone (best guess)"), ("base_sampled", "Stock Maia-2 (sampled)")):
                v = s[key]
                lines.append(f"| {label} | {v['acpl']:.1f} | {_pct(v['inaccuracy'])} | "
                             f"{_pct(v['mistake'])} | {_pct(v['blunder'])} |")
            lines.append("")
    lines.append("## Verdict")
    lines += [f"- {v}" for v in report.get("verdict", [])]
    lines += ["",
              "## Use the clone",
              "- PyTorch: `best.pt` (`model_state_dict` + `meta`) — load into `maia2`'s `MAIA2Model`.",
              "- Browser/site: `model.onnx` + `meta.json` (copy into `public/model/` in this repo).",
              f"- Config: `{cfg['username']}`, games≤{cfg['max_games'] or 'all'} "
              f"({','.join(cfg['time_classes'])}, {cfg['game_selection']}, colour={cfg['color']}), "
              f"preset={cfg['preset']}, base=maia2-{cfg['base']}, elo-shift={cfg['elo_shift']}.",
              ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Step 5 - ONNX export (meta.json schema matches src/lib/types.ts) + zip
# --------------------------------------------------------------------------- #
def export_onnx(cfg, clone, splits, summary, out_dir: Path) -> dict:
    model = clone["raw_model"].eval().cpu()
    meta = clone["meta"]
    final_dir = out_dir / "public_model"
    final_dir.mkdir(parents=True, exist_ok=True)
    fp32 = final_dir / "model_fp32.onnx"
    final = final_dir / "model.onnx"
    example = (torch.zeros(2, 18, 8, 8), torch.zeros(2, dtype=torch.long),
               torch.zeros(2, dtype=torch.long))
    class _Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, boards, elo_self, elo_oppo):
            logits, _, value = self.m(boards, elo_self, elo_oppo)
            return logits, value

    wrapper = _Wrapper(model).eval()
    try:
        torch.onnx.export(wrapper, example, str(fp32),
                          input_names=["boards", "elo_self", "elo_oppo"],
                          output_names=["policy", "value"], opset_version=17,
                          dynamic_axes={n: {0: "batch"} for n in
                                        ("boards", "elo_self", "elo_oppo", "policy", "value")},
                          dynamo=False)
    except Exception as e:
        print(f"  legacy ONNX exporter failed ({type(e).__name__}); trying dynamo exporter")
        bdim = torch.export.Dim("batch", min=1, max=1024)
        torch.onnx.export(wrapper, example, str(fp32),
                          input_names=["boards", "elo_self", "elo_oppo"],
                          output_names=["policy", "value"], opset_version=18, dynamo=True,
                          dynamic_shapes=({0: bdim}, {0: bdim}, {0: bdim}))
    quantized = False
    if cfg["quantize"]:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic
            quantize_dynamic(str(fp32), str(final), weight_type=QuantType.QInt8,
                             op_types_to_quantize=["MatMul"])
            quantized = True
        except Exception as e:
            print(f"  quantisation failed ({type(e).__name__}); shipping fp32 ONNX")
    if not quantized:
        shutil.copy(fp32, final)

    # --- self-test: PyTorch vs ONNX Runtime top-1 agreement -------------------
    import onnxruntime as ort
    shift = cfg["elo_shift"]
    held = splits["heldout"]
    rng = np.random.default_rng(0)
    pick = rng.choice(len(held["move"]), size=min(12, len(held["move"])), replace=False) \
        if len(held["move"]) else np.array([], dtype=int)
    cases = [("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, 0, None)]
    for i in pick:
        cases.append((str(held["fen"][i]), elo_to_category(int(held["elo_self"][i]) + shift),
                      elo_to_category(int(held["elo_oppo"][i]) + shift), int(i)))

    def torch_probs(fen, cs, co):
        planes, legal, flipped = encode_position(fen)
        with torch.no_grad():
            logits, _, value = model(torch.from_numpy(planes[None]).float(),
                                     torch.tensor([cs]), torch.tensor([co]))
        lg = np.full(len(ALL_MOVES), -np.inf, dtype=np.float32)
        lg[legal] = logits[0].float().numpy()[legal]
        p = np.exp(lg - lg.max()); p /= p.sum()
        return p, float(value[0]), flipped

    def ort_probs(sess, fen, cs, co):
        planes, legal, flipped = encode_position(fen)
        pol, val = sess.run(None, {"boards": planes[None].astype(np.float32),
                                   "elo_self": np.array([cs], np.int64),
                                   "elo_oppo": np.array([co], np.int64)})
        lg = np.full(len(ALL_MOVES), -np.inf, dtype=np.float32)
        lg[legal] = pol[0][legal]
        p = np.exp(lg - lg.max()); p /= p.sum()
        return p, float(val[0]), flipped

    def tops(p, flipped):
        return [[mirror_move(ALL_MOVES[i]) if flipped else ALL_MOVES[i], round(float(p[i]), 5)]
                for i in np.argsort(-p)[:5]]

    sess32 = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    sess_final = ort.InferenceSession(str(final), providers=["CPUExecutionProvider"])
    agree32 = agree_q = 0
    recs32, recs_q = [], []
    for fen, cs, co, _ in cases:
        pt, _, flipped = torch_probs(fen, cs, co)
        p32, v32, _ = ort_probs(sess32, fen, cs, co)
        pq, vq, _ = ort_probs(sess_final, fen, cs, co)
        agree32 += int(pt.argmax() == p32.argmax())
        agree_q += int(pt.argmax() == pq.argmax())
        recs32.append({"fen": fen, "catSelf": cs, "catOppo": co, "top": tops(p32, flipped), "value": round(v32, 4)})
        recs_q.append({"fen": fen, "catSelf": cs, "catOppo": co, "top": tops(pq, flipped), "value": round(vq, 4)})
    n = len(cases)
    print(f"  ONNX self-test top-1 agreement vs PyTorch: fp32 {agree32}/{n} | shipped {agree_q}/{n}")
    selftest = recs_q
    if quantized and agree_q < 0.8 * n:
        print("  quantised model drifted too much -> shipping fp32 instead")
        shutil.copy(fp32, final)
        quantized, selftest = False, recs32
    fp32.unlink(missing_ok=True)

    profiles = summary["profiles"]
    default_profile = max(profiles, key=lambda c: profiles[c]["positions"]) if profiles else cfg["time_classes"][0]
    meta_out = {
        "version": 1, "username": cfg["username"], "baseModel": f"Maia-2 ({cfg['base']})",
        "eloShift": shift,
        "eloBuckets": {"start": ELO_START, "end": ELO_END, "step": ELO_STEP, "count": N_ELO_CATEGORIES},
        "profiles": profiles, "defaultProfile": default_profile, "moves": ALL_MOVES,
        "quantized": quantized, "params": sum(p.numel() for p in model.parameters()),
        "sizeBytes": final.stat().st_size, "exportedAt": datetime.now(timezone.utc).isoformat(),
        "training": {"finetuned": not cfg["skip_train"], "trainPositions": meta["train_positions"],
                     "bestEpoch": meta["best_epoch"], "device": meta["device"],
                     "valBase": meta["val_base"], "valFinetuned": meta["val_finetuned"]},
        "selftest": selftest,
    }
    (final_dir / "meta.json").write_text(json.dumps(meta_out), encoding="utf-8")
    print(f"  wrote {final} ({final.stat().st_size / 1e6:.1f} MB, quantized={quantized}) + meta.json")
    return {"onnx": str(final), "meta": str(final_dir / "meta.json"), "quantized": quantized,
            "selftest_agree32": agree32, "selftest_agree_shipped": agree_q if quantized else agree32,
            "selftest_n": n}


def make_zip(cfg, out_dir: Path, exported: dict | None) -> Path:
    zpath = out_dir / "clone_artifacts.zip"
    items = [(out_dir / "best.pt", "best.pt"),
             (out_dir / "train_log.json", "train_log.json"),
             (out_dir / "benchmark.json", "benchmark.json"),
             (out_dir / "benchmark.md", "benchmark.md"),
             (out_dir / "heldout.json", "heldout.json"),
             (out_dir / "data" / "summary.json", "data/summary.json"),
             (out_dir / "data" / "heldout.pgn", "data/heldout.pgn")]
    if exported:
        items += [(Path(exported["onnx"]), "public/model/model.onnx"),
                  (Path(exported["meta"]), "public/model/meta.json")]
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as z:
        for src, arc in items:
            if src.exists():
                z.write(src, arc)
    print(f"artifacts zip: {zpath} ({zpath.stat().st_size / 1e6:.1f} MB, stored uncompressed for speed)")
    return zpath


def deliver(cfg, out_dir: Path, zpath: Path) -> None:
    drive_root = Path("/content/drive/MyDrive")
    if cfg["save_to_drive"] and drive_root.exists():
        dest = drive_root / "maia2_clones" / f"{cfg['username']}_clone"
        dest.mkdir(parents=True, exist_ok=True)
        for f in (zpath, out_dir / "best.pt", out_dir / "benchmark.md"):
            if f.exists():
                shutil.copy(f, dest / f.name)
        print(f"copied to Drive: {dest}")
    elif cfg["save_to_drive"]:
        print("note: --save-to-drive but Google Drive is not mounted "
              "(run drive.mount('/content/drive') first); zip is in the output dir")
    if cfg["download_zip"]:
        try:
            from google.colab import files
            files.download(str(zpath))
        except Exception:
            print("note: --download-zip only works inside Colab; grab the zip from the output dir")


# --------------------------------------------------------------------------- #
# Self-test (no network / weights): encoding, filters, split, metrics
# --------------------------------------------------------------------------- #
def run_selftest(install: bool = True) -> None:
    ensure_deps(need_model=False, need_onnx=False, install=install)
    ensure_vocab()
    assert len(ALL_MOVES) == 1880, len(ALL_MOVES)
    planes, legal, flipped = encode_position(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert not flipped and len(legal) == 20 and planes.shape == (18, 8, 8)
    assert int(planes.sum()) == 32 + 64 + 4 * 64, int(planes.sum())  # pieces+stm+castling
    planes_b, legal_b, flipped_b = encode_position(
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    assert flipped_b and len(legal_b) == 20
    ep, _, _ = encode_position("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
    assert int(ep[17].sum()) == 1 and int(ep[12].sum()) == 64
    for u in ("e2e4", "g1f3", "e7e8q", "a7b8n"):
        if u in MOVE_TO_IDX:
            assert mirror_move(mirror_move(u)) == u
    assert [elo_to_category(x) for x in (500, 1100, 1150, 1999, 2000, 3000)] == [0, 1, 1, 9, 10, 10]

    cfg = resolve_config(build_parser().parse_args(
        ["--username", "SomeOne", "--time-classes", "bullet", "--max-games", "10"]))
    assert cfg["username"] == "someone" and cfg["time_classes"] == ["bullet"]
    assert cfg["max_games"] == 10 and cfg["preset"] in PRESETS

    def rec(tc="blitz", user="someone", colour="white", end=1000, rated=True):
        me = {"username": user, "rating": 900}
        o = {"username": "opp", "rating": 950}
        return {"time_class": tc, "rules": "chess", "pgn": "x", "rated": rated, "end_time": end,
                colour: me, "black" if colour == "white" else "white": o}
    assert record_passes(rec(), cfg, "someone")[0] is False          # blitz filtered out
    cfg_all = dict(cfg, time_classes=["bullet", "blitz"])
    assert record_passes(rec(), cfg_all, "someone")[0] is True
    assert record_passes(rec(colour="black"), cfg_all, "someone")[0] is True
    cfg_w = dict(cfg_all, color="white")
    assert record_passes(rec(colour="black"), cfg_w, "someone")[0] is False
    assert record_passes(rec(rated=False), dict(cfg_all, rated_only=True), "someone")[0] is False

    recs = [dict(rec(end=i)) for i in range(100)]
    got = apply_game_limit(recs, dict(cfg_all, max_games=5, game_selection="newest"))
    assert [r["end_time"] for r in got] == [95, 96, 97, 98, 99]
    got = apply_game_limit(recs, dict(cfg_all, max_games=3, game_selection="oldest"))
    assert [r["end_time"] for r in got] == [0, 1, 2]

    tr, va, he = compute_game_split(100, dict(cfg_all, holdout_games=10, val_frac=0.1, seed=1))
    assert he == list(range(90, 100)) and len(va) == 9 and len(tr) == 81
    assert not (set(tr) & set(va) & set(he))

    m = metrics_from_arrays(np.array([1, 2, 5, 9]), np.array([0.0, 1.0, 2.0, 3.0]))
    assert m["top1"] == 0.25 and m["top3"] == 0.5 and abs(m["perplexity"] - math.exp(1.5)) < 1e-9
    assert list(evenly_index(10, 3)) == [0, 4, 9] or len(evenly_index(10, 3)) == 3
    print("selftest OK: vocab=1880, encoding (startpos/black/ep), elo buckets, "
          "filters, game limit, chronological split, metrics")


# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.selftest:
        run_selftest(install=not args.no_install_deps)
        return
    cfg = resolve_config(args)
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if not cfg["cache_dir"]:
        cfg["cache_dir"] = str(out_dir / "raw_cache")
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"=== Maia-2 clone of '{cfg['username']}' | preset={cfg['preset']} | "
          f"games≤{cfg['max_games'] or 'all'} ({','.join(cfg['time_classes'])}, "
          f"{cfg['game_selection']}, colour={cfg['color']}) | holdout={cfg['holdout_games']} | out={out_dir} ===")
    t_start = time.time()

    ensure_deps(need_model=not cfg["prepare_only"],
                need_onnx=cfg["export_onnx"] and not cfg["prepare_only"],
                install=not args.no_install_deps)
    ensure_vocab()

    print("\n[1/5] games")
    records, profile_info = fetch_games(cfg, out_dir)
    if len(records) < cfg["holdout_games"] + 5:
        raise SystemExit(f"only {len(records)} games match those filters — raise --max-games "
                         "or widen --time-classes/--color.")
    print("\n[2/5] encode + split (newest games held out)")
    splits, summary = build_splits(records, cfg, profile_info.get("ratings") or {}, out_dir)
    if cfg["prepare_only"]:
        print(f"\nprepare-only done in {time.time() - t_start:.0f}s -> {out_dir}/data")
        return

    print("\n[3/5] fine-tune Maia-2")
    clone = train_clone(cfg, splits, summary, out_dir)

    print("\n[4/5] benchmark")
    build_benchmark(cfg, clone, splits, summary, out_dir)

    print("\n[5/5] export ONNX + zip")
    exported = None
    if cfg["export_onnx"]:
        try:
            exported = export_onnx(cfg, clone, splits, summary, out_dir)
        except Exception as e:  # never lose a finished training run to an export bug
            print(f"WARNING: ONNX export failed ({type(e).__name__}: {e}); "
                  "best.pt + benchmark are saved. Re-run export later with scripts/export_onnx.py")
    zpath = make_zip(cfg, out_dir, exported)
    deliver(cfg, out_dir, zpath)
    print(f"\nDONE in {time.time() - t_start:.0f}s")
    print(f"  clone (PyTorch): {out_dir / 'best.pt'}")
    if exported:
        print(f"  browser model:   {exported['onnx']} + {exported['meta']}")
        print("  for this repo's website: copy those two files into public/model/ and commit.")
    print(f"  benchmark:       {out_dir / 'benchmark.md'}")
    print(f"  artifacts zip:   {zpath}")


if __name__ == "__main__":
    main()

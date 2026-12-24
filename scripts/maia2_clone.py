#!/usr/bin/env python3
"""Fast, configurable Maia-2 fine-tuning for a public chess.com player.

This is a standalone pipeline used by notebooks/maia2_player_clone_colab.ipynb.
It can also be run directly, without the rest of this repository::

    python maia2_clone.py all --config config.json
    python maia2_clone.py predict --checkpoint player_clone.pt --fen start

The pipeline downloads only the newest matching games needed by the configured
limit, pre-encodes the target player's moves once, fine-tunes the official
Maia-2 network, benchmarks base vs clone on untouched games, and writes a
portable model bundle.  Only standard chess is supported, matching Maia-2.

Maia-2 is by CSSLab (MIT).  Game data comes from the official chess.com public
API.  This is for research and personal use, not impersonation or rated play.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import hashlib
import io
import json
import math
import os
import random
import re
import shlex
import shutil
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import chess
import chess.pgn
import numpy as np
import requests

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # Data-only tests and commands do not require PyTorch.
    torch = None
    F = None


class CloneError(RuntimeError):
    """An actionable user-facing pipeline error."""


TIME_CLASSES = ("bullet", "blitz", "rapid", "daily")
BASE_MODELS = ("auto", "blitz", "rapid")
N_CHANNELS = 18
MAX_LEGAL = 256
ELO_START, ELO_END, ELO_STEP = 1100, 2000, 100
N_ELO_CATEGORIES = 11
RESULT_SCORE = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}
PIECE_TYPES = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)


@dataclasses.dataclass
class CloneConfig:
    # Player and public-game selection
    username: str = "uchihamadara_169"
    work_dir: str = "/content/maia2_clone_work"
    output_dir: str = "/content/maia2_clone_artifacts"
    time_classes: Sequence[str] = ("bullet", "blitz", "rapid")
    max_games: int = 500
    max_games_per_category: int = 0
    rated_only: bool = True
    player_color: str = "both"
    start_date: str = ""
    end_date: str = ""
    min_opponent_rating: int = 0
    require_ratings: bool = True
    min_usable_games: int = 5
    refresh_recent_months: int = 1

    # Position selection and leakage-free splits
    skip_first_plies: int = 0
    min_clock_seconds: float = 0.0
    max_plies: int = 0
    holdout_games: int = 25
    validation_fraction: float = 0.10

    # Maia-2 and training
    base_model: str = "auto"
    base_checkpoint: str = ""
    elo_shift: int = 250
    max_train_positions: int = 40000
    max_val_positions: int = 5000
    epochs: int = 3
    patience: int = 2
    batch_size: int = 0  # 0 = choose a safe size for this device
    grad_accum: int = 0  # 0 = reach effective_batch_size automatically
    effective_batch_size: int = 512
    lr: float = 3e-5
    head_lr_multiplier: float = 3.0
    weight_decay: float = 1e-4
    value_loss_weight: float = 0.1
    label_smoothing: float = 0.0
    freeze: str = "auto"  # auto, none, trunk, heads
    precision: str = "auto"  # auto, bf16, fp16, fp32
    compile_model: bool = False
    seed: int = 42

    # Benchmark and export
    max_benchmark_positions: int = 4000
    stockfish_path: str = ""
    stockfish_positions: int = 0
    stockfish_depth: int = 8
    sampling_temperature: float = 1.0
    export_onnx: bool = True
    quantize_onnx: bool = True
    selftest_positions: int = 12

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "CloneConfig":
        values = dict(values)
        if isinstance(values.get("time_classes"), str):
            values["time_classes"] = tuple(
                x.strip().lower()
                for x in values["time_classes"].split(",")
                if x.strip()
            )
        allowed = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise CloneError(f"Unknown config keys: {', '.join(unknown)}")
        try:
            config = cls(**values)
        except TypeError as exc:
            raise CloneError(f"Invalid configuration: {exc}") from exc
        try:
            config.time_classes = tuple(
                str(x).strip().lower() for x in config.time_classes
            )
            config.username = str(config.username).strip()
            config.player_color = str(config.player_color).strip().lower()
            config.base_model = str(config.base_model).strip().lower()
            config.freeze = str(config.freeze).strip().lower()
            config.precision = str(config.precision).strip().lower()
            config.validate()
        except (AttributeError, TypeError, ValueError) as exc:
            if isinstance(exc, CloneError):
                raise
            raise CloneError(f"Invalid configuration value: {exc}") from exc
        return config

    def validate(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{2,50}", self.username):
            raise CloneError(
                "USERNAME must be a chess.com username (letters, numbers, _ or -)."
            )
        if not self.time_classes or any(
            x not in TIME_CLASSES for x in self.time_classes
        ):
            raise CloneError(
                f"time_classes must contain values from: {', '.join(TIME_CLASSES)}"
            )
        if self.max_games < 0 or 0 < self.max_games < 3:
            raise CloneError("max_games must be 0 (all matching games) or at least 3.")
        if self.max_games_per_category < 0:
            raise CloneError("max_games_per_category cannot be negative.")
        if self.player_color not in ("both", "white", "black"):
            raise CloneError("player_color must be both, white, or black.")
        start_ts, end_ts = (
            parse_date(self.start_date, end=False),
            parse_date(self.end_date, end=True),
        )
        if start_ts is not None and end_ts is not None and start_ts > end_ts:
            raise CloneError("start_date must not be after end_date.")
        if self.refresh_recent_months < 0:
            raise CloneError("refresh_recent_months cannot be negative.")
        if self.min_opponent_rating < 0:
            raise CloneError("min_opponent_rating cannot be negative.")
        if self.min_usable_games < 3:
            raise CloneError(
                "min_usable_games must be at least 3 (5 or more is recommended)."
            )
        if self.skip_first_plies < 0 or self.max_plies < 0:
            raise CloneError("skip_first_plies and max_plies cannot be negative.")
        if self.min_clock_seconds < 0:
            raise CloneError("min_clock_seconds cannot be negative.")
        if self.holdout_games < 1:
            raise CloneError(
                "holdout_games must be at least 1 for the final benchmark."
            )
        if not 0 < self.validation_fraction < 0.5:
            raise CloneError(
                "validation_fraction must be greater than 0 and less than 0.5."
            )
        if self.base_model not in BASE_MODELS:
            raise CloneError("base_model must be auto, blitz, or rapid.")
        if self.max_train_positions < 0 or self.max_val_positions < 0:
            raise CloneError("position limits cannot be negative.")
        if self.epochs < 1 or self.patience < 1:
            raise CloneError("epochs and patience must be at least 1.")
        if self.batch_size < 0 or self.grad_accum < 0 or self.effective_batch_size < 1:
            raise CloneError(
                "batch_size and grad_accum cannot be negative; effective_batch_size must be positive."
            )
        if self.lr <= 0 or self.head_lr_multiplier <= 0 or self.weight_decay < 0:
            raise CloneError(
                "learning rates must be positive and weight_decay cannot be negative."
            )
        if not 0 <= self.value_loss_weight or not 0 <= self.label_smoothing < 1:
            raise CloneError(
                "value_loss_weight must be >= 0 and label_smoothing in [0, 1)."
            )
        if self.freeze not in ("auto", "none", "trunk", "heads"):
            raise CloneError("freeze must be auto, none, trunk, or heads.")
        if self.precision not in ("auto", "bf16", "fp16", "fp32"):
            raise CloneError("precision must be auto, bf16, fp16, or fp32.")
        if self.max_benchmark_positions < 1:
            raise CloneError("max_benchmark_positions must be positive.")
        if self.stockfish_positions < 0 or self.stockfish_depth < 1:
            raise CloneError("Stockfish positions must be >= 0 and depth must be >= 1.")
        if self.stockfish_positions > 0 and not self.stockfish_path:
            raise CloneError(
                "stockfish_path is required when stockfish_positions is greater than 0."
            )
        if self.sampling_temperature <= 0:
            raise CloneError("sampling_temperature must be positive.")
        if self.selftest_positions < 1:
            raise CloneError("selftest_positions must be at least 1.")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def username_slug(username: str) -> str:
    return (
        re.sub(r"[^A-Za-z0-9_-]+", "_", username.strip()).strip("_").lower() or "player"
    )


def parse_date(value: str, end: bool) -> float | None:
    """Parse YYYY-MM-DD (or an ISO timestamp); end dates include the whole day."""
    value = (value or "").strip()
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise CloneError(f"Invalid date {value!r}; use YYYY-MM-DD.") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    else:
        parsed = parsed.astimezone(timezone.utc)
    if end and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        parsed = parsed + timedelta(days=1) - timedelta(microseconds=1)
    return parsed.timestamp()


def write_json(path: str | Path, value: Any, indent: int | None = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=indent, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def month_bounds(url: str) -> tuple[datetime, datetime] | None:
    try:
        year, month = (int(x) for x in url.rstrip("/").split("/")[-2:])
        start = datetime(year, month, 1, tzinfo=timezone.utc)
        next_month = datetime(
            year + (month == 12), month % 12 + 1, 1, tzinfo=timezone.utc
        )
        return start, next_month
    except (ValueError, TypeError):
        return None


def archive_key(url: str) -> tuple[int, int]:
    bounds = month_bounds(url)
    if bounds is None:
        return 0, 0
    start = bounds[0]
    return start.year, start.month


class ChessComClient:
    """Small retrying client for the documented chess.com public-data API."""

    def __init__(self, contact: str = "maia2-player-clone"):
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": f"maia2-player-clone/2.0 (public-game research; {contact or 'no-contact'})",
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
            }
        )

    def get_json(
        self, url: str, allow_not_found: bool = False
    ) -> dict[str, Any] | None:
        for attempt in range(5):
            try:
                response = self.session.get(url, timeout=(10, 45))
                if response.status_code == 404 and allow_not_found:
                    return None
                if response.status_code == 200:
                    return response.json()
                if response.status_code in (429, 500, 502, 503, 504):
                    retry_after = safe_float(response.headers.get("Retry-After"), 0)
                    delay = min(60.0, max(retry_after, 1.5 * 2**attempt))
                    print(
                        f"  chess.com HTTP {response.status_code}; retrying in {delay:.1f}s",
                        flush=True,
                    )
                    time.sleep(delay)
                    continue
                if response.status_code == 404:
                    raise CloneError(
                        "Player or chess.com resource not found. Check the username and that the profile is public."
                    )
                response.raise_for_status()
            except (requests.RequestException, ValueError) as exc:
                if attempt == 4:
                    raise CloneError(
                        f"Could not read chess.com API at {url}: {exc}"
                    ) from exc
                delay = min(30.0, 1.5 * 2**attempt)
                print(f"  network error; retrying in {delay:.1f}s", flush=True)
                time.sleep(delay)
        raise CloneError(f"chess.com kept returning an error for {url}")


def game_filter_reason(
    record: dict[str, Any],
    user: str,
    config: CloneConfig,
    start_ts: float | None,
    end_ts: float | None,
) -> str | None:
    """Return None for a usable game, otherwise a concise skip reason."""
    if record.get("rules") != "chess":
        return "not standard chess"
    if str(record.get("time_class", "")).lower() not in config.time_classes:
        return "time class"
    if config.rated_only and not record.get("rated"):
        return "unrated"
    white, black = record.get("white") or {}, record.get("black") or {}
    if not white or not black:
        return "missing players"
    wname = str(white.get("username", "")).lower()
    bname = str(black.get("username", "")).lower()
    if user not in (wname, bname):
        return "target not in game"
    if config.player_color == "white" and wname != user:
        return "player color"
    if config.player_color == "black" and bname != user:
        return "player color"
    me, opponent = (white, black) if wname == user else (black, white)
    if not record.get("pgn"):
        return "missing PGN"
    if opponent.get("result") == "aborted" or me.get("result") == "aborted":
        return "aborted"
    end_time = safe_float(record.get("end_time"))
    if start_ts is not None and (not end_time or end_time < start_ts):
        return "before start date"
    if end_ts is not None and (not end_time or end_time > end_ts):
        return "after end date"
    me_rating, opp_rating = (
        safe_int(me.get("rating"), -1),
        safe_int(opponent.get("rating"), -1),
    )
    if config.require_ratings and (me_rating < 0 or opp_rating < 0):
        return "missing rating"
    if config.min_opponent_rating > 0 and opp_rating < config.min_opponent_rating:
        return "opponent rating"
    return None


def download_player_games(
    config: CloneConfig, raw_dir: Path, client: ChessComClient | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Download newest-first monthly archives, stopping once the configured quotas are met."""
    user = config.username.lower()
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive_dir = raw_dir / "archives"
    archive_dir.mkdir(exist_ok=True)
    client = client or ChessComClient()
    root = "https://api.chess.com/pub/player"
    profile = client.get_json(f"{root}/{user}")
    stats = client.get_json(f"{root}/{user}/stats", allow_not_found=True) or {}
    if not profile:
        raise CloneError(f"No public profile found for {config.username}.")

    ratings: dict[str, Any] = {}
    for time_class in TIME_CLASSES:
        block = stats.get(f"chess_{time_class}") or {}
        if block.get("last"):
            ratings[time_class] = {
                "rating": safe_int(block["last"].get("rating")),
                "best": safe_int((block.get("best") or {}).get("rating")) or None,
                "record": block.get("record") or {},
            }
    profile_out = {
        "username": profile.get("username") or config.username,
        "url": profile.get("url"),
        "country": profile.get("country"),
        "ratings": ratings,
        "fetched_at": utc_now(),
    }
    write_json(raw_dir / "profile.json", profile_out)

    archives_payload = client.get_json(f"{root}/{user}/games/archives") or {}
    archives = sorted(set(archives_payload.get("archives") or []), key=archive_key)
    if not archives:
        raise CloneError(f"No public game archives found for {config.username}.")
    start_ts, end_ts = (
        parse_date(config.start_date, end=False),
        parse_date(config.end_date, end=True),
    )
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    fetched_archives: list[str] = []

    print(f"Found {len(archives)} monthly archives; scanning newest first.", flush=True)
    for archive_index, url in enumerate(reversed(archives)):
        bounds = month_bounds(url)
        if bounds and start_ts is not None and bounds[1].timestamp() <= start_ts:
            break
        if bounds and end_ts is not None and bounds[0].timestamp() > end_ts:
            continue
        year_month = "-".join(url.rstrip("/").split("/")[-2:])
        cache_path = archive_dir / f"{year_month}.json"
        refresh = archive_index < config.refresh_recent_months
        if cache_path.exists() and not refresh:
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = None
        else:
            payload = None
        if payload is None:
            payload = client.get_json(url) or {"games": []}
            write_json(cache_path, payload, indent=None)
            time.sleep(0.12)
        fetched_archives.append(year_month)
        month_games = sorted(
            payload.get("games") or [],
            key=lambda g: safe_float(g.get("end_time")),
            reverse=True,
        )
        added = 0
        for record in month_games:
            reason = game_filter_reason(record, user, config, start_ts, end_ts)
            if reason:
                skipped[reason] += 1
                continue
            key = str(
                record.get("uuid")
                or record.get("url")
                or hashlib.sha1(record["pgn"].encode()).hexdigest()
            )
            if key in seen:
                skipped["duplicate"] += 1
                continue
            time_class = str(record["time_class"]).lower()
            if (
                config.max_games_per_category
                and counts[time_class] >= config.max_games_per_category
            ):
                skipped["per-category limit"] += 1
                continue
            if config.max_games and len(selected) >= config.max_games:
                break
            seen.add(key)
            counts[time_class] += 1
            normalized_record = dict(record)
            normalized_record["time_class"] = time_class
            selected.append(normalized_record)
            added += 1
        print(
            f"  {year_month}: +{added} matching games (total {len(selected)})",
            flush=True,
        )
        if config.max_games and len(selected) >= config.max_games:
            break
        if config.max_games_per_category and all(
            counts[c] >= config.max_games_per_category for c in config.time_classes
        ):
            break

    selected.sort(
        key=lambda g: (safe_float(g.get("end_time")), str(g.get("url") or ""))
    )
    with (raw_dir / "games.jsonl").open("w", encoding="utf-8") as handle:
        for record in selected:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {
        "username": profile_out["username"],
        "generated_at": utc_now(),
        "archive_months_scanned": fetched_archives,
        "selected_games": len(selected),
        "selected_by_time_class": dict(sorted(counts.items())),
        "skipped_in_scanned_archives": dict(sorted(skipped.items())),
        "first_game_end_time": selected[0].get("end_time") if selected else None,
        "last_game_end_time": selected[-1].get("end_time") if selected else None,
    }
    write_json(raw_dir / "download_manifest.json", manifest)
    if not selected:
        raise CloneError(
            "No games matched these filters. Try bullet/blitz/rapid together, disable rated_only, "
            "or remove date/opponent-rating filters."
        )
    print(f"Selected {len(selected)} games: {dict(sorted(counts.items()))}", flush=True)
    return selected, profile_out


# ---------------------------------------------------------------------------
# Maia-2's exact encoding: 18 planes, canonical side to move, 1880 UCI moves.
# ---------------------------------------------------------------------------


def _generate_pawn_promotions() -> list[str]:
    promotions: list[str] = []
    for file_index, file in enumerate("abcdefgh"):
        for piece in "qrbn":
            promotions.append(f"{file}7{file}8{piece}")
        if file_index:
            left = chr(ord(file) - 1)
            for piece in "qrbn":
                promotions.append(f"{file}7{left}8{piece}")
        if file_index < 7:
            right = chr(ord(file) + 1)
            for piece in "qrbn":
                promotions.append(f"{file}7{right}8{piece}")
    return promotions


def all_possible_moves() -> list[str]:
    moves: list[str] = []
    for rank in range(8):
        for file in range(8):
            square = chess.square(file, rank)
            for piece in (chess.QUEEN, chess.KNIGHT):
                board = chess.Board(None)
                board.set_piece_at(square, chess.Piece(piece, chess.WHITE))
                moves.extend(move.uci() for move in board.legal_moves)
    return moves + _generate_pawn_promotions()


ALL_MOVES = all_possible_moves()
MOVE_TO_IDX = {move: index for index, move in enumerate(ALL_MOVES)}
N_MOVES = len(ALL_MOVES)
CLOCK_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")


def mirror_move(uci: str) -> str:
    def mirror_square(square: str) -> str:
        return square[0] + str(9 - int(square[1]))

    return mirror_square(uci[:2]) + mirror_square(uci[2:4]) + uci[4:]


def board_to_planes(board: chess.Board) -> np.ndarray:
    planes = np.zeros((N_CHANNELS, 8, 8), dtype=np.uint8)
    for piece_index, piece_type in enumerate(PIECE_TYPES):
        for color, offset in ((chess.WHITE, 0), (chess.BLACK, 6)):
            for square in board.pieces(piece_type, color):
                rank, file = divmod(square, 8)
                planes[piece_index + offset, rank, file] = 1
    if board.turn == chess.WHITE:
        planes[12, :, :] = 1
    rights = (
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    )
    for index, right in enumerate(rights):
        if right:
            planes[13 + index, :, :] = 1
    if board.ep_square is not None:
        rank, file = divmod(board.ep_square, 8)
        planes[17, rank, file] = 1
    return planes


def canonical_board(fen: str) -> tuple[chess.Board, bool]:
    board = chess.Board(fen)
    if board.turn == chess.BLACK:
        return board.mirror(), True
    return board, False


def encode_position(fen: str) -> tuple[np.ndarray, list[int], bool]:
    board, flipped = canonical_board(fen)
    planes = board_to_planes(board)
    legal = [MOVE_TO_IDX[move.uci()] for move in board.legal_moves]
    return planes, legal, flipped


def pad_legal(legal: Sequence[int]) -> np.ndarray:
    padded = np.full(MAX_LEGAL, -1, dtype=np.int16)
    if len(legal) > MAX_LEGAL:
        raise CloneError("A position had more legal moves than Maia-2's fixed buffer.")
    padded[: len(legal)] = legal
    return padded


def parse_clock(comment: str) -> float:
    match = CLOCK_RE.search(comment or "")
    if not match:
        return -1.0
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def elo_to_category(elo: float) -> int:
    if elo < ELO_START:
        return 0
    if elo >= ELO_END:
        return N_ELO_CATEGORIES - 1
    return 1 + int((elo - ELO_START) // ELO_STEP)


def elo_categories(elo: np.ndarray, shift: int) -> np.ndarray:
    shifted = elo.astype(np.int64) + int(shift)
    category = 1 + (shifted - ELO_START) // ELO_STEP
    category = np.where(shifted < ELO_START, 0, category)
    category = np.where(shifted >= ELO_END, N_ELO_CATEGORIES - 1, category)
    return category.astype(np.int16)


def subset_data(
    data: dict[str, np.ndarray], indices: np.ndarray
) -> dict[str, np.ndarray]:
    indices = np.asarray(indices, dtype=np.int64)
    return {key: value[indices] for key, value in data.items()}


def limited_data(
    data: dict[str, np.ndarray], limit: int, seed: int
) -> dict[str, np.ndarray]:
    n = len(data["move"])
    if not limit or n <= limit:
        return data
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(n, size=limit, replace=False))
    return subset_data(data, indices)


class Bucket:
    """Contiguous, pre-encoded arrays. No python-chess work is repeated per epoch."""

    def __init__(self, keep_fen: bool = False):
        self.keep_fen = keep_fen
        self.planes: list[np.ndarray] = []
        self.move: list[int] = []
        self.legal: list[np.ndarray] = []
        self.elo_self: list[int] = []
        self.elo_oppo: list[int] = []
        self.value: list[float] = []
        self.ply: list[int] = []
        self.game: list[int] = []
        self.time_class: list[str] = []
        self.fen: list[str] = []
        self.uci: list[str] = []

    def add(
        self,
        game_id: int,
        samples: list[tuple[str, str, int, float]],
        rating_self: int,
        rating_opponent: int,
        value: float,
        time_class: str,
    ) -> None:
        for fen, uci, ply, _clock in samples:
            planes, legal, flipped = encode_position(fen)
            label = MOVE_TO_IDX[mirror_move(uci) if flipped else uci]
            self.planes.append(planes)
            self.move.append(label)
            self.legal.append(pad_legal(legal))
            self.elo_self.append(rating_self)
            self.elo_oppo.append(rating_opponent)
            self.value.append(value)
            self.ply.append(ply)
            self.game.append(game_id)
            self.time_class.append(time_class)
            if self.keep_fen:
                self.fen.append(fen)
                self.uci.append(uci)

    def __len__(self) -> int:
        return len(self.move)

    def arrays(self) -> dict[str, np.ndarray]:
        result = {
            "planes": np.stack(self.planes)
            if self.planes
            else np.zeros((0, 18, 8, 8), np.uint8),
            "move": np.asarray(self.move, dtype=np.int16),
            "legal": np.stack(self.legal)
            if self.legal
            else np.zeros((0, MAX_LEGAL), np.int16),
            "elo_self": np.asarray(self.elo_self, dtype=np.int16),
            "elo_oppo": np.asarray(self.elo_oppo, dtype=np.int16),
            "value": np.asarray(self.value, dtype=np.float32),
            "ply": np.asarray(self.ply, dtype=np.int16),
            "game": np.asarray(self.game, dtype=np.int32),
            "time_class": np.asarray(self.time_class, dtype="U6"),
        }
        if self.keep_fen:
            result["fen"] = np.asarray(self.fen, dtype="U120")
            result["uci"] = np.asarray(self.uci, dtype="U6")
        return result


def extract_player_game(
    record: dict[str, Any], user: str, config: CloneConfig
) -> tuple[dict[str, Any] | None, str | None]:
    white, black = record.get("white") or {}, record.get("black") or {}
    if str(white.get("username", "")).lower() == user:
        color, me, opponent = chess.WHITE, white, black
    elif str(black.get("username", "")).lower() == user:
        color, me, opponent = chess.BLACK, black, white
    else:
        return None, "target not in game"
    try:
        game = chess.pgn.read_game(io.StringIO(record.get("pgn") or ""))
    except Exception:
        return None, "invalid PGN"
    if game is None or game.errors:
        return None, "invalid PGN"
    score = RESULT_SCORE.get(game.headers.get("Result", "*"))
    if score is None:
        return None, "unfinished result"
    value = score if color == chess.WHITE else -score
    board = game.board()
    samples: list[tuple[str, str, int, float]] = []
    san_moves: list[str] = []
    ply = 0
    try:
        for node in game.mainline():
            if config.max_plies and ply >= config.max_plies:
                break
            move = node.move
            san_moves.append(board.san(move))
            if board.turn == color and ply >= config.skip_first_plies:
                clock = parse_clock(node.comment)
                if config.min_clock_seconds > 0 and (
                    clock < 0 or clock < config.min_clock_seconds
                ):
                    board.push(move)
                    ply += 1
                    continue
                samples.append((board.fen(), move.uci(), ply, clock))
            board.push(move)
            ply += 1
    except Exception:
        return None, "invalid move sequence"
    if not samples:
        return None, "no usable player moves"
    rating_self, rating_opponent = (
        safe_int(me.get("rating"), -1),
        safe_int(opponent.get("rating"), -1),
    )
    inferred_ratings = False
    if rating_self < 0 or rating_opponent < 0:
        if config.require_ratings:
            return None, "missing rating"
        if rating_self < 0:
            rating_self = safe_int(
                game.headers.get("WhiteElo" if color == chess.WHITE else "BlackElo"),
                1200,
            )
            if rating_self < 0:
                rating_self = 1200
        if rating_opponent < 0:
            rating_opponent = safe_int(
                game.headers.get("BlackElo" if color == chess.WHITE else "WhiteElo"),
                1200,
            )
            if rating_opponent < 0:
                rating_opponent = 1200
        inferred_ratings = True
    return {
        "samples": samples,
        "value": value,
        "rating_self": rating_self,
        "rating_opponent": rating_opponent,
        "meta": {
            "url": record.get("url"),
            "endTime": safe_int(record.get("end_time")),
            "timeClass": record.get("time_class"),
            "timeControl": record.get("time_control"),
            "color": "white" if color == chess.WHITE else "black",
            "result": game.headers.get("Result"),
            "playerResult": me.get("result"),
            "playerRating": rating_self,
            "ratingsInferred": inferred_ratings,
            "opponent": {"name": opponent.get("username"), "rating": rating_opponent},
            "plies": ply,
            "moves": san_moves,
        },
    }, None


def split_game_indices(
    n_games: int, holdout_games: int, validation_fraction: float, seed: int
) -> tuple[list[int], list[int], list[int]]:
    """Newest games are held out; validation/training are split by whole game."""
    if n_games < 3:
        raise CloneError(
            "At least 3 usable games are needed for train, validation, and held-out splits."
        )
    n_hold = min(holdout_games, n_games - 2, max(2, n_games // 5))
    n_hold = max(1, n_hold)
    heldout = list(range(n_games - n_hold, n_games))
    remaining = list(range(n_games - n_hold))
    rng = random.Random(seed)
    shuffled = remaining[:]
    rng.shuffle(shuffled)
    n_val = int(round(len(remaining) * validation_fraction))
    n_val = min(len(remaining) - 1, max(1, n_val))
    val = sorted(shuffled[:n_val])
    train = sorted(shuffled[n_val:])
    return train, val, heldout


def prepare_dataset(
    records: list[dict[str, Any]], config: CloneConfig, processed_dir: Path
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any], dict[str, Any], list[str]]:
    processed_dir.mkdir(parents=True, exist_ok=True)
    user = config.username.lower()
    parsed: list[tuple[dict[str, Any], dict[str, Any]]] = []
    skipped: Counter[str] = Counter()
    for index, record in enumerate(records):
        extracted, reason = extract_player_game(record, user, config)
        if extracted is not None:
            parsed.append((record, extracted))
        elif reason:
            skipped[reason] += 1
        if (index + 1) % 500 == 0:
            print(f"  parsed {index + 1}/{len(records)} games", flush=True)
    if len(parsed) < config.min_usable_games:
        raise CloneError(
            f"Only {len(parsed)} usable games remain after PGN/clock filters; "
            f"min_usable_games={config.min_usable_games}. Lower it (minimum 3) or broaden the filters."
        )
    train_ids, val_ids, heldout_ids = split_game_indices(
        len(parsed), config.holdout_games, config.validation_fraction, config.seed
    )
    split_name: dict[int, str] = {}
    split_name.update({index: "train" for index in train_ids})
    split_name.update({index: "val" for index in val_ids})
    split_name.update({index: "heldout" for index in heldout_ids})
    buckets = {"train": Bucket(), "val": Bucket(), "heldout": Bucket(keep_fen=True)}
    web_games: list[dict[str, Any]] = []
    heldout_pgn: list[str] = []
    profiles: dict[str, dict[str, Any]] = {}
    heldout_urls: list[str] = []
    for game_id, (record, extracted) in enumerate(parsed):
        name = split_name[game_id]
        buckets[name].add(
            game_id,
            extracted["samples"],
            extracted["rating_self"],
            extracted["rating_opponent"],
            extracted["value"],
            record["time_class"],
        )
        if name == "heldout":
            meta = extracted["meta"]
            web_games.append({"id": game_id, **meta})
            heldout_urls.append(str(meta.get("url") or ""))
            heldout_pgn.append(record["pgn"])
        else:
            time_class = record["time_class"]
            profile = profiles.setdefault(
                time_class,
                {
                    "rating": extracted["rating_self"],
                    "games": 0,
                    "positions": 0,
                    "last_time": 0,
                },
            )
            profile["games"] += 1
            profile["positions"] += len(extracted["samples"])
            end_time = safe_int(record.get("end_time"))
            if end_time >= profile["last_time"]:
                profile["last_time"] = end_time
                profile["rating"] = extracted["rating_self"]
    arrays = {name: bucket.arrays() for name, bucket in buckets.items()}
    for name, values in arrays.items():
        np.savez(processed_dir / f"{name}.npz", **values)
    (processed_dir / "heldout_games.pgn").write_text(
        "\n\n".join(heldout_pgn) + "\n", encoding="utf-8"
    )
    summary = {
        "username": config.username,
        "generated_at": utc_now(),
        "time_classes": sorted(set(config.time_classes)),
        "requested_games": len(records),
        "usable_games": len(parsed),
        "games": {
            "train": len(train_ids),
            "val": len(val_ids),
            "heldout": len(heldout_ids),
        },
        "positions": {name: len(bucket) for name, bucket in buckets.items()},
        "profiles": {
            key: {k: v for k, v in profile.items() if k != "last_time"}
            for key, profile in profiles.items()
        },
        "skipped_after_download": dict(sorted(skipped.items())),
        "split": "newest games held out; validation is a seeded whole-game split of the remaining games",
        "holdout_urls": heldout_urls,
        "holdout_range": [web_games[0]["endTime"], web_games[-1]["endTime"]],
        "filters": {
            "rated_only": config.rated_only,
            "player_color": config.player_color,
            "start_date": config.start_date,
            "end_date": config.end_date,
            "min_opponent_rating": config.min_opponent_rating,
            "skip_first_plies": config.skip_first_plies,
            "min_clock_seconds": config.min_clock_seconds,
            "max_plies": config.max_plies,
        },
    }
    web_payload = {
        "username": config.username,
        "generatedAt": summary["generated_at"],
        "games": web_games,
    }
    write_json(processed_dir / "summary.json", summary)
    write_json(processed_dir / "heldout_games.json", web_payload, indent=None)
    print(
        "Game splits:",
        summary["games"],
        "| player-move positions:",
        summary["positions"],
        flush=True,
    )
    return arrays, summary, web_payload, heldout_pgn


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


# ---------------------------------------------------------------------------
# PyTorch, Maia-2 loading, devices, and efficient batching.
# ---------------------------------------------------------------------------


def require_torch() -> None:
    if torch is None:
        raise CloneError(
            "PyTorch is not installed. In Colab, run the dependency-install cell first."
        )


def build_maia2(model_dir: Path):
    require_torch()
    from importlib.resources import as_file, files
    from maia2.main import MAIA2Model
    from maia2.utils import create_elo_dict, parse_args

    try:
        resource = files("maia2.configs").joinpath("maia2-training.yaml")
        with as_file(resource) as config_path:
            config = parse_args(config_path)
    except (ModuleNotFoundError, FileNotFoundError, TypeError):
        config_path = model_dir / "config.yaml"
        if not config_path.exists():
            raise CloneError(
                "This Maia-2 version has no packaged architecture config. "
                "Install maia2==0.11.0, or provide its config.yaml in the model directory."
            )
        config = parse_args(config_path)
    return MAIA2Model(N_MOVES, create_elo_dict(), config)


def strip_module_prefix(state: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod.") :]
        result[key] = value
    return result


def load_base_model(config: CloneConfig, base_name: str, model_dir: Path):
    require_torch()
    model_dir.mkdir(parents=True, exist_ok=True)
    if config.base_checkpoint:
        checkpoint_path = Path(config.base_checkpoint).expanduser()
        if not checkpoint_path.exists():
            raise CloneError(f"Base checkpoint not found: {checkpoint_path}")
        model = build_maia2(model_dir)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = checkpoint.get(
            "model_state_dict", checkpoint.get("state_dict", checkpoint)
        )
        model.load_state_dict(strip_module_prefix(state))
        return model.cpu().eval()
    try:
        from maia2 import model as maia_model

        return (
            maia_model.from_pretrained(
                type=base_name, device="cpu", save_root=str(model_dir)
            )
            .cpu()
            .eval()
        )
    except ImportError as exc:
        raise CloneError(
            "Maia-2 is not installed. Install maia2==0.11.0 without replacing Colab's PyTorch."
        ) from exc


def load_clone_model(checkpoint_path: str | Path, model_dir: Path | None = None):
    require_torch()
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise CloneError(f"Clone checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise CloneError("This file is not a player-clone checkpoint.")
    model_dir = model_dir or checkpoint_path.parent / "maia2_models"
    model = build_maia2(model_dir)
    model.load_state_dict(strip_module_prefix(checkpoint["model_state_dict"]))
    return model.cpu().eval(), checkpoint


def parameter_count(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def copy_state(model) -> dict[str, Any]:
    return {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }


def resolve_device():
    require_torch()
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps"), "mps"
    return torch.device("cpu"), "cpu"


def resolved_training_settings(config: CloneConfig, device) -> dict[str, Any]:
    if device.type == "cuda":
        total_memory_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
        if config.batch_size:
            batch_size = config.batch_size
        elif total_memory_gb >= 35:
            batch_size = 512
        elif total_memory_gb >= 18:
            batch_size = 384
        elif total_memory_gb >= 11:
            batch_size = 256
        elif total_memory_gb >= 7:
            batch_size = 192
        else:
            batch_size = 128
        device_name = torch.cuda.get_device_name(device)
    elif device.type == "mps":
        batch_size = config.batch_size or 128
        device_name = "Apple MPS"
    else:
        batch_size = config.batch_size or 64
        device_name = "CPU"
    grad_accum = config.grad_accum or max(
        1, math.ceil(config.effective_batch_size / batch_size)
    )
    freeze = config.freeze
    if freeze == "auto":
        freeze = "none" if device.type in ("cuda", "mps") else "heads"
    return {
        "device": device.type,
        "device_name": device_name,
        "physical_batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "freeze": freeze,
        "precision": config.precision,
    }


def configure_amp(device, requested: str):
    if requested == "fp32":
        return contextlib.nullcontext(), None, "fp32"
    if device.type == "cuda":
        if requested == "bf16":
            if not torch.cuda.is_bf16_supported():
                raise CloneError("This GPU does not support bf16; choose fp16 or auto.")
            return torch.autocast("cuda", dtype=torch.bfloat16), None, "bf16"
        if requested == "fp16" or (
            requested == "auto" and not torch.cuda.is_bf16_supported()
        ):
            try:
                scaler = torch.amp.GradScaler("cuda")
            except (AttributeError, TypeError):
                scaler = (
                    torch.cuda.amp.GradScaler()
                )  # Compatibility with PyTorch 2.0-2.2.
            return torch.autocast("cuda", dtype=torch.float16), scaler, "fp16"
        return torch.autocast("cuda", dtype=torch.bfloat16), None, "bf16"
    if requested == "bf16":
        return torch.autocast("cpu", dtype=torch.bfloat16), None, "bf16-cpu"
    if requested == "fp16":
        raise CloneError("fp16 is not supported on this device; use fp32 or auto.")
    return contextlib.nullcontext(), None, "fp32"


def configure_trainable(model, mode: str) -> tuple[list[Any], list[Any], int]:
    for parameter in model.parameters():
        parameter.requires_grad = True
    frozen_modules: list[Any] = []
    if mode in ("trunk", "heads"):
        for name in ("chess_cnn", "to_patch_embedding"):
            module = getattr(model, name, None)
            if module is not None:
                frozen_modules.append(module)
        if hasattr(model, "pos_embedding"):
            model.pos_embedding.requires_grad = False
    if mode == "heads" and hasattr(model, "transformer"):
        frozen_modules.append(model.transformer)
    for module in frozen_modules:
        for parameter in module.parameters():
            parameter.requires_grad = False
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable:
        raise CloneError(
            "No trainable parameters remain; choose a different freeze mode."
        )
    return frozen_modules, trainable, sum(parameter.numel() for parameter in trainable)


def add_elo_categories(
    data: dict[str, np.ndarray], shift: int
) -> dict[str, np.ndarray]:
    data = dict(data)
    data["elo_self_cat"] = elo_categories(data["elo_self"], shift)
    data["elo_oppo_cat"] = elo_categories(data["elo_oppo"], shift)
    return data


def make_loader(
    data: dict[str, np.ndarray],
    device,
    batch_size: int,
    shuffle: bool = False,
    indices: np.ndarray | None = None,
    seed: int = 42,
):
    keys = ("planes", "move", "legal", "elo_self_cat", "elo_oppo_cat", "value")
    if indices is None:
        arrays = [torch.from_numpy(np.ascontiguousarray(data[key])) for key in keys]
    else:
        arrays = [
            torch.from_numpy(np.ascontiguousarray(data[key][indices])) for key in keys
        ]
    dataset = torch.utils.data.TensorDataset(*arrays)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,  # Arrays are already encoded; worker startup is usually slower in Colab.
        pin_memory=device.type == "cuda",
        generator=generator if shuffle else None,
    )


def batch_to_device(batch, device):
    boards, move, legal, elo_self, elo_oppo, value = batch
    non_blocking = device.type in ("cuda", "mps")
    return {
        "boards": boards.to(
            device=device, dtype=torch.float32, non_blocking=non_blocking
        ),
        "move": move.to(device=device, dtype=torch.int64, non_blocking=non_blocking),
        "legal": legal.to(device=device, dtype=torch.int64, non_blocking=non_blocking),
        "elo_self": elo_self.to(
            device=device, dtype=torch.int64, non_blocking=non_blocking
        ),
        "elo_oppo": elo_oppo.to(
            device=device, dtype=torch.int64, non_blocking=non_blocking
        ),
        "value": value.to(
            device=device, dtype=torch.float32, non_blocking=non_blocking
        ),
    }


def legal_move_mask(legal: torch.Tensor) -> torch.Tensor:
    batch_size = legal.shape[0]
    mask = torch.zeros((batch_size, N_MOVES + 1), dtype=torch.bool, device=legal.device)
    padding = torch.full_like(legal, N_MOVES)
    indices = torch.where(legal < 0, padding, legal)
    mask.scatter_(1, indices, True)
    return mask[:, :N_MOVES]


def masked_logits(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    return logits.float().masked_fill(~legal_move_mask(legal), float("-inf"))


def metrics_from_arrays(ranks: np.ndarray, nll: np.ndarray) -> dict[str, Any]:
    ranks = np.asarray(ranks)
    nll = np.asarray(nll)
    return {
        "n": int(len(ranks)),
        "top1": float((ranks <= 1).mean()),
        "top3": float((ranks <= 3).mean()),
        "top5": float((ranks <= 5).mean()),
        "nll": float(nll.mean()),
        "perplexity": float(np.exp(min(float(nll.mean()), 50.0))),
    }


@torch.no_grad() if torch is not None else (lambda function: function)
def evaluate_policy(
    model,
    data: dict[str, np.ndarray],
    device,
    batch_size: int,
    amp_context,
    amp_name: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if len(data["move"]) == 0:
        raise CloneError("Cannot evaluate an empty dataset split.")
    model.eval()
    loader = make_loader(data, device, batch_size, shuffle=False)
    ranks, nll_values = [], []
    for raw_batch in loader:
        batch = batch_to_device(raw_batch, device)
        with amp_context:
            logits, _, _ = model(batch["boards"], batch["elo_self"], batch["elo_oppo"])
        logits = masked_logits(logits, batch["legal"])
        true_logits = logits.gather(1, batch["move"][:, None])
        rank = (logits > true_logits).sum(dim=1) + 1
        nll = -(true_logits[:, 0] - torch.logsumexp(logits, dim=1))
        ranks.append(rank.cpu().numpy())
        nll_values.append(nll.cpu().numpy())
    ranks_array = np.concatenate(ranks)
    nll_array = np.concatenate(nll_values)
    return metrics_from_arrays(ranks_array, nll_array), {
        "ranks": ranks_array,
        "nll": nll_array,
    }


def make_optimizer(model, config: CloneConfig, device):
    head_prefixes = ("fc_1", "fc_2", "fc_3", "fc_3_1", "last_ln", "elo_embedding")
    head, trunk = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (head if name.startswith(head_prefixes) else trunk).append(parameter)
    groups = []
    if trunk:
        groups.append({"params": trunk, "lr": config.lr})
    if head:
        groups.append({"params": head, "lr": config.lr * config.head_lr_multiplier})
    kwargs: dict[str, Any] = {"weight_decay": config.weight_decay}
    if device.type == "cuda":
        kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(groups, **kwargs)
    except (TypeError, RuntimeError):
        kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(groups, **kwargs)
    for group in optimizer.param_groups:
        group["base_lr"] = group["lr"]
    return optimizer


def train_model(
    model,
    base_state: dict[str, Any],
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    base_val: dict[str, Any],
    config: CloneConfig,
    device,
    settings: dict[str, Any],
    amp_context,
    scaler,
    amp_name: str,
):
    """Fine-tune and restore the best validation-loss state (including epoch 0)."""
    frozen_modules, trainable_parameters, trainable_parameter_count = (
        configure_trainable(model, settings["freeze"])
    )
    optimizer = make_optimizer(model, config, device)
    batch_size = settings["physical_batch_size"]
    grad_accum = settings["grad_accum"]
    loader = make_loader(train_data, device, batch_size, shuffle=True, seed=config.seed)
    batches_per_epoch = len(loader)
    optimizer_steps_per_epoch = math.ceil(batches_per_epoch / grad_accum)
    total_steps = max(1, optimizer_steps_per_epoch * config.epochs)
    warmup_steps = max(1, int(total_steps * 0.05))

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    use_compiled_model = False
    training_model = model
    if config.compile_model and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            training_model = torch.compile(model)
            use_compiled_model = True
            print("torch.compile enabled (first batches may take longer).", flush=True)
        except Exception as exc:
            print(f"torch.compile unavailable; using eager mode: {exc}", flush=True)

    best_nll = float(base_val["nll"])
    best_epoch = 0
    best_state = base_state
    bad_epochs = 0
    optimizer_step = 0
    history = [{"epoch": 0, **base_val}]
    started = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(
        f"Training on {len(train_data['move']):,} positions | "
        f"batch {batch_size} x {grad_accum} = {settings['effective_batch_size']} effective | "
        f"{settings['freeze']} trainable weights | {amp_name}",
        flush=True,
    )
    for epoch in range(1, config.epochs + 1):
        training_model.train()
        for module in frozen_modules:
            module.eval()
        running_loss = 0.0
        running_correct = 0
        seen = 0
        epoch_started = time.time()
        optimizer.zero_grad(set_to_none=True)
        progress_every = max(1, batches_per_epoch // 12)
        for batch_index, raw_batch in enumerate(loader):
            batch = batch_to_device(raw_batch, device)
            with amp_context:
                logits, _, value_prediction = training_model(
                    batch["boards"], batch["elo_self"], batch["elo_oppo"]
                )
            logits = masked_logits(logits, batch["legal"])
            move_loss = F.cross_entropy(
                logits, batch["move"], label_smoothing=config.label_smoothing
            )
            loss = move_loss
            if config.value_loss_weight:
                loss = loss + config.value_loss_weight * F.mse_loss(
                    value_prediction.float(), batch["value"]
                )
            group_start = (batch_index // grad_accum) * grad_accum
            group_size = min(grad_accum, batches_per_epoch - group_start)
            loss_for_backward = loss / group_size
            if scaler is not None:
                scaler.scale(loss_for_backward).backward()
            else:
                loss_for_backward.backward()
            batch_count = len(batch["move"])
            running_loss += float(move_loss.detach().cpu()) * batch_count
            running_correct += int(
                (logits.argmax(dim=1) == batch["move"]).sum().detach().cpu()
            )
            seen += batch_count
            last_group_batch = (
                batch_index + 1
            ) % grad_accum == 0 or batch_index + 1 == batches_per_epoch
            if last_group_batch:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                optimizer_step += 1
            if (
                batch_index % progress_every == 0
                or batch_index + 1 == batches_per_epoch
            ):
                elapsed = time.time() - started
                print(
                    f"  epoch {epoch}/{config.epochs}  batch {batch_index + 1}/{batches_per_epoch}  "
                    f"loss {running_loss / max(1, seen):.3f}  acc {running_correct / max(1, seen):.3f}  "
                    f"elapsed {elapsed:.0f}s",
                    flush=True,
                )
        val_metrics, _ = evaluate_policy(
            model, val_data, device, batch_size, amp_context, amp_name
        )
        epoch_seconds = time.time() - epoch_started
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(1, seen),
                "train_top1": running_correct / max(1, seen),
                "epoch_seconds": round(epoch_seconds, 3),
                **val_metrics,
            }
        )
        improved = val_metrics["nll"] < best_nll - 1e-4
        if improved:
            best_nll = float(val_metrics["nll"])
            best_epoch = epoch
            best_state = copy_state(model)
            bad_epochs = 0
        else:
            bad_epochs += 1
        marker = "  * saved best" if improved else ""
        print(
            f"  validation epoch {epoch}: top1 {val_metrics['top1']:.3f} "
            f"top3 {val_metrics['top3']:.3f} ppl {val_metrics['perplexity']:.2f}{marker}",
            flush=True,
        )
        if bad_epochs >= config.patience:
            print(
                f"Early stopping after {bad_epochs} epochs without validation improvement.",
                flush=True,
            )
            break
    if best_epoch == 0:
        print(
            "WARNING: no fine-tuned epoch beat stock Maia-2 on validation loss. "
            "The original base weights were kept; try more games, heads/none, a tuned learning rate, or more epochs.",
            flush=True,
        )
    model.load_state_dict(best_state)
    model.to(device).eval()
    final_val, _ = evaluate_policy(
        model, val_data, device, batch_size, amp_context, amp_name
    )
    total_seconds = time.time() - started
    log = {
        "best_epoch": best_epoch,
        "best_validation_nll": best_nll,
        "val_base": base_val,
        "val_finetuned": final_val,
        "train_positions": int(len(train_data["move"])),
        "val_positions_evaluated": int(len(val_data["move"])),
        "total_parameters": parameter_count(model),
        "trainable_parameters": trainable_parameter_count,
        "train_seconds": round(total_seconds, 3),
        "device": settings["device"],
        "device_name": settings["device_name"],
        "amp": amp_name,
        "settings": settings,
        "torch_compile_used": use_compiled_model,
        "optimizer_steps": optimizer_step,
        "peak_cuda_memory_mb": (
            round(torch.cuda.max_memory_allocated(device) / 1e6, 2)
            if device.type == "cuda"
            else None
        ),
        "history": history,
    }
    return model, log


# ---------------------------------------------------------------------------
# Held-out benchmark: imitation fidelity first, optional Stockfish quality check.
# ---------------------------------------------------------------------------


def phase_labels(data: dict[str, np.ndarray]) -> np.ndarray:
    pieces = data["planes"][:, :12].reshape(len(data["move"]), -1).sum(axis=1)
    return np.where(
        data["ply"] < 20, "opening", np.where(pieces <= 14, "endgame", "middlegame")
    )


def slice_metrics(details: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
    if not np.any(mask):
        return {"n": 0}
    return metrics_from_arrays(details["ranks"][mask], details["nll"][mask])


def bootstrap_top1_intervals(
    base_details: dict[str, np.ndarray],
    clone_details: dict[str, np.ndarray],
    game_ids: np.ndarray,
    seed: int = 0,
    repeats: int = 500,
) -> dict[str, Any]:
    """Whole-game cluster bootstrap, so correlated moves do not overstate certainty."""
    unique_games = np.unique(game_ids)
    if len(unique_games) < 2:
        return {
            "method": "whole-game cluster bootstrap",
            "games": int(len(unique_games)),
            "note": "at least 2 games needed",
        }
    base_correct = (base_details["ranks"] <= 1).astype(np.float64)
    clone_correct = (clone_details["ranks"] <= 1).astype(np.float64)
    counts, base_sums, clone_sums = [], [], []
    for game_id in unique_games:
        mask = game_ids == game_id
        counts.append(int(mask.sum()))
        base_sums.append(float(base_correct[mask].sum()))
        clone_sums.append(float(clone_correct[mask].sum()))
    counts_array = np.asarray(counts)
    base_sums_array = np.asarray(base_sums)
    clone_sums_array = np.asarray(clone_sums)
    rng = np.random.default_rng(seed)
    choices = rng.integers(0, len(unique_games), size=(repeats, len(unique_games)))
    denominators = counts_array[choices].sum(axis=1)
    base_scores = base_sums_array[choices].sum(axis=1) / denominators
    clone_scores = clone_sums_array[choices].sum(axis=1) / denominators
    gains = clone_scores - base_scores

    def interval(values):
        return [float(x) for x in np.percentile(values, [2.5, 97.5])]

    return {
        "method": "95% whole-game cluster bootstrap (500 resamples)",
        "games": int(len(unique_games)),
        "base_top1_ci95": interval(base_scores),
        "clone_top1_ci95": interval(clone_scores),
        "top1_gain_ci95": interval(gains),
    }


@torch.no_grad() if torch is not None else (lambda function: function)
def policy_probabilities(
    model,
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    device,
    temperature: float,
    amp_context,
) -> np.ndarray:
    model.eval()
    loader = make_loader(
        data, device, max(1, min(128, len(indices))), shuffle=False, indices=indices
    )
    probabilities = []
    for raw_batch in loader:
        batch = batch_to_device(raw_batch, device)
        with amp_context:
            logits, _, _ = model(batch["boards"], batch["elo_self"], batch["elo_oppo"])
        logits = masked_logits(logits, batch["legal"]) / temperature
        probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probabilities)


def sampled_actual_moves(
    probabilities: np.ndarray,
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    rng: np.random.Generator,
) -> tuple[list[str], list[str]]:
    sampled, greedy = [], []
    for row, data_index in enumerate(indices):
        probs = probabilities[row]
        probs = probs / probs.sum()
        sampled_index = int(rng.choice(len(probs), p=probs))
        greedy_index = int(probs.argmax())
        board = chess.Board(str(data["fen"][data_index]))
        flipped = board.turn == chess.BLACK
        convert = mirror_move if flipped else (lambda move: move)
        sampled.append(convert(ALL_MOVES[sampled_index]))
        greedy.append(convert(ALL_MOVES[greedy_index]))
    return sampled, greedy


def centipawn_stats(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(array)),
        "acpl": float(array.mean()),
        "median_cpl": float(np.median(array)),
        "inaccuracy_50_99": float(((array >= 50) & (array < 100)).mean()),
        "mistake_100_199": float(((array >= 100) & (array < 200)).mean()),
        "blunder_200_plus": float((array >= 200).mean()),
    }


def run_stockfish_benchmark(
    base_model,
    clone_model,
    data: dict[str, np.ndarray],
    config: CloneConfig,
    device,
    amp_context,
) -> dict[str, Any]:
    """Small supporting strength test, never an Elo claim."""
    import chess.engine

    n = len(data["move"])
    count = min(config.stockfish_positions, n)
    rng = np.random.default_rng(config.seed + 991)
    indices = np.sort(rng.choice(n, size=count, replace=False))
    player_moves = [str(data["uci"][index]) for index in indices]
    base_probs = policy_probabilities(
        base_model, data, indices, device, config.sampling_temperature, amp_context
    )
    clone_probs = policy_probabilities(
        clone_model, data, indices, device, config.sampling_temperature, amp_context
    )
    base_sampled, _ = sampled_actual_moves(
        base_probs, data, indices, np.random.default_rng(config.seed + 1)
    )
    clone_sampled, clone_greedy = sampled_actual_moves(
        clone_probs, data, indices, np.random.default_rng(config.seed + 2)
    )
    losses = {
        "player": [],
        "clone_sampled": [],
        "clone_best_guess": [],
        "base_sampled": [],
    }
    try:
        engine = chess.engine.SimpleEngine.popen_uci(shlex.split(config.stockfish_path))
    except Exception as exc:
        raise CloneError(
            f"Could not start Stockfish at {config.stockfish_path!r}: {exc}"
        ) from exc
    try:
        limit = chess.engine.Limit(depth=config.stockfish_depth)
        print(
            f"Stockfish: scoring {count} held-out positions at depth {config.stockfish_depth}.",
            flush=True,
        )
        for row, data_index in enumerate(indices):
            board = chess.Board(str(data["fen"][data_index]))
            best_info = engine.analyse(board, limit)
            best = best_info["score"].pov(board.turn).score(mate_score=1000)
            best = max(-1000, min(1000, int(best)))
            moves = (
                ("player", player_moves[row]),
                ("clone_sampled", clone_sampled[row]),
                ("clone_best_guess", clone_greedy[row]),
                ("base_sampled", base_sampled[row]),
            )
            for key, uci in moves:
                info = engine.analyse(
                    board, limit, root_moves=[chess.Move.from_uci(uci)]
                )
                score = info["score"].pov(board.turn).score(mate_score=1000)
                score = max(-1000, min(1000, int(score)))
                losses[key].append(max(0, best - score))
            if (row + 1) % 10 == 0 or row + 1 == count:
                print(f"  Stockfish positions {row + 1}/{count}", flush=True)
    finally:
        engine.quit()
    return {
        "positions": int(count),
        "depth": int(config.stockfish_depth),
        "sampling_temperature": float(config.sampling_temperature),
        "centipawn_loss_cap": 1000,
        **dict(losses.items()),
        "summary": {key: centipawn_stats(values) for key, values in losses.items()},
    }


def run_benchmark(
    base_details: dict[str, np.ndarray],
    clone_details: dict[str, np.ndarray],
    data: dict[str, np.ndarray],
    summary: dict[str, Any],
    base_name: str,
    config: CloneConfig,
) -> dict[str, Any]:
    base_metrics = metrics_from_arrays(base_details["ranks"], base_details["nll"])
    clone_metrics = metrics_from_arrays(clone_details["ranks"], clone_details["nll"])
    phases = phase_labels(data)
    by_phase = {}
    for phase in ("opening", "middlegame", "endgame"):
        mask = phases == phase
        if np.any(mask):
            by_phase[phase] = {
                "base": slice_metrics(base_details, mask),
                "clone": slice_metrics(clone_details, mask),
                "top1_gain": float(
                    (clone_details["ranks"][mask] <= 1).mean()
                    - (base_details["ranks"][mask] <= 1).mean()
                ),
            }
    by_time_class = {}
    for time_class in sorted(set(str(x) for x in data["time_class"])):
        mask = data["time_class"] == time_class
        by_time_class[time_class] = {
            "base": slice_metrics(base_details, mask),
            "clone": slice_metrics(clone_details, mask),
            "top1_gain": float(
                (clone_details["ranks"][mask] <= 1).mean()
                - (base_details["ranks"][mask] <= 1).mean()
            ),
        }
    legal_counts = (data["legal"] >= 0).sum(axis=1)
    random_baseline = {
        "top1": float(np.mean(1 / legal_counts)),
        "top3": float(np.mean(np.minimum(3, legal_counts) / legal_counts)),
        "top5": float(np.mean(np.minimum(5, legal_counts) / legal_counts)),
    }
    return {
        "generated_at": utc_now(),
        "username": summary["username"],
        "evaluation": {
            "split": "chronologically newest games, excluded from training and model selection",
            "heldout_games_available": int(summary["games"]["heldout"]),
            "evaluated_games": int(len(np.unique(data["game"]))),
            "positions": int(len(data["move"])),
            "temperature_for_move_prediction": "deterministic argmax and probability metrics",
            "elo_shift": config.elo_shift,
        },
        "base_model": f"Maia-2 ({base_name})",
        "models": {"base": base_metrics, "clone": clone_metrics},
        "clone_minus_base": {
            "top1_percentage_points": float(
                100 * (clone_metrics["top1"] - base_metrics["top1"])
            ),
            "top3_percentage_points": float(
                100 * (clone_metrics["top3"] - base_metrics["top3"])
            ),
            "top5_percentage_points": float(
                100 * (clone_metrics["top5"] - base_metrics["top5"])
            ),
            "nll_reduction": float(base_metrics["nll"] - clone_metrics["nll"]),
            "perplexity_ratio": float(
                clone_metrics["perplexity"] / base_metrics["perplexity"]
            ),
        },
        "confidence_intervals": bootstrap_top1_intervals(
            base_details, clone_details, data["game"], seed=config.seed + 17
        ),
        "random_uniform_legal_move_baseline": random_baseline,
        "by_phase": by_phase,
        "by_time_class": by_time_class,
        "interpretation": (
            "Move imitation on unseen games, not an Elo rating. Higher top-k and lower NLL/perplexity "
            "mean the model assigns more probability to the moves this player actually played."
        ),
    }


def format_pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def benchmark_markdown(report: dict[str, Any]) -> str:
    base, clone = report["models"]["base"], report["models"]["clone"]
    evaluation = report["evaluation"]
    delta = report["clone_minus_base"]
    ci = report.get("confidence_intervals", {})
    lines = [
        f"# Maia-2 player-clone benchmark: {report['username']}",
        "",
        f"Evaluated **{evaluation['positions']:,} player moves** from **{evaluation['evaluated_games']} unseen games**. "
        "The newest games were held out before training; validation used different games.",
        "",
        "| Model | Top-1 ↑ | Top-3 ↑ | Top-5 ↑ | NLL ↓ | Perplexity ↓ |",
        "|---|---:|---:|---:|---:|---:|",
        f"| {report['base_model']} | {format_pct(base['top1'])} | {format_pct(base['top3'])} | {format_pct(base['top5'])} | {base['nll']:.4f} | {base['perplexity']:.3f} |",
        f"| **Fine-tuned clone** | **{format_pct(clone['top1'])}** | **{format_pct(clone['top3'])}** | **{format_pct(clone['top5'])}** | **{clone['nll']:.4f}** | **{clone['perplexity']:.3f}** |",
        "",
        f"**Clone − base:** {delta['top1_percentage_points']:+.2f} percentage points top-1, "
        f"{delta['top3_percentage_points']:+.2f} pp top-3, NLL reduced by {delta['nll_reduction']:.4f}.",
    ]
    if "clone_top1_ci95" in ci:
        lines += [
            "",
            f"Whole-game bootstrap 95% intervals: clone top-1 "
            f"{format_pct(ci['clone_top1_ci95'][0])}–{format_pct(ci['clone_top1_ci95'][1])}; "
            f"gain {100 * ci['top1_gain_ci95'][0]:+.2f} to {100 * ci['top1_gain_ci95'][1]:+.2f} pp.",
        ]
    lines += [
        "",
        "Uniform random legal-move baseline: "
        f"top-1 {format_pct(report['random_uniform_legal_move_baseline']['top1'])}, "
        f"top-3 {format_pct(report['random_uniform_legal_move_baseline']['top3'])}.",
        "",
        "## By game phase",
        "",
        "| Phase | Moves | Base top-1 | Clone top-1 | Gain (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for phase, values in report["by_phase"].items():
        lines.append(
            f"| {phase} | {values['clone']['n']} | {format_pct(values['base']['top1'])} | "
            f"{format_pct(values['clone']['top1'])} | {100 * values['top1_gain']:+.2f} |"
        )
    lines += [
        "",
        "## By time class",
        "",
        "| Class | Moves | Base top-1 | Clone top-1 | Gain (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for time_class, values in report["by_time_class"].items():
        lines.append(
            f"| {time_class} | {values['clone']['n']} | {format_pct(values['base']['top1'])} | "
            f"{format_pct(values['clone']['top1'])} | {100 * values['top1_gain']:+.2f} |"
        )
    stockfish = report.get("stockfish")
    if stockfish:
        lines += [
            "",
            "## Optional Stockfish move-quality check",
            "",
            f"Depth {stockfish['depth']}, {stockfish['positions']} positions, sampling temperature "
            f"{stockfish['sampling_temperature']:.2f}. CPL is capped at 1000.",
            "",
            "| Move source | Mean CPL ↓ | Inaccuracies | Mistakes | Blunders ≥200 cp |",
            "|---|---:|---:|---:|---:|",
        ]
        labels = {
            "player": "Actual player",
            "clone_sampled": "Clone, sampled",
            "clone_best_guess": "Clone, argmax",
            "base_sampled": "Base Maia-2, sampled",
        }
        for key, label in labels.items():
            values = stockfish["summary"][key]
            lines.append(
                f"| {label} | {values['acpl']:.1f} | {format_pct(values['inaccuracy_50_99'])} | "
                f"{format_pct(values['mistake_100_199'])} | {format_pct(values['blunder_200_plus'])} |"
            )
        lines += [
            "",
            "This is a small supporting check of move quality, **not an Elo measurement**.",
        ]
    lines += [
        "",
        "## How to read this",
        "",
        report["interpretation"],
        "",
        "A small held-out set can have wide uncertainty. More recent, clean, in-category games improve the estimate. "
        "The clone models move preferences in standard chess; it does not model premoves, mouse behaviour, or clock management.",
        "",
    ]
    return "\n".join(lines)


def write_benchmark_outputs(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "benchmark.json", report)
    (output_dir / "benchmark.md").write_text(
        benchmark_markdown(report), encoding="utf-8"
    )
    with (output_dir / "benchmark.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = ["model", "n", "top1", "top3", "top5", "nll", "perplexity"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for model_name, metrics in report["models"].items():
            writer.writerow(
                {"model": model_name, **{key: metrics[key] for key in fields[1:]}}
            )


def print_benchmark(report: dict[str, Any]) -> None:
    base, clone = report["models"]["base"], report["models"]["clone"]
    print(
        "\n================ HELD-OUT PLAYER-CLONE BENCHMARK ================",
        flush=True,
    )
    print(
        f"Unseen games: {report['evaluation']['evaluated_games']} | moves: {report['evaluation']['positions']}",
        flush=True,
    )
    print(
        f"{'Model':<18} {'Top-1':>9} {'Top-3':>9} {'Top-5':>9} {'PPL':>9}", flush=True
    )
    print(
        f"{'Base Maia-2':<18} {format_pct(base['top1']):>9} {format_pct(base['top3']):>9} {format_pct(base['top5']):>9} {base['perplexity']:>9.3f}",
        flush=True,
    )
    print(
        f"{'Fine-tuned clone':<18} {format_pct(clone['top1']):>9} {format_pct(clone['top3']):>9} {format_pct(clone['top5']):>9} {clone['perplexity']:>9.3f}",
        flush=True,
    )
    print(
        f"Top-1 change: {report['clone_minus_base']['top1_percentage_points']:+.2f} pp",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Checkpoint, inference, ONNX, model card, and artifact bundle.
# ---------------------------------------------------------------------------


def save_checkpoint(path: Path, model, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "format_version": 1,
            "architecture": "maia2",
            "model_state_dict": copy_state(model),
            "metadata": metadata,
        },
        temporary,
    )
    os.replace(temporary, path)


def default_profile_name(profiles: dict[str, dict[str, Any]]) -> str:
    if not profiles:
        raise CloneError("No time-class profile was built from the training games.")
    return max(profiles, key=lambda key: (profiles[key].get("positions", 0), key))


def checkpoint_metadata(
    config: CloneConfig,
    summary: dict[str, Any],
    base_name: str,
    training_log: dict[str, Any],
    benchmark: dict[str, Any],
    device,
) -> dict[str, Any]:
    profiles = summary["profiles"]
    default_profile = default_profile_name(profiles)
    default_rating = safe_int(profiles[default_profile].get("rating"), 1200)
    try:
        maia2_version = __import__("importlib.metadata", fromlist=["version"]).version(
            "maia2"
        )
    except Exception:
        maia2_version = "unknown"
    return {
        "username": summary["username"],
        "created_at": utc_now(),
        "base_model": base_name,
        "base_model_label": f"Maia-2 ({base_name})",
        "maia2_version": maia2_version,
        "elo_shift": config.elo_shift,
        "profiles": profiles,
        "default_profile": default_profile,
        "default_elo_self": default_rating,
        "default_elo_oppo": default_rating,
        "move_vocabulary": ALL_MOVES,
        "training": training_log,
        "benchmark": benchmark,
        "data_summary": summary,
        "config": dataclasses.asdict(config),
        "device": device.type,
        "limitations": [
            "Imitates observed standard-chess moves; it is not the actual person and does not produce exact Elo.",
            "Chess.com ratings are shifted into Maia-2's pretrained rating buckets.",
            "Clock handling, premoves, mouse behaviour, and variant chess are not modelled.",
        ],
    }


def predict_from_checkpoint(
    checkpoint_path: str | Path,
    fen: str = "start",
    time_class: str | None = None,
    opponent_elo: int | None = None,
    temperature: float = 1.0,
    seed: int = 0,
    top_k: int = 5,
) -> dict[str, Any]:
    require_torch()
    model, checkpoint = load_clone_model(checkpoint_path)
    metadata = checkpoint["metadata"]
    if fen.strip().lower() == "start":
        fen = chess.Board().fen()
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise CloneError(f"Invalid FEN: {exc}") from exc
    if not board.is_valid():
        raise CloneError("The FEN describes an invalid chess position.")
    if not any(board.legal_moves):
        raise CloneError("There are no legal moves in this position.")
    if temperature <= 0:
        raise CloneError("temperature must be positive.")
    profiles = metadata.get("profiles") or {}
    profile_name = time_class or metadata.get("default_profile")
    if profile_name not in profiles:
        if time_class:
            raise CloneError(
                f"No {time_class!r} profile in this model. Available: {', '.join(sorted(profiles))}"
            )
        profile_name = default_profile_name(profiles)
    own_rating = safe_int(
        profiles[profile_name].get("rating"), metadata.get("default_elo_self", 1200)
    )
    opponent_rating = own_rating if opponent_elo is None else safe_int(opponent_elo, -1)
    if opponent_rating < 0:
        raise CloneError("opponent_elo must be non-negative.")
    shifted_self = elo_to_category(own_rating + safe_int(metadata.get("elo_shift"), 0))
    shifted_opponent = elo_to_category(
        opponent_rating + safe_int(metadata.get("elo_shift"), 0)
    )
    planes, legal, flipped = encode_position(board.fen())
    with torch.no_grad():
        logits, _, value = model(
            torch.from_numpy(planes[None]).float(),
            torch.tensor([shifted_self], dtype=torch.long),
            torch.tensor([shifted_opponent], dtype=torch.long),
        )
    legal_tensor = torch.zeros((1, N_MOVES), dtype=torch.bool)
    legal_tensor[0, legal] = True
    probabilities = torch.softmax(
        logits[0].float().masked_fill(~legal_tensor[0], float("-inf")) / temperature,
        dim=0,
    ).numpy()
    original_san = {move.uci(): board.san(move) for move in board.legal_moves}
    candidates = []
    for canonical_index in legal:
        uci = ALL_MOVES[canonical_index]
        actual_uci = mirror_move(uci) if flipped else uci
        candidates.append(
            {
                "uci": actual_uci,
                "san": original_san.get(actual_uci, actual_uci),
                "probability": float(probabilities[canonical_index]),
            }
        )
    candidates.sort(key=lambda item: item["probability"], reverse=True)
    rng = np.random.default_rng(seed)
    sample_index = int(
        rng.choice(len(probabilities), p=probabilities / probabilities.sum())
    )
    sampled_uci = ALL_MOVES[sample_index]
    sampled_uci = mirror_move(sampled_uci) if flipped else sampled_uci
    return {
        "username": metadata["username"],
        "fen": board.fen(),
        "time_class": profile_name,
        "elo_self": own_rating,
        "elo_oppo": opponent_rating,
        "temperature": temperature,
        "top_moves": candidates[: max(1, top_k)],
        "sampled_move": {
            "uci": sampled_uci,
            "san": original_san.get(sampled_uci, sampled_uci),
            "probability": float(probabilities[sample_index]),
        },
        "win_probability_side_to_move": float(
            max(0.0, min(1.0, float(value[0]) / 2 + 0.5))
        ),
    }


class _OnnxWrapper(torch.nn.Module if torch is not None else object):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, boards, elo_self, elo_oppo):
        logits, _, value = self.model(boards, elo_self, elo_oppo)
        return logits, value


def onnx_torch_predict(model, fen: str, category_self: int, category_opponent: int):
    planes, legal, flipped = encode_position(fen)
    with torch.no_grad():
        logits, _, value = model(
            torch.from_numpy(planes[None]).float(),
            torch.tensor([category_self], dtype=torch.long),
            torch.tensor([category_opponent], dtype=torch.long),
        )
    mask = torch.full((N_MOVES,), float("-inf"))
    mask[legal] = 0
    return (
        torch.softmax(logits[0].float() + mask, dim=0).numpy(),
        float(value[0]),
        flipped,
    )


def onnx_runtime_predict(session, fen: str, category_self: int, category_opponent: int):
    planes, legal, flipped = encode_position(fen)
    policy, value = session.run(
        None,
        {
            "boards": planes[None].astype(np.float32),
            "elo_self": np.asarray([category_self], dtype=np.int64),
            "elo_oppo": np.asarray([category_opponent], dtype=np.int64),
        },
    )
    masked = np.full(N_MOVES, -np.inf, dtype=np.float32)
    masked[legal] = policy[0][legal]
    probabilities = np.exp(masked - masked.max())
    return probabilities / probabilities.sum(), float(value[0]), flipped


def onnx_top_moves(
    probabilities: np.ndarray, flipped: bool, k: int = 5
) -> list[list[Any]]:
    order = np.argsort(-probabilities)[:k]
    return [
        [
            mirror_move(ALL_MOVES[index]) if flipped else ALL_MOVES[index],
            round(float(probabilities[index]), 6),
        ]
        for index in order
    ]


def export_onnx_model(
    model,
    checkpoint: dict[str, Any],
    heldout: dict[str, np.ndarray],
    config: CloneConfig,
    output_dir: Path,
) -> Path:
    require_torch()
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise CloneError(
            "ONNX export needs onnxruntime. Disable export_onnx or install onnxruntime."
        ) from exc
    metadata = checkpoint["metadata"]
    web_dir = output_dir / "web_model"
    web_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = web_dir / "model_fp32.onnx"
    final_path = web_dir / "model.onnx"
    model.cpu().eval()
    wrapper = _OnnxWrapper(model).eval()
    example = (
        torch.zeros(2, 18, 8, 8),
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2, dtype=torch.long),
    )
    dynamic_axes = {
        name: {0: "batch"}
        for name in ("boards", "elo_self", "elo_oppo", "policy", "value")
    }
    try:
        torch.onnx.export(
            wrapper,
            example,
            str(fp32_path),
            input_names=["boards", "elo_self", "elo_oppo"],
            output_names=["policy", "value"],
            dynamic_axes=dynamic_axes,
            opset_version=17,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            wrapper,
            example,
            str(fp32_path),
            input_names=["boards", "elo_self", "elo_oppo"],
            output_names=["policy", "value"],
            dynamic_axes=dynamic_axes,
            opset_version=17,
        )
    except Exception as exc:
        raise CloneError(f"ONNX export failed: {exc}") from exc
    quantized = False
    if config.quantize_onnx:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            str(fp32_path),
            str(final_path),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul"],
        )
        quantized = True
    else:
        shutil.copyfile(fp32_path, final_path)

    profiles = metadata["profiles"]
    default_name = metadata["default_profile"]
    default_rating = safe_int(profiles[default_name].get("rating"), 1200)
    shift = safe_int(metadata["elo_shift"])
    cases: list[tuple[str, int, int]] = [
        (
            chess.Board().fen(),
            elo_to_category(default_rating + shift),
            elo_to_category(default_rating + shift),
        )
    ]
    count = min(config.selftest_positions, len(heldout["move"]))
    rng = np.random.default_rng(config.seed + 23)
    for index in rng.choice(len(heldout["move"]), size=count, replace=False):
        cases.append(
            (
                str(heldout["fen"][index]),
                elo_to_category(int(heldout["elo_self"][index]) + shift),
                elo_to_category(int(heldout["elo_oppo"][index]) + shift),
            )
        )
    session_fp32 = ort.InferenceSession(
        str(fp32_path), providers=["CPUExecutionProvider"]
    )
    session_final = ort.InferenceSession(
        str(final_path), providers=["CPUExecutionProvider"]
    )
    agreement_fp32 = agreement_final = 0
    selftest = []
    for fen, category_self, category_opponent in cases:
        torch_probs, _, flipped = onnx_torch_predict(
            model, fen, category_self, category_opponent
        )
        fp32_probs, _, _ = onnx_runtime_predict(
            session_fp32, fen, category_self, category_opponent
        )
        final_probs, final_value, _ = onnx_runtime_predict(
            session_final, fen, category_self, category_opponent
        )
        agreement_fp32 += int(torch_probs.argmax() == fp32_probs.argmax())
        agreement_final += int(torch_probs.argmax() == final_probs.argmax())
        selftest.append(
            {
                "fen": fen,
                "catSelf": category_self,
                "catOppo": category_opponent,
                "top": onnx_top_moves(final_probs, flipped),
                "value": round(final_value, 5),
            }
        )
    print(
        f"ONNX self-test: fp32 {agreement_fp32}/{len(cases)}, shipped {agreement_final}/{len(cases)} top-1 matches",
        flush=True,
    )
    if agreement_final < 0.8 * len(cases) and quantized:
        print(
            "Quantised predictions drifted; shipping the fp32 ONNX model instead.",
            flush=True,
        )
        shutil.copyfile(fp32_path, final_path)
        quantized = False
        selftest = []
        for fen, category_self, category_opponent in cases:
            probs, value, flipped = onnx_runtime_predict(
                session_fp32, fen, category_self, category_opponent
            )
            selftest.append(
                {
                    "fen": fen,
                    "catSelf": category_self,
                    "catOppo": category_opponent,
                    "top": onnx_top_moves(probs, flipped),
                    "value": round(value, 5),
                }
            )
    if agreement_fp32 < 0.8 * len(cases):
        raise CloneError(
            "The fp32 ONNX model disagrees with PyTorch; the web export was not shipped."
        )
    fp32_path.unlink(missing_ok=True)
    training = metadata["training"]
    web_meta = {
        "version": 1,
        "username": metadata["username"],
        "baseModel": metadata["base_model_label"],
        "eloShift": shift,
        "eloBuckets": {
            "start": ELO_START,
            "end": ELO_END,
            "step": ELO_STEP,
            "count": N_ELO_CATEGORIES,
        },
        "profiles": profiles,
        "defaultProfile": default_name,
        "moves": ALL_MOVES,
        "quantized": quantized,
        "params": parameter_count(model),
        "sizeBytes": final_path.stat().st_size,
        "exportedAt": utc_now(),
        "training": {
            "finetuned": True,
            "trainPositions": training["train_positions"],
            "bestEpoch": training["best_epoch"],
            "device": training["device"],
            "trainSeconds": training["train_seconds"],
            "valBase": training["val_base"],
            "valFinetuned": training["val_finetuned"],
        },
        "selftest": selftest,
    }
    write_json(web_dir / "meta.json", web_meta, indent=None)
    print(
        f"ONNX model: {final_path} ({final_path.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )
    return final_path


def write_training_history(training_log: dict[str, Any], output_dir: Path) -> None:
    write_json(output_dir / "training_history.json", training_log)
    history = training_log["history"]
    keys = [
        "epoch",
        "train_loss",
        "train_top1",
        "n",
        "top1",
        "top3",
        "top5",
        "nll",
        "perplexity",
        "epoch_seconds",
    ]
    with (output_dir / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(history)


def model_card(
    checkpoint: dict[str, Any], config: CloneConfig, onnx_path: Path | None
) -> dict[str, Any]:
    metadata = checkpoint["metadata"]
    summary = metadata["data_summary"]
    return {
        "model_type": "Fine-tuned Maia-2 human move-prediction network",
        "created_at": metadata["created_at"],
        "player": metadata["username"],
        "base_model": metadata["base_model_label"],
        "maia2_package_version": metadata["maia2_version"],
        "standard_chess_only": True,
        "parameters": metadata["training"]["total_parameters"],
        "training_positions": metadata["training"]["train_positions"],
        "best_epoch": metadata["training"]["best_epoch"],
        "base_weights_selected": metadata["training"]["best_epoch"] == 0,
        "time_classes_used": summary["time_classes"],
        "game_split": summary["games"],
        "position_split": summary["positions"],
        "public_data_source": "Official chess.com public-data API",
        "heldout_game_urls": summary["holdout_urls"],
        "elo_shift": config.elo_shift,
        "benchmark_summary": metadata["benchmark"]["models"],
        "benchmark_positions": metadata["benchmark"]["evaluation"]["positions"],
        "onnx_available": onnx_path is not None,
        "limitations": metadata["limitations"],
        "responsible_use": "Personal/research imitation only. Do not impersonate the player or use on rated platforms.",
    }


def artifact_readme(checkpoint: dict[str, Any], onnx_path: Path | None) -> str:
    metadata = checkpoint["metadata"]
    username = metadata["username"]
    default_profile = metadata["default_profile"]
    rating = metadata["default_elo_self"]
    text = f"""# Maia-2 player clone: {username}

This bundle contains a Maia-2 network fine-tuned on **only {username}'s observed moves** in public standard-chess games from chess.com.

## Files

- `player_clone.pt` — full PyTorch weights plus player ratings, move vocabulary, training metadata, and benchmark.
- `benchmark.md` / `benchmark.json` — base Maia-2 vs clone on untouched games.
- `model_card.json` — data, configuration, split, and limitations.
- `heldout_games.pgn` — games excluded from training and validation.
- `heldout_positions.npz` — encoded held-out player moves for rerunning the benchmark.
- `training_history.csv` — epoch-by-epoch training and validation metrics.
- `data_summary.json` — game counts and filters.
- `config.json` — exact settings used for this run.
- `maia2_clone.py` — standalone training, inference, and benchmark code.

## Predict a move locally

Install PyTorch for your platform, then:

```bash
pip install numpy pandas chess einops gdown pyyaml pyzstd requests tqdm
pip install maia2==0.11.0 --no-deps --ignore-requires-python
python maia2_clone.py predict --checkpoint player_clone.pt --fen start --time-class {default_profile} --opponent-elo {rating}
python maia2_clone.py predict --checkpoint player_clone.pt --fen \"r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3\"
```

The result includes legal moves ranked by probability, a seeded sampled move, and the value head's estimated win probability for the side to move. To imitate habits and mistakes, **sample** at temperature 1 rather than always taking the argmax.

## Rerun the small benchmark

```bash
python maia2_clone.py benchmark --checkpoint player_clone.pt --heldout heldout_positions.npz
```

Use `--stockfish /usr/games/stockfish --stockfish-positions 50` for the optional move-quality check.

## Browser model
"""
    if onnx_path is not None:
        text += """
`web_model/model.onnx` and `web_model/meta.json` are compatible with this repository's web app. Copy them into `public/model/` to replace the bundled model, or choose both files with the app's **load from disk** control. The exporter compares ONNX Runtime against PyTorch on held-out positions before shipping.
"""
    else:
        text += "\nONNX export was disabled for this run. Set `EXPORT_ONNX = True` in the Colab notebook to create a browser-compatible model.\n"
    text += """
## Important limitations

- This is an approximation of observed move preferences, not a digital identity and not an exact Elo match.
- Standard chess only. Premoves, clock handling, mouse behaviour, openings outside the data, and chess variants are not modelled.
- Few games, mixed time classes, or rating differences can reduce fidelity. Read `benchmark.md` rather than assuming a successful clone.
- Do not impersonate the player, publish without permission where inappropriate, or use the model to cheat in rated games.
"""
    return text


def package_artifacts(output_dir: Path, username: str) -> Path:
    zip_path = output_dir.parent / f"{username_slug(username)}_maia2_clone.zip"
    with zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file():
                archive.write(
                    path,
                    Path(f"player_clone_{username_slug(username)}")
                    / path.relative_to(output_dir),
                )
    return zip_path


def run_all(config: CloneConfig) -> dict[str, Path]:
    require_torch()
    config.validate()
    slug = username_slug(config.username)
    work_dir = Path(config.work_dir).expanduser() / slug
    raw_dir = work_dir / "raw"
    processed_dir = work_dir / "processed"
    model_dir = work_dir / "maia2_models"
    artifact_dir = Path(config.output_dir).expanduser() / slug
    artifact_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Player: {config.username}\nWork/cache: {work_dir}\nArtifacts: {artifact_dir}",
        flush=True,
    )
    records, _profile = download_player_games(config, raw_dir)
    splits, summary, _web_payload, _heldout_pgn = prepare_dataset(
        records, config, processed_dir
    )
    splits = {
        name: add_elo_categories(values, config.elo_shift)
        for name, values in splits.items()
    }
    train_data = limited_data(
        splits["train"], config.max_train_positions, config.seed + 1
    )
    val_data = limited_data(splits["val"], config.max_val_positions, config.seed + 2)
    heldout_data = splits["heldout"]
    benchmark_data = limited_data(
        heldout_data, config.max_benchmark_positions, config.seed + 3
    )
    base_name = config.base_model
    if base_name == "auto":
        base_name = (
            "rapid" if set(config.time_classes) <= {"rapid", "daily"} else "blitz"
        )
    print(
        f"Loading pretrained Maia-2 ({base_name}). The first run downloads its official weights.",
        flush=True,
    )
    model = load_base_model(config, base_name, model_dir)
    device, _device_kind = resolve_device()
    settings = resolved_training_settings(config, device)
    amp_context, scaler, amp_name = configure_amp(device, config.precision)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    print(
        f"Device: {settings['device_name']} | precision: {amp_name} | freeze: {settings['freeze']}",
        flush=True,
    )
    model.to(device)
    batch_size = settings["physical_batch_size"]
    print("Scoring the untouched base model...", flush=True)
    base_val, _ = evaluate_policy(
        model, val_data, device, batch_size, amp_context, amp_name
    )
    _base_holdout, base_details = evaluate_policy(
        model, benchmark_data, device, batch_size, amp_context, amp_name
    )
    base_state = copy_state(model)
    model, training_log = train_model(
        model,
        base_state,
        train_data,
        val_data,
        base_val,
        config,
        device,
        settings,
        amp_context,
        scaler,
        amp_name,
    )
    _clone_holdout, clone_details = evaluate_policy(
        model, benchmark_data, device, batch_size, amp_context, amp_name
    )
    print("Running the final unseen-game benchmark...", flush=True)
    benchmark = run_benchmark(
        base_details, clone_details, benchmark_data, summary, base_name, config
    )
    if config.stockfish_positions > 0:
        print(
            "Stockfish is optional; move-prediction results above are already complete.",
            flush=True,
        )
        base_for_stockfish = load_base_model(config, base_name, model_dir).to(device)
        benchmark["stockfish"] = run_stockfish_benchmark(
            base_for_stockfish, model, benchmark_data, config, device, amp_context
        )
    print_benchmark(benchmark)
    metadata = checkpoint_metadata(
        config, summary, base_name, training_log, benchmark, device
    )
    checkpoint_path = artifact_dir / "player_clone.pt"
    save_checkpoint(checkpoint_path, model, metadata)
    write_json(artifact_dir / "config.json", dataclasses.asdict(config))
    write_json(artifact_dir / "data_summary.json", summary)
    write_json(artifact_dir / "heldout_games.json", _web_payload, indent=None)
    shutil.copyfile(
        processed_dir / "heldout_games.pgn", artifact_dir / "heldout_games.pgn"
    )
    np.savez(artifact_dir / "heldout_positions.npz", **heldout_data)
    write_training_history(training_log, artifact_dir)
    write_benchmark_outputs(benchmark, artifact_dir)
    onnx_path = None
    if config.export_onnx:
        onnx_path = export_onnx_model(
            model, {"metadata": metadata}, heldout_data, config, artifact_dir
        )
    elif (artifact_dir / "web_model").exists():
        shutil.rmtree(
            artifact_dir / "web_model"
        )  # Do not package a stale model from an earlier run.
    write_json(
        artifact_dir / "model_card.json",
        model_card({"metadata": metadata}, config, onnx_path),
    )
    (artifact_dir / "README.md").write_text(
        artifact_readme({"metadata": metadata}, onnx_path), encoding="utf-8"
    )
    shutil.copyfile(Path(__file__).resolve(), artifact_dir / "maia2_clone.py")
    zip_path = package_artifacts(artifact_dir, config.username)
    print(f"\nSaved PyTorch model: {checkpoint_path}", flush=True)
    print(f"Benchmark: {artifact_dir / 'benchmark.md'}", flush=True)
    print(f"Artifact directory: {artifact_dir}", flush=True)
    print(f"BUNDLE_PATH={zip_path}", flush=True)
    return {
        "artifact_dir": artifact_dir,
        "checkpoint": checkpoint_path,
        "benchmark": artifact_dir / "benchmark.md",
        "bundle": zip_path,
    }


def run_benchmark_only(args: argparse.Namespace) -> None:
    require_torch()
    model, checkpoint = load_clone_model(args.checkpoint)
    metadata = checkpoint["metadata"]
    config = CloneConfig.from_mapping(metadata["config"])
    if args.stockfish is not None:
        config.stockfish_path = args.stockfish
    if args.stockfish_positions is not None:
        config.stockfish_positions = args.stockfish_positions
    if args.stockfish_depth is not None:
        config.stockfish_depth = args.stockfish_depth
    if args.benchmark_positions is not None:
        config.max_benchmark_positions = args.benchmark_positions
    config.validate()
    heldout_path = (
        Path(args.heldout)
        if args.heldout
        else Path(args.checkpoint).parent / "heldout_positions.npz"
    )
    data = load_npz(heldout_path)
    data = add_elo_categories(data, config.elo_shift)
    data = limited_data(data, config.max_benchmark_positions, config.seed + 3)
    device, _ = resolve_device()
    settings = resolved_training_settings(config, device)
    amp_context, _scaler, _amp_name = configure_amp(device, config.precision)
    base_model = load_base_model(config, metadata["base_model"], Path(args.model_dir))
    base_model.to(device)
    model.to(device)
    _base_metrics, base_details = evaluate_policy(
        base_model, data, device, settings["physical_batch_size"], amp_context, ""
    )
    _clone_metrics, clone_details = evaluate_policy(
        model, data, device, settings["physical_batch_size"], amp_context, ""
    )
    report = run_benchmark(
        base_details,
        clone_details,
        data,
        metadata["data_summary"],
        metadata["base_model"],
        config,
    )
    if config.stockfish_positions > 0:
        report["stockfish"] = run_stockfish_benchmark(
            base_model, model, data, config, device, amp_context
        )
    output_dir = Path(args.out) if args.out else Path(args.checkpoint).parent
    write_benchmark_outputs(report, output_dir)
    print_benchmark(report)
    print(f"Benchmark written to {output_dir / 'benchmark.md'}", flush=True)


# ---------------------------------------------------------------------------
# Command-line interface.
# ---------------------------------------------------------------------------


def load_config(path: str | None) -> CloneConfig:
    if not path:
        return CloneConfig.from_mapping({})
    try:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CloneError(f"Could not read config {path}: {exc}") from exc
    if not isinstance(values, dict):
        raise CloneError("The config JSON must be an object.")
    return CloneConfig.from_mapping(values)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    all_parser = subparsers.add_parser(
        "all", help="download, train, benchmark, export, and package"
    )
    all_parser.add_argument(
        "--config", help="JSON config generated by the Colab notebook"
    )
    benchmark_parser = subparsers.add_parser(
        "benchmark", help="rerun the small held-out benchmark"
    )
    benchmark_parser.add_argument("--checkpoint", required=True)
    benchmark_parser.add_argument(
        "--heldout", help="heldout_positions.npz (default: next to checkpoint)"
    )
    benchmark_parser.add_argument("--model-dir", default="maia2_models")
    benchmark_parser.add_argument("--out")
    benchmark_parser.add_argument("--benchmark-positions", type=int)
    benchmark_parser.add_argument("--stockfish")
    benchmark_parser.add_argument("--stockfish-positions", type=int)
    benchmark_parser.add_argument("--stockfish-depth", type=int)
    predict_parser = subparsers.add_parser(
        "predict", help="rank legal moves in one FEN"
    )
    predict_parser.add_argument("--checkpoint", required=True)
    predict_parser.add_argument("--fen", default="start", help="FEN string, or 'start'")
    predict_parser.add_argument("--time-class", choices=TIME_CLASSES)
    predict_parser.add_argument("--opponent-elo", type=int)
    predict_parser.add_argument("--temperature", type=float, default=1.0)
    predict_parser.add_argument("--seed", type=int, default=0)
    predict_parser.add_argument("--top-k", type=int, default=5)
    predict_parser.add_argument("--json", action="store_true", dest="as_json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "all":
            run_all(load_config(args.config))
        elif args.command == "benchmark":
            run_benchmark_only(args)
        elif args.command == "predict":
            result = predict_from_checkpoint(
                args.checkpoint,
                args.fen,
                args.time_class,
                args.opponent_elo,
                args.temperature,
                args.seed,
                args.top_k,
            )
            if args.as_json:
                print(json.dumps(result, indent=2))
            else:
                print(
                    f"{result['username']} | {result['time_class']} | own Elo {result['elo_self']} | opponent Elo {result['elo_oppo']}"
                )
                for rank, move in enumerate(result["top_moves"], 1):
                    print(
                        f"{rank}. {move['san']:<8} ({move['uci']})  {100 * move['probability']:.2f}%"
                    )
                sampled = result["sampled_move"]
                print(
                    f"Sampled move: {sampled['san']} ({sampled['uci']}) | P={100 * sampled['probability']:.2f}%"
                )
                print(
                    f"Estimated win probability (side to move): {100 * result['win_probability_side_to_move']:.1f}%"
                )
        return 0
    except (CloneError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            print(
                "\nERROR: Out of memory. Set BATCH_SIZE=128 or 64 in the Colab configuration and rerun. "
                "Downloaded archives are cached, so you do not need to redownload all games.",
                file=sys.stderr,
            )
            return 2
        raise


if __name__ == "__main__":
    raise SystemExit(main())

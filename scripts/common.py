"""Shared helpers for the "clone a player with Maia-2" pipeline.

The board encoding, move vocabulary and Elo buckets below are a faithful
NumPy port of the ones in the open-source Maia-2 repository
(https://github.com/CSSLab/maia2, MIT licence) so that
  * the data-prep step does not need PyTorch, and
  * the browser (src/lib/maiaEncoding.ts) can be tested against the same logic.
`scripts/test_encoding.py` asserts parity with the real maia2 package.

Conventions (identical to Maia-2):
  * The model always "sees" the position from the side to move's point of view:
    when Black is to move, the board is mirrored (`board.mirror()`) and the move
    label is mirrored with it.
  * 18 input planes: 12 piece planes, side-to-move, 4 castling rights, en-passant.
  * Output vocabulary: 1880 UCI moves.
  * Elo is conditioned through 11 buckets: <1100, 1100-1199, ... 1900-1999, >=2000.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import chess
import numpy as np

N_CHANNELS = 18
MAX_LEGAL = 256  # chess has at most 218 legal moves in any position
PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

# --------------------------------------------------------------------------- #
# Elo buckets
# --------------------------------------------------------------------------- #
ELO_START, ELO_END, ELO_STEP = 1100, 2000, 100
N_ELO_CATEGORIES = 11


def elo_to_category(elo: float) -> int:
    """Same mapping as maia2.utils.map_to_category."""
    if elo < ELO_START:
        return 0
    if elo >= ELO_END:
        return N_ELO_CATEGORIES - 1
    return 1 + int((elo - ELO_START) // ELO_STEP)


# --------------------------------------------------------------------------- #
# Move vocabulary (1880 moves) and mirroring
# --------------------------------------------------------------------------- #
def _generate_pawn_promotions() -> list[str]:
    promos = []
    for f in "abcdefgh":
        for p in "qrbn":
            promos.append(f"{f}7{f}8{p}")
        if f != "a":
            lf = chr(ord(f) - 1)
            for p in "qrbn":
                promos.append(f"{f}7{lf}8{p}")
        if f != "h":
            rf = chr(ord(f) + 1)
            for p in "qrbn":
                promos.append(f"{f}7{rf}8{p}")
    return promos


def get_all_possible_moves() -> list[str]:
    """Identical ordering to maia2.utils.get_all_possible_moves()."""
    moves = []
    for rank in range(8):
        for file in range(8):
            sq = chess.square(file, rank)
            for piece in (chess.QUEEN, chess.KNIGHT):
                b = chess.Board(None)
                b.set_piece_at(sq, chess.Piece(piece, chess.WHITE))
                moves.extend(m.uci() for m in b.legal_moves)
    return moves + _generate_pawn_promotions()


ALL_MOVES = get_all_possible_moves()
MOVE_TO_IDX = {m: i for i, m in enumerate(ALL_MOVES)}
N_MOVES = len(ALL_MOVES)


def mirror_move(uci: str) -> str:
    def ms(s: str) -> str:
        return s[0] + str(9 - int(s[1]))

    return ms(uci[:2]) + ms(uci[2:4]) + uci[4:]


# --------------------------------------------------------------------------- #
# Board -> planes
# --------------------------------------------------------------------------- #
def board_to_planes(board: chess.Board) -> np.ndarray:
    """Port of maia2.utils.board_to_tensor -> uint8 array (18, 8, 8)."""
    t = np.zeros((N_CHANNELS, 8, 8), dtype=np.uint8)
    for i, pt in enumerate(PIECE_TYPES):
        for color, off in ((chess.WHITE, 0), (chess.BLACK, 6)):
            for sq in board.pieces(pt, color):
                r, c = divmod(sq, 8)
                t[i + off, r, c] = 1
    if board.turn == chess.WHITE:
        t[12, :, :] = 1
    rights = [
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    ]
    for i, r in enumerate(rights):
        if r:
            t[13 + i, :, :] = 1
    if board.ep_square is not None:
        r, c = divmod(board.ep_square, 8)
        t[17, r, c] = 1
    return t


def canonical_board(fen: str) -> tuple[chess.Board, bool]:
    """Board as the model sees it (side to move = White) + whether it was flipped."""
    b = chess.Board(fen)
    if b.turn == chess.BLACK:
        return b.mirror(), True
    return b, False


def encode_position(fen: str):
    """-> (planes uint8 (18,8,8), legal move indices (list[int]), flipped(bool))."""
    b, flipped = canonical_board(fen)
    planes = board_to_planes(b)
    legal = [MOVE_TO_IDX[m.uci()] for m in b.legal_moves]
    return planes, legal, flipped


def pad_legal(legal: list[int]) -> np.ndarray:
    out = np.full(MAX_LEGAL, -1, dtype=np.int16)
    out[: len(legal)] = legal
    return out


# --------------------------------------------------------------------------- #
# PGN helpers
# --------------------------------------------------------------------------- #
_CLK = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")


def parse_clock(comment: str) -> float:
    """Seconds left on the clock (from chess.com `[%clk h:mm:ss.d]`), -1 if absent."""
    m = _CLK.search(comment or "")
    if not m:
        return -1.0
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: str | Path, obj, indent: int | None = 2) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)


def load_split(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

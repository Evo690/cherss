#!/usr/bin/env python3
"""Sanity test: our NumPy encoding must be IDENTICAL to the official maia2 package.

  pip install maia2 --no-deps && python scripts/test_encoding.py

Also writes tests/encoder_fixtures.json (used by tests/encoder_parity.ts to check
that the browser's TypeScript encoder produces the same tensors).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import chess
import numpy as np

from common import ALL_MOVES, N_ELO_CATEGORIES, board_to_planes, canonical_board, elo_to_category


def sample_positions(n_games: int = 60, seed: int = 7) -> list[str]:
    rnd = random.Random(seed)
    fens = []
    for _ in range(n_games):
        b = chess.Board()
        for _ in range(rnd.randint(0, 120)):
            if b.is_game_over():
                break
            fens.append(b.fen())  # python-chess default: ep square only if capture is legal
            b.push(rnd.choice(list(b.legal_moves)))
    # a few hand-made edge cases: castling rights, ep, promotions
    fens += [
        "r3k2r/pppq1ppp/2n2n2/3pp3/1b1PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 3",
        "8/P6k/8/8/8/8/p6K/8 w - - 0 1",
        "8/P6k/8/8/8/8/p6K/8 b - - 0 1",
    ]
    return fens


def main() -> None:
    fens = sample_positions()
    fixtures = []
    for fen in fens:
        b, flipped = canonical_board(fen)
        planes = board_to_planes(b)
        legal = sorted(m.uci() for m in b.legal_moves)
        fixtures.append({"fen": fen, "flipped": flipped, "ones": np.flatnonzero(planes.reshape(-1)).tolist(),
                         "legal": legal})  # canonical (side-to-move = White) orientation, like the model's vocab
    Path("tests").mkdir(exist_ok=True)
    Path("tests/encoder_fixtures.json").write_text(json.dumps(fixtures))
    print(f"wrote tests/encoder_fixtures.json ({len(fixtures)} positions)")

    try:
        import torch
        from maia2.utils import board_to_tensor, create_elo_dict, get_all_possible_moves, map_to_category
    except Exception as e:  # maia2 not installed -> only fixtures
        print("maia2 not importable, skipped parity check:", e)
        return

    assert ALL_MOVES == get_all_possible_moves(), "move vocabulary differs from maia2!"
    elo_dict = create_elo_dict()
    assert len(elo_dict) == N_ELO_CATEGORIES
    for elo in range(500, 2500, 7):
        assert elo_to_category(elo) == map_to_category(elo, elo_dict), elo
    for fen in fens:
        b = chess.Board(fen)
        ref = board_to_tensor(b if b.turn == chess.WHITE else b.mirror()).numpy().astype(np.uint8)
        mine = board_to_planes(canonical_board(fen)[0])
        assert (ref == mine).all(), f"plane mismatch for {fen}"
    print(f"OK - vocabulary ({len(ALL_MOVES)} moves), Elo buckets and {len(fens)} board encodings match maia2")


if __name__ == "__main__":
    main()

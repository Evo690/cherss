#!/usr/bin/env python3
"""Step 2 - turn the downloaded games into position-level training data.

* Only moves played BY THE TARGET PLAYER become training samples
  (we want to imitate them, not their opponents).
* Splits are made per GAME (never per position -> no leakage):
    heldout : the most recent --holdout-games games.  Never used for training
              or model selection. Chronological, like real deployment.
    val     : random --val-frac of the remaining games (early stopping).
    train   : everything else.
* Output (data/processed/): train.npz, val.npz, heldout.npz, summary.json,
  heldout.pgn  + (optional) public/data/heldout.json for the web UI.

Example
  python scripts/prepare_dataset.py --user uchihamadara_169 --holdout-games 25
"""
from __future__ import annotations

import argparse
import io
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from common import (
    MOVE_TO_IDX,
    encode_position,
    mirror_move,
    pad_legal,
    parse_clock,
    read_jsonl,
    write_json,
)

RESULT_SCORE = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}


def extract_game(rec: dict, user: str, min_clock: float, skip_first: int):
    """Return (samples, meta) for one chess.com game record, or None to skip."""
    white, black = rec["white"], rec["black"]
    if white["username"].lower() == user:
        color, me, opp = chess.WHITE, white, black
    elif black["username"].lower() == user:
        color, me, opp = chess.BLACK, black, white
    else:
        return None

    game = chess.pgn.read_game(io.StringIO(rec["pgn"]))
    if game is None:
        return None
    score = RESULT_SCORE.get(game.headers.get("Result", "*"))
    if score is None:
        return None
    value = score if color == chess.WHITE else -score

    board = game.board()
    samples, sans, ply = [], [], 0
    for node in game.mainline():
        move = node.move
        sans.append(board.san(move))
        if board.turn == color and ply >= skip_first:
            clk = parse_clock(node.comment)
            if not (min_clock > 0 and 0 <= clk < min_clock):
                samples.append((board.fen(), move.uci(), ply, clk))
        board.push(move)
        ply += 1
    if ply < 2:
        return None

    meta = {
        "url": rec.get("url"),
        "endTime": rec.get("end_time"),
        "timeClass": rec.get("time_class"),
        "timeControl": rec.get("time_control"),
        "color": "white" if color == chess.WHITE else "black",
        "result": game.headers.get("Result"),
        "playerResult": me.get("result"),
        "playerRating": me.get("rating"),
        "opponent": {"name": opp.get("username"), "rating": opp.get("rating")},
        "plies": ply,
        "moves": sans,
    }
    return samples, meta, me.get("rating"), opp.get("rating"), value


class Bucket:
    """Accumulates encoded samples for one split."""

    def __init__(self, keep_fen: bool = False):
        self.keep_fen = keep_fen
        self.planes, self.move, self.legal = [], [], []
        self.elo_self, self.elo_oppo, self.value = [], [], []
        self.ply, self.game, self.clock = [], [], []
        self.fen, self.uci, self.time_class = [], [], []

    def add_game(self, gid: int, samples, r_me, r_opp, value, time_class):
        for fen, uci, ply, clk in samples:
            planes, legal, flipped = encode_position(fen)
            label = MOVE_TO_IDX[mirror_move(uci) if flipped else uci]
            self.planes.append(planes)
            self.move.append(label)
            self.legal.append(pad_legal(legal))
            self.elo_self.append(r_me)
            self.elo_oppo.append(r_opp)
            self.value.append(value)
            self.ply.append(ply)
            self.game.append(gid)
            self.clock.append(clk)
            self.time_class.append(time_class)
            if self.keep_fen:
                self.fen.append(fen)
                self.uci.append(uci)

    def __len__(self):
        return len(self.move)

    def save(self, path: Path):
        d = dict(
            planes=np.stack(self.planes) if self.planes else np.zeros((0, 18, 8, 8), np.uint8),
            move=np.array(self.move, dtype=np.int16),
            legal=np.stack(self.legal) if self.legal else np.zeros((0, 256), np.int16),
            elo_self=np.array(self.elo_self, dtype=np.int16),
            elo_oppo=np.array(self.elo_oppo, dtype=np.int16),
            value=np.array(self.value, dtype=np.int8),
            ply=np.array(self.ply, dtype=np.int16),
            game=np.array(self.game, dtype=np.int32),
            clock=np.array(self.clock, dtype=np.float32),
            time_class=np.array(self.time_class, dtype="U8"),
        )
        if self.keep_fen:
            d["fen"] = np.array(self.fen, dtype="U100")
            d["uci"] = np.array(self.uci, dtype="U6")
        np.savez_compressed(path, **d)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True)
    ap.add_argument("--games", default="data/raw/games.jsonl")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--web-out", default="public/data/heldout.json", help="held-out games for the web UI ('' to skip)")
    ap.add_argument("--time-classes", default="bullet,blitz,rapid", help="comma list (daily is excluded by default)")
    ap.add_argument("--holdout-games", type=int, default=25, help="most recent N games kept out of training")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--min-clock", type=float, default=0.0, help="drop moves played with < N sec left (0 = keep all)")
    ap.add_argument("--skip-first-plies", type=int, default=0, help="ignore the first N plies (0 = keep the opening book)")
    ap.add_argument("--rated-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    user = args.user.strip().lower()
    classes = {c.strip() for c in args.time_classes.split(",") if c.strip()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    raw = read_jsonl(args.games)
    keep = [
        g
        for g in raw
        if g.get("rules") == "chess"
        and g.get("time_class") in classes
        and (g.get("rated") or not args.rated_only)
        and g.get("white") and g.get("black")
    ]
    keep.sort(key=lambda g: g.get("end_time") or 0)
    print(f"{len(raw)} downloaded -> {len(keep)} games after filters ({', '.join(sorted(classes))})")

    # --- parse everything once -------------------------------------------------
    parsed = []
    for i, rec in enumerate(keep):
        r = extract_game(rec, user, args.min_clock, args.skip_first_plies)
        if r is not None and r[0]:
            parsed.append((rec, r))
        if (i + 1) % 500 == 0:
            print(f"  parsed {i + 1}/{len(keep)}")
    n = len(parsed)
    if n < 10:
        raise SystemExit("Not enough usable games.")

    # --- split by game ---------------------------------------------------------
    n_hold = min(args.holdout_games, max(1, n // 5))
    held_idx = list(range(n - n_hold, n))
    rest = list(range(n - n_hold))
    rng = random.Random(args.seed)
    rng.shuffle(rest)
    n_val = int(round(len(rest) * args.val_frac)) if args.val_frac > 0 else 0
    val_idx, train_idx = set(rest[:n_val]), set(rest[n_val:])

    buckets = {"train": Bucket(), "val": Bucket(), "heldout": Bucket(keep_fen=True)}
    web_games, class_stats = [], defaultdict(lambda: {"games": 0, "positions": 0, "rating": None, "last_time": 0})
    held_pgn = []
    for gid, (rec, (samples, meta, r_me, r_opp, value)) in enumerate(parsed):
        if gid in held_idx:
            name = "heldout"
        elif gid in val_idx:
            name = "val"
        else:
            name = "train"
        buckets[name].add_game(gid, samples, r_me, r_opp, value, rec["time_class"])
        if name == "heldout":
            web_games.append({"id": gid, **{k: v for k, v in meta.items()}})
            held_pgn.append(rec["pgn"])
        else:
            cs = class_stats[rec["time_class"]]
            cs["games"] += 1
            cs["positions"] += len(samples)
            if (rec.get("end_time") or 0) >= cs["last_time"]:
                cs["last_time"], cs["rating"] = rec.get("end_time") or 0, r_me

    for name, b in buckets.items():
        b.save(out / f"{name}.npz")
        print(f"  {name:8s}: {len(b):7d} positions")

    (out / "heldout.pgn").write_text("\n\n".join(held_pgn))
    profiles = {c: {"rating": v["rating"], "games": v["games"], "positions": v["positions"]} for c, v in class_stats.items()}
    summary = {
        "username": args.user,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "time_classes": sorted(classes),
        "games": {"train": len(train_idx), "val": len(val_idx), "heldout": n_hold},
        "positions": {k: len(b) for k, b in buckets.items()},
        "profiles": profiles,
        "holdout_range": [web_games[0]["endTime"], web_games[-1]["endTime"]],
        "min_clock": args.min_clock,
        "seed": args.seed,
        "heldout_urls": [g["url"] for g in web_games],
    }
    write_json(out / "summary.json", summary)

    if args.web_out:
        write_json(
            args.web_out,
            {"username": args.user, "generatedAt": summary["generated_at"], "games": web_games},
            indent=None,
        )
        print(f"web held-out file -> {args.web_out}")

    print("\nProfiles (rating = latest rating seen in the training games):")
    for c, p in sorted(profiles.items(), key=lambda kv: -kv[1]["positions"]):
        print(f"  {c:7s} rating {p['rating']}  games {p['games']}  positions {p['positions']}")
    avg = Counter(len(s[0]) for _, s in parsed)
    print(f"mean player moves/game: {sum(k * v for k, v in avg.items()) / n:.1f}")


if __name__ == "__main__":
    main()

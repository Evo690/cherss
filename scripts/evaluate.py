#!/usr/bin/env python3
"""Step 4 - evaluate on the HELD-OUT games (never seen in training).

Two questions are answered:

 A. "Does it play like them?"   (move prediction on held-out positions)
      top-1 / top-3 / top-5 accuracy, perplexity, per game phase,
      base Maia-2 vs. the fine-tuned model.

 B. "Is it the same strength?"  (needs a Stockfish binary: apt-get install stockfish)
      For a sample of held-out positions Stockfish scores
        - the move the real player actually played,
        - a move SAMPLED from the fine-tuned bot,
        - a move sampled from the base Maia-2 bot,
      and we compare average centipawn loss and blunder / mistake rates.
      If the bot's numbers are close to the player's, it plays at their level.

Writes public/data/eval_report.json which the web UI shows in its Evaluate tab.
"""
from __future__ import annotations

import argparse
import json
import shlex
from datetime import datetime, timezone
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

from common import ALL_MOVES, mirror_move
from common import load_split
from model_utils import evaluate_model, get_device, load_base, load_finetuned, policy_probs


def phase_of(data: dict) -> np.ndarray:
    pieces = data["planes"][:, :12].reshape(len(data["move"]), -1).sum(1)
    ply = data["ply"]
    return np.where(ply < 20, "opening", np.where(pieces <= 14, "endgame", "middlegame"))


def slice_metrics(details: dict, mask: np.ndarray) -> dict:
    r, nll = details["rank"][mask], details["nll_each"][mask]
    if len(r) == 0:
        return {"n": 0}
    return {"n": int(len(r)), "top1": float((r <= 1).mean()), "top3": float((r <= 3).mean()),
            "top5": float((r <= 5).mean()), "perplexity": float(np.exp(nll.mean()))}


def full_metrics(model, data, device, kind, shift, bs):
    d = evaluate_model(model, data, device, kind, shift, bs, details=True)
    ph = phase_of(data)
    by_phase = {p: slice_metrics(d, ph == p) for p in ("opening", "middlegame", "endgame")}
    per_game = {}
    for g in np.unique(data["game"]):
        m = data["game"] == g
        per_game[int(g)] = slice_metrics(d, m)
    out = {k: v for k, v in d.items() if k not in ("rank", "nll_each")}
    out["by_phase"], out["per_game"] = by_phase, per_game
    return out


def sample_moves(model, data, idx, device, shift, temperature, rng):
    """One sampled move (as real-board UCI) per position + argmax move."""
    probs = policy_probs(model, data, idx, device, shift, temperature).numpy()
    sampled, greedy = [], []
    for row, i in enumerate(idx):
        p = probs[row] / probs[row].sum()
        s, g = int(rng.choice(len(p), p=p)), int(p.argmax())
        flipped = chess.Board(str(data["fen"][i])).turn == chess.BLACK
        f = (lambda k: mirror_move(ALL_MOVES[k])) if flipped else (lambda k: ALL_MOVES[k])
        sampled.append(f(s))
        greedy.append(f(g))
    return sampled, greedy


def cp_loss_stats(losses: list[float]) -> dict:
    a = np.array(losses)
    return {"n": int(len(a)), "acpl": float(a.mean()), "median_cpl": float(np.median(a)),
            "inaccuracy": float(((a >= 50) & (a < 100)).mean()),
            "mistake": float(((a >= 100) & (a < 200)).mean()),
            "blunder": float((a >= 200).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--base", default=None, help="override base type (default: whatever the checkpoint used)")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0, help="sampling temperature for the strength test")
    ap.add_argument("--stockfish", default="", help="path to a stockfish binary (enables the strength test)")
    ap.add_argument("--sf-depth", type=int, default=10)
    ap.add_argument("--sf-positions", type=int, default=300)
    ap.add_argument("--out", default="public/data/eval_report.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = load_split(Path(args.data) / "heldout.npz")
    device, kind = get_device(args.device)
    tuned, ck = load_finetuned(args.checkpoint)
    meta = ck["meta"]
    shift = meta["elo_shift"]
    base = load_base(args.base or meta["base"], None, args.models_dir)
    tuned.to(device)
    base.to(device)
    n = len(data["move"])
    print(f"held-out: {len(np.unique(data['game']))} games, {n} player moves")

    report = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "username": meta["username"],
        "heldoutGames": int(len(np.unique(data["game"]))),
        "heldoutPositions": int(n),
        "eloShift": shift,
        "trainPositions": meta["train_positions"],
        "baseModel": f"maia2-{meta['base']}",
        "epochs": meta["best_epoch"],
        "validation": {"base": meta["val_base"], "finetuned": meta["val_finetuned"]},
    }

    # ---- A. human-likeness ---------------------------------------------------
    print("\nA. move prediction on held-out games")
    report["base"] = full_metrics(base, data, device, kind, shift, args.batch_size)
    report["finetuned"] = full_metrics(tuned, data, device, kind, shift, args.batch_size)
    for name in ("base", "finetuned"):
        r = report[name]
        print(f"  {name:10s} top1 {r['top1']:.3f}  top3 {r['top3']:.3f}  top5 {r['top5']:.3f}  ppl {r['perplexity']:.2f}")
        for ph, v in r["by_phase"].items():
            if v["n"]:
                print(f"      {ph:11s} n={v['n']:4d} top1 {v['top1']:.3f}")

    # ---- B. strength match (Stockfish) --------------------------------------
    if args.stockfish:
        print("\nB. strength match with Stockfish (depth", args.sf_depth, ")")
        rng = np.random.default_rng(args.seed)
        idx = np.sort(rng.choice(n, size=min(args.sf_positions, n), replace=False))
        player_moves = [str(data["uci"][i]) for i in idx]
        bot_s, bot_g = sample_moves(tuned, data, idx, device, shift, args.temperature, rng)
        base_s, _ = sample_moves(base, data, idx, device, shift, args.temperature, rng)

        engine = chess.engine.SimpleEngine.popen_uci(shlex.split(args.stockfish))
        limit = chess.engine.Limit(depth=args.sf_depth)
        loss = {"player": [], "bot_sampled": [], "bot_best_guess": [], "base_sampled": []}

        def score(board, move):
            info = engine.analyse(board, limit, root_moves=[chess.Move.from_uci(move)])
            return max(-1000, min(1000, info["score"].pov(board.turn).score(mate_score=1000)))

        for row, i in enumerate(idx):
            board = chess.Board(str(data["fen"][i]))
            best = engine.analyse(board, limit)["score"].pov(board.turn).score(mate_score=1000)
            best = max(-1000, min(1000, best))
            for key, mv in (("player", player_moves[row]), ("bot_sampled", bot_s[row]),
                            ("bot_best_guess", bot_g[row]), ("base_sampled", base_s[row])):
                loss[key].append(max(0, best - score(board, mv)))
            if (row + 1) % 50 == 0:
                print(f"  analysed {row + 1}/{len(idx)}")
        engine.quit()
        report["strength"] = {"depth": args.sf_depth, "temperature": args.temperature,
                              **{k: cp_loss_stats(v) for k, v in loss.items()}}
        for k, v in report["strength"].items():
            if isinstance(v, dict):
                print(f"  {k:15s} ACPL {v['acpl']:6.1f}  inacc {v['inaccuracy']:.1%}  mistakes {v['mistake']:.1%}  blunders {v['blunder']:.1%}")
    else:
        print("\n(skipping Stockfish strength test; pass --stockfish /usr/games/stockfish to enable)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"\nreport -> {args.out}")


if __name__ == "__main__":
    main()

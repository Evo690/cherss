#!/usr/bin/env python3
"""Step 3 - fine-tune pretrained Maia-2 on ONE player's moves.

We do not train from scratch: Maia-2 (CSSLab, NeurIPS 2024) already predicts
human moves at every rating level. We start from its released weights
('blitz' or 'rapid') and continue training on this player's own moves, so the
net learns their openings, habits and typical mistakes. The net is also
conditioned on (own rating, opponent rating) like the original.

Runs on a CUDA GPU, a Colab TPU (torch_xla) or just the CPU:
  python scripts/finetune.py --device auto            # picks cuda > tpu > mps > cpu

Tips
  * Small data / CPU : --freeze trunk (or heads) trains faster and overfits less.
  * Lots of data/GPU : --freeze none (default) with lr 3e-5.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import load_split
from model_utils import (
    autocast_ctx,
    evaluate_model,
    get_device,
    legal_mask,
    load_base,
    n_params,
    sync,
    to_batch,
)

HEAD_PREFIXES = ("fc_1", "fc_2", "fc_3", "last_ln", "elo_embedding")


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--base", default="blitz", choices=["blitz", "rapid"], help="which pretrained Maia-2 to start from")
    ap.add_argument("--base-checkpoint", default=None, help="local maia2 .pt (if the Google-Drive download is rate-limited)")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "xla", "mps", "cpu"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5, help="trunk learning rate")
    ap.add_argument("--head-lr-mult", type=float, default=3.0, help="heads + Elo embeddings learn this much faster")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--freeze", default="none", choices=["none", "trunk", "heads"])
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--value-coef", type=float, default=0.1, help="weight of the auxiliary win-prob loss")
    ap.add_argument("--elo-shift", type=int, default=250,
                    help="added to chess.com ratings before bucketing (Maia-2 was trained on Lichess ratings, "
                         "which run higher at this level). 0 disables.")
    ap.add_argument("--patience", type=int, default=2, help="stop after N epochs without val improvement")
    ap.add_argument("--max-train", type=int, default=0, help="train on a random subset of N positions (0 = all)")
    ap.add_argument("--max-val", type=int, default=0, help="cap validation positions (0 = all); speeds up CPU runs")
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data_dir, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train, val = load_split(data_dir / "train.npz"), load_split(data_dir / "val.npz")
    summary = json.loads((data_dir / "summary.json").read_text())
    if args.max_train and args.max_train < len(train["move"]):  # random subset (for CPU / quick runs)
        keep = np.sort(rng.choice(len(train["move"]), size=args.max_train, replace=False))
        train = {k: v[keep] for k, v in train.items()}
    if args.max_val and args.max_val < len(val["move"]):
        val = {k: v[: args.max_val] for k, v in val.items()}
    n = len(train["move"])
    print(f"train {n} positions | val {len(val['move'])} positions")

    device, kind = get_device(args.device)
    print(f"device: {kind} ({device})")
    model = load_base(args.base, args.base_checkpoint, args.models_dir)
    print(f"loaded Maia-2 '{args.base}' ({n_params(model) / 1e6:.1f}M params)")
    frozen = set_freeze(model, args.freeze)
    model.to(device)

    # ---- baseline (no fine-tuning) ---------------------------------------------
    amp = not args.no_amp
    base_val = evaluate_model(model, val, device, kind, args.elo_shift, args.batch_size, amp)
    print(f"[base ] val top1 {base_val['top1']:.3f}  top3 {base_val['top3']:.3f}  ppl {base_val['perplexity']:.2f}")

    # ---- optimiser ------------------------------------------------------------
    head, trunk = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (head if name.startswith(HEAD_PREFIXES) else trunk).append(p)
    groups = []
    if trunk:
        groups.append({"params": trunk, "lr": args.lr})
    groups.append({"params": head, "lr": args.lr * args.head_lr_mult})
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]

    bs = min(args.batch_size, n)
    steps_per_epoch = n // bs
    total = steps_per_epoch * args.epochs
    warm = max(1, int(0.05 * total))
    ctx, scaler = autocast_ctx(kind, amp)

    def lr_scale(step):
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, total - warm)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))

    best = {"loss": base_val["nll"], "epoch": 0}
    best_state, history, bad, step = None, [{"epoch": 0, **base_val}], 0, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for m in frozen:  # keep frozen BatchNorm/dropout in eval mode
            m.eval()
        perm = rng.permutation(n)
        run_loss, run_acc, seen = 0.0, 0.0, 0
        for i in range(steps_per_epoch):
            idx = perm[i * bs:(i + 1) * bs]
            b = to_batch(train, idx, device, args.elo_shift)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_scale(step)
            with ctx:
                logits, _, v_pred = model(b["boards"], b["elo_self"], b["elo_oppo"])
            lg = logits.float().masked_fill(~legal_mask(b["legal"]), -1e9)
            loss_move = F.cross_entropy(lg, b["move"], label_smoothing=args.label_smoothing)
            loss = loss_move + args.value_coef * F.mse_loss(v_pred.float(), b["value"])
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sync(kind)
            step += 1
            if i % 25 == 0 or i == steps_per_epoch - 1:
                run_loss += float(loss_move.detach().cpu()) * len(idx)
                run_acc += float((lg.argmax(1) == b["move"]).float().mean().detach().cpu()) * len(idx)
                seen += len(idx)
                el = time.time() - t0
                print(f"  ep {epoch} step {i + 1:4d}/{steps_per_epoch}  loss {run_loss / seen:.3f}  "
                      f"acc {run_acc / seen:.3f}  ({el:.0f}s)", end="\r")
        va = evaluate_model(model, val, device, kind, args.elo_shift, args.batch_size, amp)
        history.append({"epoch": epoch, "train_loss": run_loss / max(seen, 1), **va})
        flag = ""
        if va["nll"] < best["loss"] - 1e-4:
            best = {"loss": va["nll"], "epoch": epoch}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad, flag = 0, "  * best"
        else:
            bad += 1
        print(f"[ep {epoch}] train loss {run_loss / max(seen, 1):.3f} | val top1 {va['top1']:.3f} top3 {va['top3']:.3f} "
              f"ppl {va['perplexity']:.2f}{flag}" + " " * 10)
        if bad >= args.patience:
            print(f"early stop (no val improvement for {args.patience} epochs)")
            break

    if best_state is None:  # never beat the base model on val -> keep the last weights anyway
        print("warning: fine-tuning did not improve validation loss; saving final weights")
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    final_val = evaluate_model(model, val, device, kind, args.elo_shift, args.batch_size, amp)

    meta = {
        "username": summary["username"],
        "base": args.base,
        "elo_shift": args.elo_shift,
        "profiles": summary["profiles"],
        "time_classes": summary["time_classes"],
        "train_positions": n,
        "params": n_params(model),
        "best_epoch": best["epoch"],
        "val_base": base_val,
        "val_finetuned": final_val,
        "train_seconds": round(time.time() - t0, 1),
        "device": kind,
        "args": vars(args),
    }
    torch.save({"model_state_dict": best_state, "meta": meta}, out / "best.pt")
    (out / "train_log.json").write_text(json.dumps({"meta": meta, "history": history}, indent=2))
    print(f"\nsaved {out / 'best.pt'}  (best epoch {best['epoch']}, {meta['train_seconds']}s on {kind})")
    print(f"val top-1: base {base_val['top1']:.3f} -> fine-tuned {final_val['top1']:.3f}   "
          f"perplexity {base_val['perplexity']:.2f} -> {final_val['perplexity']:.2f}")


if __name__ == "__main__":
    main()

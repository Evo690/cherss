#!/usr/bin/env python3
"""Step 5 - export the fine-tuned network to ONNX for the browser (GitHub Pages).

Produces (default: public/model/)
  model.onnx   policy + value network, int8-quantised matmuls (~40 MB instead of ~90 MB)
  meta.json    move vocabulary, Elo mapping, player ratings, training metrics and a
               self-test (FEN -> expected top moves) that the web UI re-checks on load

  python scripts/export_onnx.py --checkpoint checkpoints/best.pt --out public/model

Use --base blitz (no --checkpoint) to export the stock Maia-2 for comparison.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from common import ALL_MOVES, N_ELO_CATEGORIES, elo_to_category, encode_position, mirror_move, N_MOVES
from common import load_split
from model_utils import load_base, load_finetuned, n_params


class Wrapper(nn.Module):
    """(boards, elo_self, elo_oppo) -> (move logits, value)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, boards, elo_self, elo_oppo):
        logits, _, value = self.m(boards, elo_self, elo_oppo)
        return logits, value


INPUTS = ["boards", "elo_self", "elo_oppo"]
OUTPUTS = ["policy", "value"]


def export(wrapper: nn.Module, path: Path, opset: int) -> None:
    ex = (torch.zeros(2, 18, 8, 8), torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long))
    try:  # TorchScript exporter: most battle-tested for onnxruntime-web
        torch.onnx.export(wrapper, ex, str(path), input_names=INPUTS, output_names=OUTPUTS, opset_version=opset,
                          dynamic_axes={n: {0: "batch"} for n in INPUTS + OUTPUTS}, dynamo=False)
    except Exception as e:
        print("legacy exporter failed (", type(e).__name__, "), trying the dynamo exporter")
        b = torch.export.Dim("batch", min=1, max=1024)
        torch.onnx.export(wrapper, ex, str(path), input_names=INPUTS, output_names=OUTPUTS, opset_version=max(opset, 18),
                          dynamo=True, dynamic_shapes=({0: b}, {0: b}, {0: b}))


def torch_predict(model, fen: str, cat_self: int, cat_oppo: int):
    planes, legal, flipped = encode_position(fen)
    with torch.no_grad():
        logits, _, value = model(torch.from_numpy(planes[None]).float(), torch.tensor([cat_self]), torch.tensor([cat_oppo]))
    lg = logits[0].float()
    mask = torch.full((N_MOVES,), float("-inf"))
    mask[legal] = 0
    p = torch.softmax(lg + mask, 0).numpy()
    return p, float(value[0]), flipped


def ort_predict(sess, fen: str, cat_self: int, cat_oppo: int):
    planes, legal, flipped = encode_position(fen)
    pol, val = sess.run(None, {"boards": planes[None].astype(np.float32),
                               "elo_self": np.array([cat_self], dtype=np.int64),
                               "elo_oppo": np.array([cat_oppo], dtype=np.int64)})
    lg = np.full(N_MOVES, -np.inf, dtype=np.float32)
    lg[legal] = pol[0][legal]
    e = np.exp(lg - lg.max())
    return e / e.sum(), float(val[0]), flipped


def top_moves(p: np.ndarray, flipped: bool, k: int = 5):
    order = np.argsort(-p)[:k]
    return [[mirror_move(ALL_MOVES[i]) if flipped else ALL_MOVES[i], round(float(p[i]), 5)] for i in order]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--base", default=None, help="export the stock pretrained model instead (blitz|rapid)")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--out", default="public/model")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-quantize", action="store_true")
    ap.add_argument("--selftests", type=int, default=12)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((Path(args.data) / "summary.json").read_text())
    if args.base:
        model, meta = load_base(args.base, None, args.models_dir), {"base": args.base, "elo_shift": 250, "profiles": summary["profiles"]}
        training = {"finetuned": False}
    else:
        model, ck = load_finetuned(args.checkpoint)
        meta = ck["meta"]
        training = {"finetuned": True, "trainPositions": meta["train_positions"], "bestEpoch": meta["best_epoch"],
                    "device": meta["device"], "trainSeconds": meta["train_seconds"],
                    "valBase": meta["val_base"], "valFinetuned": meta["val_finetuned"]}
    model.eval().cpu()
    shift = meta["elo_shift"]

    fp32 = out / "model_fp32.onnx"
    export(Wrapper(model).eval(), fp32, args.opset)
    final = out / "model.onnx"
    quantized = False
    if not args.no_quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32), str(final), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
        quantized = True
    else:
        shutil.copy(fp32, final)

    # ---- self-test: PyTorch vs ONNX Runtime ---------------------------------------
    import onnxruntime as ort

    held = load_split(Path(args.data) / "heldout.npz")
    rng = np.random.default_rng(0)
    pick = rng.choice(len(held["move"]), size=min(args.selftests, len(held["move"])), replace=False)
    cases = [("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, 0)]
    for i in pick:
        cases.append((str(held["fen"][i]), elo_to_category(int(held["elo_self"][i]) + shift), elo_to_category(int(held["elo_oppo"][i]) + shift)))

    sess32 = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    sessq = ort.InferenceSession(str(final), providers=["CPUExecutionProvider"])
    agree32 = agreeq = 0
    selftest = []
    for fen, cs, co in cases:
        pt, v_pt, flipped = torch_predict(model, fen, cs, co)
        p32, _, _ = ort_predict(sess32, fen, cs, co)
        pq, v_q, _ = ort_predict(sessq, fen, cs, co)
        agree32 += int(pt.argmax() == p32.argmax())
        agreeq += int(pt.argmax() == pq.argmax())
        selftest.append({"fen": fen, "catSelf": cs, "catOppo": co, "top": top_moves(pq, flipped), "value": round(v_q, 4)})
    n = len(cases)
    print(f"self-test top-1 agreement vs PyTorch: fp32 ONNX {agree32}/{n} | shipped model {agreeq}/{n}")
    if agreeq < 0.8 * n and quantized:
        print("quantised model drifted too much -> shipping the fp32 model instead")
        shutil.copy(fp32, final)
        quantized = False
        selftest = []
        for fen, cs, co in cases:
            p32, v32, flipped = ort_predict(sess32, fen, cs, co)
            selftest.append({"fen": fen, "catSelf": cs, "catOppo": co, "top": top_moves(p32, flipped), "value": round(v32, 4)})
    fp32.unlink()

    # ---- meta.json -------------------------------------------------------------------
    profiles = meta["profiles"]
    default_profile = max(profiles, key=lambda c: profiles[c]["positions"])
    meta_out = {
        "version": 1,
        "username": summary["username"],
        "baseModel": f"Maia-2 ({meta['base']})",
        "eloShift": shift,
        "eloBuckets": {"start": 1100, "end": 2000, "step": 100, "count": N_ELO_CATEGORIES},
        "profiles": profiles,
        "defaultProfile": default_profile,
        "moves": ALL_MOVES,
        "quantized": quantized,
        "params": n_params(model),
        "sizeBytes": final.stat().st_size,
        "exportedAt": datetime.now(timezone.utc).isoformat(),
        "training": training,
        "selftest": selftest,
    }
    (out / "meta.json").write_text(json.dumps(meta_out))
    print(f"wrote {final} ({final.stat().st_size / 1e6:.1f} MB) and {out / 'meta.json'}")


if __name__ == "__main__":
    main()

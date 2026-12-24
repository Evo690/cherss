# Using the trained clone model

After training (see [Train it yourself](../README.md#train-it-yourself) in the
README, or the one-click notebook `notebooks/colab_full_maia_speed.ipynb`), you
get a **fine-tuned Maia-2 network that plays like one specific chess.com
player**. This page explains every way to use those artifacts.

## What training produces

The Colab artifact zip (`clone_artifacts.zip`) contains:

| File | What it is |
|---|---|
| `best.pt` | PyTorch clone — `{"model_state_dict": ..., "meta": {...}}` (~90 MB) |
| `public/model/model.onnx` | The same clone exported to ONNX for browsers/any ONNX runtime (int8 ≈ 39 MB, or fp32 ≈ 90 MB with `--no-quantize`) |
| `public/model/meta.json` | Model card: player, move vocabulary (1,880 UCI moves), Elo buckets/shift, per-category profiles, and self-test positions |
| `benchmark.md` / `benchmark.json` | Small end-of-training report (held-out move prediction vs stock Maia-2, optional Stockfish strength check) |
| `train_log.json` | Full training log and validation history |
| `data/summary.json`, `data/heldout.pgn` | Dataset summary and the held-out games used for benchmarking |

> Note: a fresh clone of this repo may contain only `public/model/meta.json`
> (the ~39 MB `model.onnx` is produced by training/export and added by you).

## 1. Use it on this website (easiest)

1. Unzip `clone_artifacts.zip` into the repo root — it writes
   `public/model/model.onnx` and `public/model/meta.json`.
2. Commit and push:
   ```bash
   git add public/model && git commit -m "trained clone model" && git push
   ```
   The GitHub Pages workflow rebuilds the site with the new bot.
3. Just to *try* a model without committing it: open the site, and in the
   banner at the top choose your local `model.onnx` + `meta.json` files
   ("load them from disk"). The **Play** tab then plays as the clone and the
   **Evaluate** tab can score it on unseen games — all in your browser.

## 2. Check how fast your PC runs it (single HTML file)

[`model-speed-check.html`](../model-speed-check.html) — in the **top directory
of the repo** — is one self-contained page: download/open that single file
(or serve the repo root over http). To also publish it on the website, copy
it into `public/` (Vite then serves it at `model-speed-check.html`).

1. Open it, choose **"Your files"**, and pick your trained `model.onnx`
   (and its `meta.json`, recommended — it carries the move vocabulary,
   player profiles and self-test cases).
2. Pick a profile (bullet/blitz/rapid) and opponent rating.
3. **Load model**, then **Run speed test**. It reports:
   - load/compile time, model size, quantized or not, WASM threads,
     CPU cores, cross-origin isolation (needed for multi-threaded WASM),
   - **batch 1** latency — what playing one move at a time costs,
   - **batch 8 / 32** throughput — positions/second when analysing many
     positions at once,
   - FEN encoding speed, and a self-test (the browser top move must match
     the PyTorch top move stored in `meta.json`).

Rule of thumb: batch-1 under ~20 ms feels instant in a game; even 100–200 ms
is fine for move-by-move play. Throughput matters for the Evaluate tab.

It needs internet the first time only to fetch the ONNX Runtime Web library
from a CDN (pinned to the same version the main site uses); your model file
itself never leaves your machine.

## 3. Read a board and list its moves (Tampermonkey, no auto-move)

[`tampermonkey/maia-clone-assistant.user.js`](../tampermonkey/maia-clone-assistant.user.js)
loads the ONNX clone in your browser on localhost/file pages and the
Chess.com **analysis** board, reads the current position (panel demo board,
pasted FEN, or a best-effort page read), and **spits out the clone's top 5
moves** with probabilities. It never plays or clicks a move for you and
does not run on live-game pages. See [docs/TAMPERMONKEY.md](TAMPERMONKEY.md)
for install steps and limits.

## 4. Use it in Python (PyTorch, `best.pt`)

With this repo checked out (`pip install maia2 --no-deps --ignore-requires-python`,
plus `requirements.txt`):

```python
import sys; sys.path.insert(0, "scripts")
import torch
from common import encode_position, mirror_move, ALL_MOVES
from model_utils import load_finetuned, get_device

device, _ = get_device("auto")            # cuda if available, else cpu
model, ck = load_finetuned("best.pt")     # ck["meta"]: player, elo_shift, profiles...
model.to(device).eval()
shift = ck["meta"]["elo_shift"]

def elo_category(elo):                    # rating -> Maia bucket 0..10
    e = elo + shift                       # chess.com -> approx. Lichess scale
    return 0 if e < 1100 else 10 if e >= 2000 else 1 + (e - 1100) // 100

fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
planes, legal, flipped = encode_position(fen)   # side-to-move view, like Maia-2
with torch.no_grad():
    logits, _, value = model(torch.from_numpy(planes[None]).float().to(device),
                             torch.tensor([elo_category(1000)], device=device),
                             torch.tensor([elo_category(1000)], device=device))
probs = torch.softmax(logits[0, legal] / 1.0, dim=0).cpu().numpy()  # T=1: faithful clone
order = probs.argsort()[::-1][:5]
print([(mirror_move(ALL_MOVES[legal[i]]) if flipped else ALL_MOVES[legal[i]], round(float(probs[i]), 3))
       for i in order])
print("win prob (side to move):", float(min(1, max(0, value[0] / 2 + 0.5))))
```

Key points, also true for the ONNX model below:

- **Temperature:** sample at **T = 1.0** for a faithful clone (same strength
  and mistake rate as the player). Always taking the top move (T = 0) makes
  the bot noticeably *stronger* than the person; T > 1 makes it weaker.
- **Ratings are inputs, not just labels:** feed the player's chess.com rating
  as `elo_self` and the opponent's as `elo_oppo` (with the `+elo_shift` from
  `meta.json` applied before bucketing). `meta["profiles"]` lists the player's
  rating per category (bullet/blitz/rapid); `meta["defaultProfile"]` is the
  category with the most training data.
- **Orientation:** the model always sees the board from the side to move.
  Black-to-move positions are mirrored before encoding and move indices are
  mirrored back afterwards (`mirror_move`) — see `scripts/common.py`.

Without this repo, `colab_fast_train.py` exposes the same helpers
(`ensure_vocab()`, `build_maia2()`, `encode_position()`) and can rebuild the
network to load `best.pt`'s `model_state_dict` into.

## 5. Use it anywhere ONNX runs (C++, Rust, JS, mobile…)

The exported `model.onnx` is a plain ONNX graph — no PyTorch needed.

**Inputs**

| Name | Shape | Meaning |
|---|---|---|
| `boards` | `float32 [B, 18, 8, 8]` | 18 planes from the side to move's point of view (Black positions mirrored): 12 piece planes (own P,N,B,R,Q,K then opponent's), side-to-move, 4 castling rights, en-passant square. See `scripts/common.py::board_to_planes` / `src/lib/maia.ts::encode` — they must match bit-for-bit. |
| `elo_self` | `int64 [B]` | **Bucket index 0–10**, not a raw rating: `<1100 → 0`, `1100–1199 → 1`, …, `≥2000 → 10`, computed after adding `meta.eloShift`. |
| `elo_oppo` | `int64 [B]` | Same, for the opponent. |

**Outputs**

| Name | Shape | Meaning |
|---|---|---|
| `policy` | `float32 [B, 1880]` | Move logits over `meta.moves` (Maia-2's fixed UCI vocabulary). Mask to legal moves, softmax (÷ temperature), then sample/argmax. Mirror indices back if you mirrored a Black position. |
| `value` | `float32 [B]` | Expected result for the side to move, roughly in `[−1, 1]`; win probability ≈ `clip(value/2 + 0.5, 0, 1)`. |

`meta.json` is the contract: `moves` (vocabulary order), `eloShift`,
`eloBuckets` (`start/end/step/count`), `profiles`, `quantized`, and
`selftest` (FEN → expected top moves, used by the website and the speed
checker to prove the browser stack reproduces PyTorch).

Minimal session pseudocode (any ONNX runtime):

```
session = onnxruntime.InferenceSession("model.onnx")
planes, legal_idx, flipped = encode(fen)            # your port of common.py
policy, value = session.run(null,
    {boards: planes[1,18,8,8], elo_self: [cat(my_rating)], elo_oppo: [cat(opp_rating)]})
probs = softmax(policy[0][legal_idx] / T)           # mask illegal moves first!
move = sample(probs);  uci = meta.moves[legal_idx[move]]
if flipped: uci = mirror(uci)
```

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Top moves are nonsense/illegal | Forgot to mask non-legal moves, or forgot to un-mirror Black positions |
| Plays like a much weaker/stronger player | Wrong Elo buckets: you passed raw ratings instead of bucket indices, or skipped `eloShift` |
| Browser says model file missing | Fresh repo ships `meta.json` only — train/export (or pick your local `model.onnx` in the UI / speed checker) |
| Speed checker can't load ONNX Runtime | It fetches ORT Web from a CDN on first load (needs internet once), or your browser blocked WASM — try a current Chrome/Edge/Firefox/Safari |
| Only 1 WASM thread | Multi-threading needs cross-origin isolation (COOP/COEP headers); GitHub Pages doesn't send them, so the site runs single-threaded — serving the repo yourself with those headers unlocks more threads |
| Self-test disagrees after quantizing | The exporter already guards against this (it falls back to fp32 if int8 drifts); if you quantize yourself, compare against `meta.selftest` |

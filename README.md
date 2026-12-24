# Player Clone Chess Bot

A chess bot that **plays like one specific chess.com player, at that player's level**, plus a GitHub-Pages web app to play against it and evaluate it.

* **Player:** [`uchihamadara_169`](https://www.chess.com/member/uchihamadara_169) (a bullet player, ~980 chess.com rating, 3,000+ public games)
* **Base bot (not trained from scratch):** [Maia-2](https://github.com/CSSLab/maia2) (CSSLab, NeurIPS 2024), a 23M-parameter network that predicts *which move a human of a given rating plays*. We **fine-tune** it on the player's own moves.
* **Referee:** Stockfish judges move quality, to check that the clone also makes mistakes at the player's rate.
* **Runs in the browser:** the fine-tuned net is exported to ONNX (int8, 39 MB) and runs with onnxruntime-web. There is no server.

## Why Maia and not Stockfish?

| | Stockfish | Maia-2 |
|---|---|---|
| Goal | best move | **most human move for a given rating** |
| Weakened to ~1000 | plays perfectly, then makes random blunders | plays like a 1000 plays |
| Can learn one person's habits | no | **yes: it's a trainable network** |
| Size in browser | 1.8 MB (lite) | 39 MB |

So Maia-2 is the model we adapt, and Stockfish is used for **evaluation** (centipawn loss / blunder rate) and as an alternative opponent in the UI.

## Results (real run, 25 held-out games the model never saw)

Newest 25 games were removed *before* training (chronological split, split by game, never by position).

| Held-out move prediction (809 moves) | Stock Maia-2 | **Fine-tuned clone** |
|---|---|---|
| Top-1: real move = bot's #1 pick | 44.7 % | **51.3 %** |
| Top-3 | 70.0 % | **77.9 %** |
| Top-5 | 78.4 % | **85.4 %** |
| Perplexity (lower is better) | 6.40 | **4.68** |
| Opening moves, top-1 (250 moves) | 37.6 % | **56.0 %** (learned their repertoire) |

Same strength? Stockfish (depth 9) scores 250 held-out positions: the move the real player played vs. a move *sampled* from each bot (T = 1):

| | avg centipawn loss | inaccuracies | mistakes | blunders (≥200 cp) |
|---|---|---|---|---|
| **Real player** | 88.6 | 13.2 % | 16.4 % | 10.4 % |
| **Clone (sampled)** | **83.2** | 14.4 % | 12.8 % | 12.0 % |
| Stock Maia-2 (sampled) | 68.1 | 14.4 % | 11.6 % | 10.0 % |
| Clone (always top guess) | 48.0 | 15.2 % | 11.2 % | 4.8 % |

Take-aways: the clone's error profile is close to the player's, and closer than stock Maia-2. Always playing the top guess (temperature 0) makes the bot **much stronger than the person**. Keep temperature at ~1.0 for a faithful clone.

### Honest caveats
* **The model checked into this repo is a quick demo trained on a 2-core CPU in 17 min:** 30k of the 83.5k training moves, the CNN trunk frozen, 2 epochs. The Colab notebook trains on all the data, all weights, on a free GPU in minutes, and should do better. Re-export and commit `public/model/` to replace it.
* The strength test uses only 250 positions at one depth, so its error bars are wide (a few ACPL points). Treat it as "same ballpark", not an exact Elo.
* 99 % of the data is bullet. The `blitz` and `rapid` profiles have only about 20 games each, so they fall back to generic Maia-2 behaviour. The UI warns about this.
* The clone imitates *moves*, not *clock handling*. A real bullet player flags and premoves, and the bot doesn't.
* chess.com ratings are lower than the Lichess ratings Maia-2 was pretrained on, so ratings are shifted by `+250` (`--elo-shift`) before bucketing. This is a rough guess and tunable.

## Repository layout

```
scripts/                       Python pipeline (runs anywhere; auto-uses GPU / TPU / CPU)
  download_games.py            1  chess.com public API -> data/raw/games.jsonl
  prepare_dataset.py           2  filter, split by game (held-out = newest), encode positions
  finetune.py                  3  fine-tune Maia-2 (cuda | xla/TPU | mps | cpu)
  evaluate.py                  4  held-out accuracy + Stockfish strength check -> public/data/eval_report.json
  export_onnx.py               5  ONNX + int8 quantisation + self-test -> public/model/
  common.py / model_utils.py   NumPy port of Maia-2's encoding, device helpers
  test_encoding.py             asserts our encoder == official maia2 (3,388 positions)
colab_fast_train.py            NEW fast standalone Colab trainer (one file: download -> train -> benchmark -> ONNX)
notebooks/colab_full_maia_speed.ipynb  SIMPLEST: standalone full notebook — set username/games/category, Run All (full Maia, fastfull)
notebooks/colab_fast_clone.ipynb  launcher notebook for colab_fast_train.py (form with all adjustables)
notebooks/train_colab.ipynb    one-click Colab workflow for all of the above (multi-step pipeline, TPU)
src/                           React + Tailwind web app (Play / Evaluate / Train tabs)
public/model/                  model.onnx + meta.json   (produced by export_onnx.py)
model-speed-check.html         single-file page (repo top directory): choose a model.onnx and benchmark how fast your PC runs it in the browser
docs/MODEL_USAGE.md            how to use the trained model (website / Python / any ONNX runtime)
tampermonkey/maia-clone-assistant.user.js  Tampermonkey panel: load the model, read a board/FEN, list the clone's top moves (no auto-move)
docs/TAMPERMONKEY.md           install + use for the Tampermonkey board reader
public/data/                   heldout.json (games for the Evaluate tab), eval_report.json
public/ort, public/engine      onnxruntime-web wasm and Stockfish 19 lite wasm
tests/                         encoder parity + end-to-end model self-test + test_colab_fast_train.py
.github/workflows/deploy.yml   builds and publishes to GitHub Pages
```

## Train it yourself

### Option A (fastest): one-file Colab trainer — `colab_fast_train.py`
A single standalone script (no repo scripts needed): give it a chess.com username and it
streams that player's newest games, fine-tunes Maia-2 on their moves, benchmarks the clone
on held-out games, and exports a browser-ready ONNX model + artifact zip.

**Easiest of all:** open `notebooks/colab_full_maia_speed.ipynb` in Colab (Runtime → **T4 GPU**),
set just USERNAME / MAX_GAMES / CATEGORY / COLOR, and Run All. It's a complete standalone
notebook (trainer code embedded, generated by `scripts/generate_full_notebook.py`) running the
`fastfull` recipe: **full-fledged Maia-2 with every weight training (`--freeze none`, nothing
weakened/frozen)**, 3 epochs + early stopping, `torch.compile`, newest-first limited download.

1. Open `notebooks/colab_fast_clone.ipynb` in Colab (Runtime → **T4 GPU**), set the form
   (username, how many games, category, colour, preset), Run All — or upload/paste just
   `colab_fast_train.py` into a Colab cell and run it as a CLI (below).
2. It prints a small benchmark at the end (held-out top-1/3/5 vs stock Maia-2, by phase/colour,
   inference speed, optional Stockfish strength check) and writes
   `output/<user>_clone/{best.pt, public_model/{model.onnx,meta.json}, benchmark.{json,md}, clone_artifacts.zip}`.
3. For this website, unzip the artifacts zip into the repo root (fills `public/model/`), commit, push.
   Mid-run Colab disconnect? Re-run with `--resume` (a checkpoint is saved every epoch).

```bash
python colab_fast_train.py --username uchihamadara_169 \
    --max-games 500 --time-classes bullet --preset balanced   # --help lists every adjustable
python colab_fast_train.py --username <name> --max-games 0 --time-classes blitz --color white --preset full
python colab_fast_train.py --selftest        # encoding/filter/split checks, no network or weights
```
Useful knobs: `--max-games` (newest matching games, 0=all), `--time-classes bullet|blitz|rapid|daily`,
`--color both|white|black`, `--game-selection newest|oldest|random`, `--rated-only`,
`--holdout-games`, `--min-clock`, `--skip-first-plies`, `--max-ply`, `--since/--until`,
`--preset fastfull|quick|balanced|full` (fastfull = full weights, fastest full training), `--epochs/--lr/--freeze/--batch-size 0(auto)`, `--elo-shift`,
`--export-onnx/--no-quantize`, `--bench-stockfish on|off`, `--save-to-drive`, `--download-zip`.
Speed comes from newest-first streaming (stops downloading at the game limit), cheap JSON
filters before PGN parsing, GPU-resident tensors, and auto batch size / AMP from your GPU.

### Option B: Google Colab multi-step pipeline (TPU / fine-grained control)
1. Push this repo to GitHub.
2. Open `notebooks/train_colab.ipynb` in Colab (the **Train** tab of the site has the button).
3. Runtime → **T4 GPU** (or TPU; CPU also works with a lighter recipe, auto-selected). Run all cells.
4. Unzip the downloaded `player_clone_artifacts.zip` into the repo root, then `git add public && git commit && git push`.

### Option C: locally (multi-step pipeline)
```bash
pip install -r requirements.txt && pip install maia2 --no-deps --ignore-requires-python
python scripts/download_games.py   --user uchihamadara_169
python scripts/prepare_dataset.py  --user uchihamadara_169 --holdout-games 25
python scripts/test_encoding.py                      # optional sanity check
python scripts/finetune.py --base blitz --epochs 4   # GPU/TPU. On CPU add: --freeze trunk --max-train 30000
python scripts/evaluate.py --stockfish /usr/games/stockfish
python scripts/export_onnx.py
```
Other player? Change `--user`. Different data? Tune `--time-classes`, `--holdout-games`, `--min-clock`, `--skip-first-plies`.

Fine-tuning knobs: `--freeze none|trunk|heads` (less overfitting on small data), `--lr`, `--head-lr-mult`, `--value-coef`, `--label-smoothing`. If the Google-Drive download of Maia-2 weights is rate-limited, pass `--base-checkpoint path/to/blitz_model.pt`.

## Use the trained model
See **[docs/MODEL_USAGE.md](docs/MODEL_USAGE.md)** for all paths: dropping `model.onnx`+`meta.json` into
`public/model/` for this site (or loading them from disk in the UI), loading `best.pt` in Python,
and calling the ONNX graph from any runtime (inputs/outputs, Elo buckets, temperature sampling).
The Tampermonkey script in `tampermonkey/` (see [docs/TAMPERMONKEY.md](docs/TAMPERMONKEY.md))
loads the model on localhost/analysis pages, reads a board position, and lists the clone's top
moves — read-only, it never plays a move for you. To check how fast a given PC/browser runs a clone **before** deploying it, open
**`model-speed-check.html`** (top directory of this repo — download/open the single file; copy it into
`public/` if you also want it deployed on the website), choose your
`model.onnx`, and run the speed test — batch-1 latency, batch-8/32 throughput, WASM threads, self-test.

## Publish the web app
1. Push to GitHub. Settings → Pages → Source: **GitHub Actions**.
2. The workflow runs the encoder parity test, `npm run build -- --base=./`, and deploys `dist/`.
3. Local dev: `npm install && npm run dev`. Tests: `python scripts/test_encoding.py && npx tsx tests/encoder_parity.ts && npx tsx tests/model_selftest.ts`.

`model.onnx` is ≈39 MB (int8), under GitHub's 100 MB file limit. An fp32 export (`--no-quantize`, ≈90 MB) needs Git LFS, or you can load the files from disk using the banner shown when no model is bundled.

## How the web app evaluates the bot
* **Evaluate → Run on unseen games** runs the net *in your browser* over every position of the held-out games and reports top-1/3/5 match, perplexity, per-phase accuracy and a per-move colour map (green = bot's #1 pick, amber = top 3, red = surprised the bot).
* **Offline report** shows the base-vs-fine-tuned table and the Stockfish strength comparison from `evaluate.py`.
* **You vs the bot**: every game you play is recorded locally. The app estimates the bot's performance rating from your results (Elo formula), and can review a game with Stockfish (average centipawn loss, blunders).
* On load the app re-checks itself: positions exported with their PyTorch predictions (`meta.json → selftest`) must give the same top move in the browser (the "self-test 13/13" badge).

## Upgrades worth trying
* [Maia-3](https://github.com/CSSLab/maia3) (Chessformer) is the newer base model, and [Maia4All](https://github.com/CSSLab/maia4all) adapts Maia-2 to individuals from very few games, which is useful for players with little data.
* Mix the personal model with stock Maia-2 probabilities (`(1-α)·p_clone + α·p_base`) to regularise low-data profiles.

## Credits & notes
Maia-2 © CSSLab (MIT) · Stockfish.js © Chess.com / nmrugg (GPLv3) · onnxruntime-web · chess.js · react-chessboard. Only **public** games from the official chess.com API are used. Please don't use a clone to impersonate the player or to cheat on a rated platform.

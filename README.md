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
scripts/                       Python pipelines
  maia2_clone.py               new standalone fast player-clone train/benchmark/infer pipeline
  build_clone_notebook.py     embeds that pipeline into the self-contained Colab notebook
  download_games.py            1  chess.com public API -> data/raw/games.jsonl
  prepare_dataset.py           2  filter, split by game (held-out = newest), encode positions
  finetune.py                  3  fine-tune Maia-2 (cuda | xla/TPU | mps | cpu)
  evaluate.py                  4  held-out accuracy + Stockfish strength check -> public/data/eval_report.json
  export_onnx.py               5  ONNX + int8 quantisation + self-test -> public/model/
  common.py / model_utils.py   NumPy port of Maia-2's encoding, device helpers
  test_encoding.py             asserts our encoder == official maia2 (3,388 positions)
notebooks/maia2_player_clone_colab.ipynb  new self-contained fast Colab workflow
notebooks/train_colab.ipynb    legacy one-click Colab workflow for the original pipeline
src/                           React + Tailwind web app (Play / Evaluate / Train tabs)
public/model/                  model.onnx + meta.json   (produced by export_onnx.py)
public/data/                   heldout.json (games for the Evaluate tab), eval_report.json
public/ort, public/engine      onnxruntime-web wasm and Stockfish 19 lite wasm
tests/                         encoder parity, model self-test, and clone-pipeline unit tests
.github/workflows/deploy.yml   builds and publishes to GitHub Pages
```

## Fast, self-contained Google Colab clone (new)

[**Open the new Maia-2 player-clone notebook in Colab**](https://colab.research.google.com/github/Evo690/cherss/blob/main/notebooks/maia2_player_clone_colab.ipynb)

This notebook is self-contained: it needs **no repository URL, upload, or placeholder username**. Choose a T4 GPU, enter a chess.com username, adjust the game limit and categories, and run all cells.

Adjustable settings include:

- newest game limit and optional per-category cap;
- bullet / blitz / rapid / daily selection, rated/casual games, date range, player colour, and minimum opponent rating;
- held-out and validation split sizes, clock and opening filters, and maximum training positions;
- epochs, batch size, gradient accumulation, learning rate, frozen layers, precision, and Maia-2 base model;
- optional Stockfish move-quality check and portable ONNX/int8 export.

The pipeline downloads only the monthly archives it needs, stops at the configured game limit, and pre-encodes the target player's moves once instead of re-encoding every epoch. It splits by whole game, keeps the newest games untouched, compares stock Maia-2 with the fine-tuned model on the same unseen positions, and writes `benchmark.md` / `benchmark.json` with top-1/3/5 accuracy, perplexity, phase breakdowns, and whole-game bootstrap intervals.

The downloaded ZIP contains `player_clone.pt`, the benchmark and model card, held-out PGNs, training history, exact configuration, standalone prediction/benchmark code, and (by default) `web_model/model.onnx` + `meta.json` compatible with this repository's browser app. The notebook also shows an example move prediction and can save artifacts to Google Drive.

To run the same standalone pipeline locally, install `requirements.txt` and `pip install maia2==0.11.0 --no-deps --ignore-requires-python`. Edit `notebooks/maia2_clone_config.example.json` (or save the configuration cell from Colab) and run:

```bash
python scripts/maia2_clone.py all --config notebooks/maia2_clone_config.example.json
python scripts/maia2_clone.py predict --checkpoint player_clone.pt --fen start --time-class blitz --opponent-elo 1200
python scripts/maia2_clone.py benchmark --checkpoint player_clone.pt --heldout heldout_positions.npz
```

Rebuild the self-contained notebook after changing the pipeline with `python scripts/build_clone_notebook.py`. The older `notebooks/train_colab.ipynb` and scripts below remain available for the original web-app workflow.

## Train it yourself

### Legacy pipeline: Google Colab
1. Push this repo to GitHub.
2. Open `notebooks/train_colab.ipynb` in Colab (the **Train** tab of the site has the button).
3. Runtime → **T4 GPU** (or TPU; CPU also works with a lighter recipe, auto-selected). Run all cells.
4. Unzip the downloaded `player_clone_artifacts.zip` into the repo root, then `git add public && git commit && git push`.

### Option B: locally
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

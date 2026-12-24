# Tampermonkey move suggester (read-only, no auto-move)

[`tampermonkey/maia-clone-assistant.user.js`](../tampermonkey/maia-clone-assistant.user.js)
loads your trained Maia-2 clone model in the browser, **reads the current
board position**, and **spits out the clone's top 5 moves** (with SAN and
probabilities). That's all it does:

- It **never plays, clicks, or applies a move for you** — no auto-move, no
  auto-reply. You read the suggestions and make the move yourself.
- It only runs on **localhost / `file://` pages and the Chess.com
  *analysis* board**. It deliberately does not run on live-game pages
  (`/live/…`, `/play/…`), and an in-script guard enforces that even if the
  `@match` lines are widened by hand. Don't use engine suggestions during
  rated/bot games — that's against Chess.com's fair-play rules and can get
  an account banned. Use it in analysis, in post-game review, or on the
  built-in demo board.

## Install

1. Install the free **Tampermonkey** browser extension
   (Chrome/Edge/Firefox/Safari store listings).
2. Open [`maia-clone-assistant.user.js`](../tampermonkey/maia-clone-assistant.user.js)
   from this repo in your browser — Tampermonkey should offer to install it
   (or: Tampermonkey dashboard → *Create a new script* → paste the file → Save).
3. Serve this repo locally so the panel has a page to run on, e.g.:
   ```bash
   python3 -m http.server 8000        # from the repo root
   ```
   then open <http://127.0.0.1:8000/model-speed-check.html> — a red
   **“♟ Clone moves”** button appears bottom-right. (It also activates on
   `https://www.chess.com/analysis` pages.)

## Load your model

In the panel:

- **From files (recommended):** choose `model.onnx` and `meta.json` from the
  unzipped Colab artifacts (`public/model/…` inside `clone_artifacts.zip`),
  then **Load model**. The model (~39 MB) is kept in the browser's IndexedDB,
  so next time it loads from storage — no need to pick the file again.
- **From URL:** if you served the repo (above), leave the defaults
  `http://127.0.0.1:8000/public/model/…` and press **Load model** (needs a
  trained `model.onnx` in `public/model/`).
- Pick the **profile** (bullet/blitz/rapid — from `meta.json`) and the
  opponent rating. First load also fetches ONNX Runtime Web and chess.js
  from pinned CDNs (internet needed once; the model file itself stays local).

## Read a board, get moves

Three ways to set the position — the panel always shows the current FEN it
will use, so check it before trusting the suggestions:

1. **Demo board** (built into the panel): click one of *your* pieces, then
   its destination square. Your move is applied **on the panel's demo board
   only**; press the red button to see the clone's replies for the new
   position. *Reset demo board* restarts from the initial position.
2. **Paste a FEN**: paste any position into the FEN box → *Use this FEN*.
3. **Read board from page** (Chess.com analysis pages): best-effort DOM
   reader — it looks for `[data-square]` elements, rebuilds the placement,
   guesses castling from home squares, and uses the *Side to move* selector
   above it (en passant/clocks are reset). Chess.com changes its markup
   occasionally; if the read-out FEN looks wrong, fix the side-to-move or
   just paste the FEN from the analysis page instead.

Then press **Read board + spit out moves**. You get the clone's top 5 moves:

```
1. Nf3 (g1f3) — 31.2%  ██████
2. d4 (d2d4) — 18.0%   ███
...
```

…with the best move's from/to squares outlined on the panel's demo board.
Probabilities are the model's softmax over legal moves (temperature 1.0,
i.e. how a player of that level actually chooses — the *ranking* is what
matters here). If the legal-move list can't be synced (chess.js failed to
load), the script warns that its top moves are unmasked and may include
illegal ones.

## What it deliberately does not do

- No auto-move/auto-click anywhere, and no moves applied on Chess.com pages.
- No running on live-game pages at all (see the guard above).
- No account automation: you load the model, read positions, and play
  every move yourself — in analysis, in review, or against the clone on
  the demo board.

For playing *against* the clone without any script, use the website's
**Play** tab instead — it already runs this same model on this same board.

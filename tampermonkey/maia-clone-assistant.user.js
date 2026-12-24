// ==UserScript==
// @name         Maia Clone — Board Reader & Move Suggester (no auto-move)
// @namespace    https://github.com/Evo690/cherss
// @version      1.0.0
// @description  Loads a trained Maia-2 clone ONNX model, reads the current board position (demo board / pasted FEN / best-effort page read on Chess.com analysis), and lists the clone's top moves. It NEVER makes or clicks a move for you — you play the move yourself. Analysis/demo use only; does not run on live-game pages.
// @author       Evo690/cherss contributors
// @license      MIT
// @match        http://127.0.0.1:*/*
// @match        http://localhost:*/*
// @match        file:///*
// @match        https://www.chess.com/analysis*
// @grant        none
// @run-at       document-idle
// @noframes
// @connect      cdn.jsdelivr.net
// @connect      127.0.0.1
// @connect      localhost
// ==/UserScript==

(() => {
  "use strict";

  // ----- hard guard (even if someone widens @match by hand) -----------------
  // Never inject on Chess.com pages other than the analysis board.
  const isChessCom = /(^|\.)chess\.com$/.test(location.hostname);
  if (isChessCom && !location.pathname.startsWith("/analysis")) return;

  const ORT_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
  const CHESS_ESM = "https://cdn.jsdelivr.net/npm/chess.js@1.4.0/+esm";
  const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
  // Fallback move vocabulary if you load a model without its meta.json.
  const DEFAULT_MOVES = ["a1h8","a1a8","a1g7","a1a7","a1f6","a1a6","a1e5","a1a5","a1d4","a1a4","a1c3","a1a3","a1b2","a1a2","a1h1","a1g1","a1f1","a1e1","a1d1","a1c1","a1b1","a1b3","a1c2","b1b8","b1h7","b1b7","b1g6","b1b6","b1f5","b1b5","b1e4","b1b4","b1d3","b1b3","b1c2","b1b2","b1a2","b1h1","b1g1","b1f1","b1e1","b1d1","b1c1","b1a1","b1c3","b1a3","b1d2","c1c8","c1c7","c1h6","c1c6","c1g5","c1c5","c1f4","c1c4","c1e3","c1c3","c1a3","c1d2","c1c2","c1b2","c1h1","c1g1","c1f1","c1e1","c1d1","c1b1","c1a1","c1d3","c1b3","c1e2","c1a2","d1d8","d1d7","d1d6","d1h5","d1d5","d1g4","d1d4","d1a4","d1f3","d1d3","d1b3","d1e2","d1d2","d1c2","d1h1","d1g1","d1f1","d1e1","d1c1","d1b1","d1a1","d1e3","d1c3","d1f2","d1b2","e1e8","e1e7","e1e6","e1e5","e1a5","e1h4","e1e4","e1b4","e1g3","e1e3","e1c3","e1f2","e1e2","e1d2","e1h1","e1g1","e1f1","e1d1","e1c1","e1b1","e1a1","e1f3","e1d3","e1g2","e1c2","f1f8","f1f7","f1f6","f1a6","f1f5","f1b5","f1f4","f1c4","f1h3","f1f3","f1d3","f1g2","f1f2","f1e2","f1h1","f1g1","f1e1","f1d1","f1c1","f1b1","f1a1","f1g3","f1e3","f1h2","f1d2","g1g8","g1g7","g1a7","g1g6","g1b6","g1g5","g1c5","g1g4","g1d4","g1g3","g1e3","g1h2","g1g2","g1f2","g1h1","g1f1","g1e1","g1d1","g1c1","g1b1","g1a1","g1h3","g1f3","g1e2","h1h8","h1a8","h1h7","h1b7","h1h6","h1c6","h1h5","h1d5","h1h4","h1e4","h1h3","h1f3","h1h2","h1g2","h1g1","h1f1","h1e1","h1d1","h1c1","h1b1","h1a1","h1g3","h1f2","a2g8","a2a8","a2f7","a2a7","a2e6","a2a6","a2d5","a2a5","a2c4","a2a4","a2b3","a2a3","a2h2","a2g2","a2f2","a2e2","a2d2","a2c2","a2b2","a2b1","a2a1","a2b4","a2c3","a2c1","b2h8","b2b8","b2g7","b2b7","b2f6","b2b6","b2e5","b2b5","b2d4","b2b4","b2c3","b2b3","b2a3","b2h2","b2g2","b2f2","b2e2","b2d2","b2c2","b2a2","b2c1","b2b1","b2a1","b2c4","b2a4","b2d3","b2d1","c2c8","c2h7","c2c7","c2g6","c2c6","c2f5","c2c5","c2e4","c2c4","c2a4","c2d3","c2c3","c2b3","c2h2","c2g2","c2f2","c2e2","c2d2","c2b2","c2a2","c2d1","c2c1","c2b1","c2d4","c2b4","c2e3","c2a3","c2e1","c2a1","d2d8","d2d7","d2h6","d2d6","d2g5","d2d5","d2a5","d2f4","d2d4","d2b4","d2e3","d2d3","d2c3","d2h2","d2g2","d2f2","d2e2","d2c2","d2b2","d2a2","d2e1","d2d1","d2c1","d2e4","d2c4","d2f3","d2b3","d2f1","d2b1","e2e8","e2e7","e2e6","e2a6","e2h5","e2e5","e2b5","e2g4","e2e4","e2c4","e2f3","e2e3","e2d3","e2h2","e2g2","e2f2","e2d2","e2c2","e2b2","e2a2","e2f1","e2e1","e2d1","e2f4","e2d4","e2g3","e2c3","e2g1","e2c1","f2f8","f2f7","f2a7","f2f6","f2b6","f2f5","f2c5","f2h4","f2f4","f2d4","f2g3","f2f3","f2e3","f2h2","f2g2","f2e2","f2d2","f2c2","f2b2","f2a2","f2g1","f2f1","f2e1","f2g4","f2e4","f2h3","f2d3","f2h1","f2d1","g2g8","g2a8","g2g7","g2b7","g2g6","g2c6","g2g5","g2d5","g2g4","g2e4","g2h3","g2g3","g2f3","g2h2","g2f2","g2e2","g2d2","g2c2","g2b2","g2a2","g2h1","g2g1","g2f1","g2h4","g2f4","g2e3","g2e1","h2h8","h2b8","h2h7","h2c7","h2h6","h2d6","h2h5","h2e5","h2h4","h2f4","h2h3","h2g3","h2g2","h2f2","h2e2","h2d2","h2c2","h2b2","h2a2","h2h1","h2g1","h2g4","h2f3","h2f1","a3f8","a3a8","a3e7","a3a7","a3d6","a3a6","a3c5","a3a5","a3b4","a3a4","a3h3","a3g3","a3f3","a3e3","a3d3","a3c3","a3b3","a3b2","a3a2","a3c1","a3a1","a3b5","a3c4","a3c2","a3b1","b3g8","b3b8","b3f7","b3b7","b3e6","b3b6","b3d5","b3b5","b3c4","b3b4","b3a4","b3h3","b3g3","b3f3","b3e3","b3d3","b3c3","b3a3","b3c2","b3b2","b3a2","b3d1","b3b1","b3c5","b3a5","b3d4","b3d2","b3c1","b3a1","c3h8","c3c8","c3g7","c3c7","c3f6","c3c6","c3e5","c3c5","c3a5","c3d4","c3c4","c3b4","c3h3","c3g3","c3f3","c3e3","c3d3","c3b3","c3a3","c3d2","c3c2","c3b2","c3e1","c3c1","c3a1","c3d5","c3b5","c3e4","c3a4","c3e2","c3a2","c3d1","c3b1","d3d8","d3h7","d3d7","d3g6","d3d6","d3a6","d3f5","d3d5","d3b5","d3e4","d3d4","d3c4","d3h3","d3g3","d3f3","d3e3","d3c3","d3b3","d3a3","d3e2","d3d2","d3c2","d3f1","d3d1","d3b1","d3e5","d3c5","d3f4","d3b4","d3f2","d3b2","d3e1","d3c1","e3e8","e3e7","e3a7","e3h6","e3e6","e3b6","e3g5","e3e5","e3c5","e3f4","e3e4","e3d4","e3h3","e3g3","e3f3","e3d3","e3c3","e3b3","e3a3","e3f2","e3e2","e3d2","e3g1","e3e1","e3c1","e3f5","e3d5","e3g4","e3c4","e3g2","e3c2","e3f1","e3d1","f3f8","f3a8","f3f7","f3b7","f3f6","f3c6","f3h5","f3f5","f3d5","f3g4","f3f4","f3e4","f3h3","f3g3","f3e3","f3d3","f3c3","f3b3","f3a3","f3g2","f3f2","f3e2","f3h1","f3f1","f3d1","f3g5","f3e5","f3h4","f3d4","f3h2","f3d2","f3g1","f3e1","g3g8","g3b8","g3g7","g3c7","g3g6","g3d6","g3g5","g3e5","g3h4","g3g4","g3f4","g3h3","g3f3","g3e3","g3d3","g3c3","g3b3","g3a3","g3h2","g3g2","g3f2","g3g1","g3e1","g3h5","g3f5","g3e4","g3e2","g3h1","g3f1","h3h8","h3c8","h3h7","h3d7","h3h6","h3e6","h3h5","h3f5","h3h4","h3g4","h3g3","h3f3","h3e3","h3d3","h3c3","h3b3","h3a3","h3h2","h3g2","h3h1","h3f1","h3g5","h3f4","h3f2","h3g1","a4e8","a4a8","a4d7","a4a7","a4c6","a4a6","a4b5","a4a5","a4h4","a4g4","a4f4","a4e4","a4d4","a4c4","a4b4","a4b3","a4a3","a4c2","a4a2","a4d1","a4a1","a4b6","a4c5","a4c3","a4b2","b4f8","b4b8","b4e7","b4b7","b4d6","b4b6","b4c5","b4b5","b4a5","b4h4","b4g4","b4f4","b4e4","b4d4","b4c4","b4a4","b4c3","b4b3","b4a3","b4d2","b4b2","b4e1","b4b1","b4c6","b4a6","b4d5","b4d3","b4c2","b4a2","c4g8","c4c8","c4f7","c4c7","c4e6","c4c6","c4a6","c4d5","c4c5","c4b5","c4h4","c4g4","c4f4","c4e4","c4d4","c4b4","c4a4","c4d3","c4c3","c4b3","c4e2","c4c2","c4a2","c4f1","c4c1","c4d6","c4b6","c4e5","c4a5","c4e3","c4a3","c4d2","c4b2","d4h8","d4d8","d4g7","d4d7","d4a7","d4f6","d4d6","d4b6","d4e5","d4d5","d4c5","d4h4","d4g4","d4f4","d4e4","d4c4","d4b4","d4a4","d4e3","d4d3","d4c3","d4f2","d4d2","d4b2","d4g1","d4d1","d4a1","d4e6","d4c6","d4f5","d4b5","d4f3","d4b3","d4e2","d4c2","e4e8","e4a8","e4h7","e4e7","e4b7","e4g6","e4e6","e4c6","e4f5","e4e5","e4d5","e4h4","e4g4","e4f4","e4d4","e4c4","e4b4","e4a4","e4f3","e4e3","e4d3","e4g2","e4e2","e4c2","e4h1","e4e1","e4b1","e4f6","e4d6","e4g5","e4c5","e4g3","e4c3","e4f2","e4d2","f4f8","f4b8","f4f7","f4c7","f4h6","f4f6","f4d6","f4g5","f4f5","f4e5","f4h4","f4g4","f4e4","f4d4","f4c4","f4b4","f4a4","f4g3","f4f3","f4e3","f4h2","f4f2","f4d2","f4f1","f4c1","f4g6","f4e6","f4h5","f4d5","f4h3","f4d3","f4g2","f4e2","g4g8","g4c8","g4g7","g4d7","g4g6","g4e6","g4h5","g4g5","g4f5","g4h4","g4f4","g4e4","g4d4","g4c4","g4b4","g4a4","g4h3","g4g3","g4f3","g4g2","g4e2","g4g1","g4d1","g4h6","g4f6","g4e5","g4e3","g4h2","g4f2","h4h8","h4d8","h4h7","h4e7","h4h6","h4f6","h4h5","h4g5","h4g4","h4f4","h4e4","h4d4","h4c4","h4b4","h4a4","h4h3","h4g3","h4h2","h4f2","h4h1","h4e1","h4g6","h4f5","h4f3","h4g2","a5d8","a5a8","a5c7","a5a7","a5b6","a5a6","a5h5","a5g5","a5f5","a5e5","a5d5","a5c5","a5b5","a5b4","a5a4","a5c3","a5a3","a5d2","a5a2","a5e1","a5a1","a5b7","a5c6","a5c4","a5b3","b5e8","b5b8","b5d7","b5b7","b5c6","b5b6","b5a6","b5h5","b5g5","b5f5","b5e5","b5d5","b5c5","b5a5","b5c4","b5b4","b5a4","b5d3","b5b3","b5e2","b5b2","b5f1","b5b1","b5c7","b5a7","b5d6","b5d4","b5c3","b5a3","c5f8","c5c8","c5e7","c5c7","c5a7","c5d6","c5c6","c5b6","c5h5","c5g5","c5f5","c5e5","c5d5","c5b5","c5a5","c5d4","c5c4","c5b4","c5e3","c5c3","c5a3","c5f2","c5c2","c5g1","c5c1","c5d7","c5b7","c5e6","c5a6","c5e4","c5a4","c5d3","c5b3","d5g8","d5d8","d5a8","d5f7","d5d7","d5b7","d5e6","d5d6","d5c6","d5h5","d5g5","d5f5","d5e5","d5c5","d5b5","d5a5","d5e4","d5d4","d5c4","d5f3","d5d3","d5b3","d5g2","d5d2","d5a2","d5h1","d5d1","d5e7","d5c7","d5f6","d5b6","d5f4","d5b4","d5e3","d5c3","e5h8","e5e8","e5b8","e5g7","e5e7","e5c7","e5f6","e5e6","e5d6","e5h5","e5g5","e5f5","e5d5","e5c5","e5b5","e5a5","e5f4","e5e4","e5d4","e5g3","e5e3","e5c3","e5h2","e5e2","e5b2","e5e1","e5a1","e5f7","e5d7","e5g6","e5c6","e5g4","e5c4","e5f3","e5d3","f5f8","f5c8","f5h7","f5f7","f5d7","f5g6","f5f6","f5e6","f5h5","f5g5","f5e5","f5d5","f5c5","f5b5","f5a5","f5g4","f5f4","f5e4","f5h3","f5f3","f5d3","f5f2","f5c2","f5f1","f5b1","f5g7","f5e7","f5h6","f5d6","f5h4","f5d4","f5g3","f5e3","g5g8","g5d8","g5g7","g5e7","g5h6","g5g6","g5f6","g5h5","g5f5","g5e5","g5d5","g5c5","g5b5","g5a5","g5h4","g5g4","g5f4","g5g3","g5e3","g5g2","g5d2","g5g1","g5c1","g5h7","g5f7","g5e6","g5e4","g5h3","g5f3","h5h8","h5e8","h5h7","h5f7","h5h6","h5g6","h5g5","h5f5","h5e5","h5d5","h5c5","h5b5","h5a5","h5h4","h5g4","h5h3","h5f3","h5h2","h5e2","h5h1","h5d1","h5g7","h5f6","h5f4","h5g3","a6c8","a6a8","a6b7","a6a7","a6h6","a6g6","a6f6","a6e6","a6d6","a6c6","a6b6","a6b5","a6a5","a6c4","a6a4","a6d3","a6a3","a6e2","a6a2","a6f1","a6a1","a6b8","a6c7","a6c5","a6b4","b6d8","b6b8","b6c7","b6b7","b6a7","b6h6","b6g6","b6f6","b6e6","b6d6","b6c6","b6a6","b6c5","b6b5","b6a5","b6d4","b6b4","b6e3","b6b3","b6f2","b6b2","b6g1","b6b1","b6c8","b6a8","b6d7","b6d5","b6c4","b6a4","c6e8","c6c8","c6a8","c6d7","c6c7","c6b7","c6h6","c6g6","c6f6","c6e6","c6d6","c6b6","c6a6","c6d5","c6c5","c6b5","c6e4","c6c4","c6a4","c6f3","c6c3","c6g2","c6c2","c6h1","c6c1","c6d8","c6b8","c6e7","c6a7","c6e5","c6a5","c6d4","c6b4","d6f8","d6d8","d6b8","d6e7","d6d7","d6c7","d6h6","d6g6","d6f6","d6e6","d6c6","d6b6","d6a6","d6e5","d6d5","d6c5","d6f4","d6d4","d6b4","d6g3","d6d3","d6a3","d6h2","d6d2","d6d1","d6e8","d6c8","d6f7","d6b7","d6f5","d6b5","d6e4","d6c4","e6g8","e6e8","e6c8","e6f7","e6e7","e6d7","e6h6","e6g6","e6f6","e6d6","e6c6","e6b6","e6a6","e6f5","e6e5","e6d5","e6g4","e6e4","e6c4","e6h3","e6e3","e6b3","e6e2","e6a2","e6e1","e6f8","e6d8","e6g7","e6c7","e6g5","e6c5","e6f4","e6d4","f6h8","f6f8","f6d8","f6g7","f6f7","f6e7","f6h6","f6g6","f6e6","f6d6","f6c6","f6b6","f6a6","f6g5","f6f5","f6e5","f6h4","f6f4","f6d4","f6f3","f6c3","f6f2","f6b2","f6f1","f6a1","f6g8","f6e8","f6h7","f6d7","f6h5","f6d5","f6g4","f6e4","g6g8","g6e8","g6h7","g6g7","g6f7","g6h6","g6f6","g6e6","g6d6","g6c6","g6b6","g6a6","g6h5","g6g5","g6f5","g6g4","g6e4","g6g3","g6d3","g6g2","g6c2","g6g1","g6b1","g6h8","g6f8","g6e7","g6e5","g6h4","g6f4","h6h8","h6f8","h6h7","h6g7","h6g6","h6f6","h6e6","h6d6","h6c6","h6b6","h6a6","h6h5","h6g5","h6h4","h6f4","h6h3","h6e3","h6h2","h6d2","h6h1","h6c1","h6g8","h6f7","h6f5","h6g4","a7b8","a7a8","a7h7","a7g7","a7f7","a7e7","a7d7","a7c7","a7b7","a7b6","a7a6","a7c5","a7a5","a7d4","a7a4","a7e3","a7a3","a7f2","a7a2","a7g1","a7a1","a7c8","a7c6","a7b5","b7c8","b7b8","b7a8","b7h7","b7g7","b7f7","b7e7","b7d7","b7c7","b7a7","b7c6","b7b6","b7a6","b7d5","b7b5","b7e4","b7b4","b7f3","b7b3","b7g2","b7b2","b7h1","b7b1","b7d8","b7d6","b7c5","b7a5","c7d8","c7c8","c7b8","c7h7","c7g7","c7f7","c7e7","c7d7","c7b7","c7a7","c7d6","c7c6","c7b6","c7e5","c7c5","c7a5","c7f4","c7c4","c7g3","c7c3","c7h2","c7c2","c7c1","c7e8","c7a8","c7e6","c7a6","c7d5","c7b5","d7e8","d7d8","d7c8","d7h7","d7g7","d7f7","d7e7","d7c7","d7b7","d7a7","d7e6","d7d6","d7c6","d7f5","d7d5","d7b5","d7g4","d7d4","d7a4","d7h3","d7d3","d7d2","d7d1","d7f8","d7b8","d7f6","d7b6","d7e5","d7c5","e7f8","e7e8","e7d8","e7h7","e7g7","e7f7","e7d7","e7c7","e7b7","e7a7","e7f6","e7e6","e7d6","e7g5","e7e5","e7c5","e7h4","e7e4","e7b4","e7e3","e7a3","e7e2","e7e1","e7g8","e7c8","e7g6","e7c6","e7f5","e7d5","f7g8","f7f8","f7e8","f7h7","f7g7","f7e7","f7d7","f7c7","f7b7","f7a7","f7g6","f7f6","f7e6","f7h5","f7f5","f7d5","f7f4","f7c4","f7f3","f7b3","f7f2","f7a2","f7f1","f7h8","f7d8","f7h6","f7d6","f7g5","f7e5","g7h8","g7g8","g7f8","g7h7","g7f7","g7e7","g7d7","g7c7","g7b7","g7a7","g7h6","g7g6","g7f6","g7g5","g7e5","g7g4","g7d4","g7g3","g7c3","g7g2","g7b2","g7g1","g7a1","g7e8","g7e6","g7h5","g7f5","h7h8","h7g8","h7g7","h7f7","h7e7","h7d7","h7c7","h7b7","h7a7","h7h6","h7g6","h7h5","h7f5","h7h4","h7e4","h7h3","h7d3","h7h2","h7c2","h7h1","h7b1","h7f8","h7f6","h7g5","a8h8","a8g8","a8f8","a8e8","a8d8","a8c8","a8b8","a8b7","a8a7","a8c6","a8a6","a8d5","a8a5","a8e4","a8a4","a8f3","a8a3","a8g2","a8a2","a8h1","a8a1","a8c7","a8b6","b8h8","b8g8","b8f8","b8e8","b8d8","b8c8","b8a8","b8c7","b8b7","b8a7","b8d6","b8b6","b8e5","b8b5","b8f4","b8b4","b8g3","b8b3","b8h2","b8b2","b8b1","b8d7","b8c6","b8a6","c8h8","c8g8","c8f8","c8e8","c8d8","c8b8","c8a8","c8d7","c8c7","c8b7","c8e6","c8c6","c8a6","c8f5","c8c5","c8g4","c8c4","c8h3","c8c3","c8c2","c8c1","c8e7","c8a7","c8d6","c8b6","d8h8","d8g8","d8f8","d8e8","d8c8","d8b8","d8a8","d8e7","d8d7","d8c7","d8f6","d8d6","d8b6","d8g5","d8d5","d8a5","d8h4","d8d4","d8d3","d8d2","d8d1","d8f7","d8b7","d8e6","d8c6","e8h8","e8g8","e8f8","e8d8","e8c8","e8b8","e8a8","e8f7","e8e7","e8d7","e8g6","e8e6","e8c6","e8h5","e8e5","e8b5","e8e4","e8a4","e8e3","e8e2","e8e1","e8g7","e8c7","e8f6","e8d6","f8h8","f8g8","f8e8","f8d8","f8c8","f8b8","f8a8","f8g7","f8f7","f8e7","f8h6","f8f6","f8d6","f8f5","f8c5","f8f4","f8b4","f8f3","f8a3","f8f2","f8f1","f8h7","f8d7","f8g6","f8e6","g8h8","g8f8","g8e8","g8d8","g8c8","g8b8","g8a8","g8h7","g8g7","g8f7","g8g6","g8e6","g8g5","g8d5","g8g4","g8c4","g8g3","g8b3","g8g2","g8a2","g8g1","g8e7","g8h6","g8f6","h8g8","h8f8","h8e8","h8d8","h8c8","h8b8","h8a8","h8h7","h8g7","h8h6","h8f6","h8h5","h8e5","h8h4","h8d4","h8h3","h8c3","h8h2","h8b2","h8h1","h8a1","h8f7","h8g6","a7a8q","a7a8r","a7a8b","a7a8n","a7b8q","a7b8r","a7b8b","a7b8n","b7b8q","b7b8r","b7b8b","b7b8n","b7a8q","b7a8r","b7a8b","b7a8n","b7c8q","b7c8r","b7c8b","b7c8n","c7c8q","c7c8r","c7c8b","c7c8n","c7b8q","c7b8r","c7b8b","c7b8n","c7d8q","c7d8r","c7d8b","c7d8n","d7d8q","d7d8r","d7d8b","d7d8n","d7c8q","d7c8r","d7c8b","d7c8n","d7e8q","d7e8r","d7e8b","d7e8n","e7e8q","e7e8r","e7e8b","e7e8n","e7d8q","e7d8r","e7d8b","e7d8n","e7f8q","e7f8r","e7f8b","e7f8n","f7f8q","f7f8r","f7f8b","f7f8n","f7e8q","f7e8r","f7e8b","f7e8n","f7g8q","f7g8r","f7g8b","f7g8n","g7g8q","g7g8r","g7g8b","g7g8n","g7f8q","g7f8r","g7f8b","g7f8n","g7h8q","g7h8r","g7h8b","g7h8n","h7h8q","h7h8r","h7h8b","h7h8n","h7g8q","h7g8r","h7g8b","h7g8n"];
  const PIECE_IDX = { p: 0, n: 1, b: 2, r: 3, q: 4, k: 5 };
  const GLYPH = { K: "♔", Q: "♕", R: "♖", B: "♗", N: "♘", P: "♙", k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
  const GLYPH_TO_FEN = Object.fromEntries(Object.entries(GLYPH).map(([fen, g]) => [g, fen]));

  const state = {
    ort: null, session: null, meta: null, moves: DEFAULT_MOVES, moveIndex: new Map(),
    ChessCtor: null, game: null,          // chess.js demo game (matches currentFen when synced)
    currentFen: START_FEN,
    selected: null, highlight: new Set(),
    busy: false,
  };

  // ----- panel (shadow DOM, so page CSS cannot break it) ---------------------
  const host = document.createElement("div");
  host.id = "maia-clone-assistant-host";
  document.documentElement.appendChild(host);
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = `
    <style>
      :host { all: initial; }
      button, select, input[type="number"], input[type="text"], textarea { font: inherit; }
      #toggle { position: fixed; right: 14px; bottom: 14px; z-index: 2147483646; background:#e0393e; color:#fff;
        border:0; border-radius:999px; padding:10px 16px; font-weight:700; cursor:pointer; box-shadow:0 4px 16px rgba(0,0,0,.45); }
      #panel { position: fixed; right: 14px; bottom: 62px; z-index: 2147483646; width: 380px; max-width: calc(100vw - 28px);
        max-height: calc(100vh - 90px); overflow: auto; background:#19171e; color:#f4eee3; border:1px solid #342f3e;
        border-radius:14px; padding:14px; font-family: ui-sans-serif,system-ui,sans-serif; font-size:13px; box-shadow:0 8px 32px rgba(0,0,0,.55); }
      h3 { margin:2px 0 4px; font-size:15px; } .hint { color:#9d917d; line-height:1.45; margin:4px 0 10px; }
      label { display:block; color:#9d917d; margin:10px 0 4px; font-size:12px; }
      input[type="file"], input[type="text"], input[type="number"], select, textarea {
        width:100%; box-sizing:border-box; background:#111014; color:#f4eee3; border:1px solid #342f3e; border-radius:8px; padding:8px; }
      .row { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
      .btn { background:#e0393e; color:#fff; border:0; border-radius:9px; padding:9px 12px; font-weight:700; cursor:pointer; margin-top:10px; }
      .btn.secondary { background:transparent; border:1px solid #342f3e; color:#f4eee3; }
      .btn:disabled { opacity:.45; cursor:not-allowed; } .btn + .btn { margin-left:8px; }
      #board { display:grid; grid-template-columns:repeat(8,1fr); gap:0; width:100%; aspect-ratio:1; border:2px solid #342f3e; border-radius:8px; overflow:hidden; margin-top:8px; }
      #board button { border:0; padding:0; font-size:27px; line-height:1; cursor:pointer; min-height:0; }
      #board .light { background:#e8dcc3; color:#1a1710; }
      #board .dark { background:#8a6d4a; color:#111008; }
      #board button.selected { outline:3px solid #e0393e; outline-offset:-3px; }
      #board button.suggest { outline:3px solid #7fd4a8; outline-offset:-3px; }
      #topMoves { margin:8px 0 0; padding-left:20px; line-height:1.7; font-variant-numeric: tabular-nums; }
      #topMoves .bar { display:inline-block; height:8px; background:#e0393e; border-radius:4px; vertical-align:middle; margin-left:8px; }
      #log { background:#111014; border:1px solid #342f3e; border-radius:8px; padding:8px; height:110px; overflow:auto;
        white-space:pre-wrap; font-size:11.5px; line-height:1.45; margin-top:10px; }
      .ok { color:#7fd4a8; } .bad { color:#f0666a; }
    </style>
    <button id="toggle" type="button">♟ Clone moves</button>
    <div id="panel" hidden>
      <h3>Maia clone — move suggester</h3>
      <p class="hint">Reads the board and <strong>spits out the clone's top moves</strong>.
      It never plays or clicks a move for you — you make the move yourself.
      Only works on this local/demo context${isChessCom ? " and the Chess.com <em>analysis</em> board" : ""}.</p>

      <label>Model file (.onnx from the Colab zip)</label>
      <input id="modelFile" type="file" accept=".onnx">
      <label>Meta file (meta.json, optional)</label>
      <input id="metaFile" type="file" accept=".json,application/json">
      <div class="row">
        <div><label>Or model URL</label><input id="modelUrl" type="text" size="20"></div>
        <div><label>Meta URL</label><input id="metaUrl" type="text" size="20"></div>
      </div>
      <button class="btn" id="loadBtn" type="button">Load model</button>
      <div class="hint" id="loadStatus">No model loaded. Tip: after loading once, it is kept in this browser (IndexedDB) for next time.</div>

      <div class="row">
        <div><label>Profile (category)</label><select id="profile"><option>load a model first…</option></select></div>
        <div><label>Opponent rating</label><input id="oppRating" type="number" value="1000" min="100" max="3500" step="10"></div>
      </div>

      <label>Demo board — click your piece, then its square. The script only reads this position; it never moves for you.</label>
      <div id="board"></div>
      <button class="btn secondary" id="resetBtn" type="button">Reset demo board</button>

      <label>…or paste a FEN position</label>
      <textarea id="fenInput" rows="2"></textarea>
      <div class="row">
        <button class="btn secondary" id="applyFenBtn" type="button">Use this FEN</button>
        <button class="btn secondary" id="readPageBtn" type="button">Read board from page</button>
      </div>
      <label>Side to move (only used by “Read board from page”)</label>
      <select id="pageTurn"><option value="w">White to move</option><option value="b">Black to move</option></select>

      <label>Current position (FEN)</label>
      <textarea id="currentFen" rows="2" readonly></textarea>
      <button class="btn" id="suggestBtn" type="button" disabled>Read board + spit out moves</button>
      <ol id="topMoves"><li class="hint">Load a model, then press the red button.</li></ol>
      <div id="log"></div>
    </div>`;
  const $ = s => root.querySelector(s);
  const els = {
    panel: $("#panel"), board: $("#board"), fenInput: $("#fenInput"), currentFen: $("#currentFen"),
    topMoves: $("#topMoves"), log: $("#log"), suggestBtn: $("#suggestBtn"), loadStatus: $("#loadStatus"),
    profile: $("#profile"), oppRating: $("#oppRating"),
  };

  function log(msg, cls = "") {
    const div = document.createElement("div");
    if (cls) div.className = cls;
    div.textContent = msg;
    els.log.appendChild(div);
    els.log.scrollTop = els.log.scrollHeight;
  }

  // ----- FEN helpers -----------------------------------------------------------
  function parseFenBoard(fen) {
    const rows = (fen || "").trim().split(/\s+/)[0].split("/");
    const board = [];
    for (let r = 0; r < 8; r++) {
      const row = [], expanded = rows[r] || "";
      for (const ch of expanded) {
        if (ch >= "1" && ch <= "8") for (let k = 0; k < Number(ch); k++) row.push("");
        else row.push(ch);
      }
      while (row.length < 8) row.push("");
      board.push(row.slice(0, 8));
    }
    return board;
  }
  const turnOf = fen => (fen || "").trim().split(/\s+/)[1] || "w";

  function renderBoard() {
    const board = parseFenBoard(state.currentFen);
    const blackView = false; // demo board is always shown from White's side
    const ranks = blackView ? [7, 6, 5, 4, 3, 2, 1, 0] : [0, 1, 2, 3, 4, 5, 6, 7];
    const files = blackView ? [7, 6, 5, 4, 3, 2, 1, 0] : [0, 1, 2, 3, 4, 5, 6, 7];
    els.board.innerHTML = "";
    for (const r of ranks) for (const f of files) {
      const sq = "abcdefgh"[f] + String(8 - r);
      const b = document.createElement("button");
      b.type = "button";
      b.dataset.square = sq;
      b.className = (r + f) % 2 === 0 ? "light" : "dark";
      if (state.selected === sq) b.classList.add("selected");
      if (state.highlight.has(sq)) b.classList.add("suggest");
      b.textContent = GLYPH[board[r][f]] || "";
      b.title = sq;
      els.board.appendChild(b);
    }
    els.currentFen.value = state.currentFen;
    if (els.fenInput.value !== state.currentFen && document.activeElement !== els.fenInput) {
      els.fenInput.value = state.currentFen;
    }
  }

  // ----- encoding (port of the repo's encoder; ep plane from the FEN field) ---
  function encodeFen(fen) {
    const [placement, turn, castling = "-", ep = "-"] = fen.trim().split(/\s+/);
    const flipped = turn === "b";
    const planes = new Float32Array(18 * 64);
    const rows = placement.split("/");
    for (let i = 0; i < 8; i++) {
      const rank = 7 - i; let file = 0;
      for (const ch of rows[i] || "") {
        if (ch >= "1" && ch <= "8") { file += Number(ch); continue; }
        const isWhite = ch === ch.toUpperCase();
        const mine = flipped ? !isWhite : isWhite;
        const r = flipped ? 7 - rank : rank;
        planes[((mine ? 0 : 6) + PIECE_IDX[ch.toLowerCase()]) * 64 + r * 8 + file] = 1;
        file++;
      }
    }
    planes.fill(1, 12 * 64, 13 * 64);
    (flipped ? ["k", "q", "K", "Q"] : ["K", "Q", "k", "q"]).forEach((c, i) => {
      if (castling.includes(c)) planes.fill(1, (13 + i) * 64, (14 + i) * 64);
    });
    if (ep && ep !== "-") {
      const file = ep.charCodeAt(0) - 97, rank = Number(ep[1]) - 1;
      if (file >= 0 && file < 8 && rank >= 0 && rank < 8) planes[17 * 64 + (flipped ? 7 - rank : rank) * 8 + file] = 1;
    }
    return { planes, flipped };
  }
  const mirrorUci = u => u[0] + String(9 - Number(u[1])) + u[2] + String(9 - Number(u[3])) + u.slice(4);
  function eloCategory(shiftedElo) {
    if (shiftedElo < 1100) return 0;
    if (shiftedElo >= 2000) return 10;
    return 1 + Math.floor((shiftedElo - 1100) / 100);
  }
  const catForRating = rating => eloCategory(Number(rating || 1000) + (state.meta?.eloShift ?? 250));

  // ----- chess.js (demo board only: legality + SAN names) ---------------------
  async function loadChess() {
    if (state.ChessCtor) return true;
    try {
      const mod = await import(CHESS_ESM);
      state.ChessCtor = mod.Chess || mod.default;
      log("chess.js loaded (demo-board rules)");
      return true;
    } catch (e) {
      log(`chess.js failed to load (${e.message}) — demo clicks disabled; FEN input still works.`, "bad");
      return false;
    }
  }
  async function syncGameToFen() {
    if (!(await loadChess())) return null;
    try {
      state.game = new state.ChessCtor(state.currentFen);
      return state.game;
    } catch (e) {
      log(`demo board could not adopt that FEN (${e.message}) — showing it read-only.`, "bad");
      state.game = null;
      return null;
    }
  }
  function setCurrentFen(fen, source) {
    state.currentFen = fen.trim();
    state.selected = null; state.highlight.clear();
    state.game = null; // re-synced lazily on demand
    renderBoard();
    log(`position set (${source}): ${state.currentFen}`);
  }

  // ----- ONNX model loading ----------------------------------------------------
  function idbOpen() {
    return new Promise((resolve, reject) => {
      try {
        const req = indexedDB.open("maia-clone-assistant", 1);
        req.onupgradeneeded = () => req.result.createObjectStore("kv");
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      } catch (e) { reject(e); }
    });
  }
  async function idbGet(key) {
    try {
      const db = await idbOpen();
      return await new Promise((res, rej) => {
        const r = db.transaction("kv").objectStore("kv").get(key);
        r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
      });
    } catch { return undefined; }
  }
  async function idbSet(key, val) {
    try {
      const db = await idbOpen();
      await new Promise((res, rej) => {
        const tx = db.transaction("kv", "readwrite");
        tx.objectStore("kv").put(val, key);
        tx.oncomplete = res; tx.onerror = () => rej(tx.error);
      });
    } catch { /* private mode / file:// — session-only is fine */ }
  }

  async function loadOrt() {
    if (state.ort) return state.ort;
    const ort = await import(ORT_BASE + "ort.wasm.min.mjs");
    ort.env.wasm.wasmPaths = ORT_BASE;
    const isolated = globalThis.crossOriginIsolated === true;
    ort.env.wasm.numThreads = isolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    ort.env.wasm.simd = true;
    state.ort = ort;
    return ort;
  }

  function normalizeMeta(raw) {
    const profiles = raw?.profiles && Object.keys(raw.profiles).length
      ? raw.profiles : { bullet: { rating: 1000, games: 0, positions: 0 } };
    return {
      username: raw?.username || "unknown player",
      eloShift: Number.isFinite(raw?.eloShift) ? raw.eloShift : 250,
      profiles,
      defaultProfile: raw?.defaultProfile && profiles[raw.defaultProfile] ? raw.defaultProfile : Object.keys(profiles)[0],
      moves: Array.isArray(raw?.moves) && raw.moves.length === 1880 ? raw.moves : DEFAULT_MOVES,
    };
  }

  function fillProfiles() {
    els.profile.innerHTML = "";
    for (const [name, p] of Object.entries(state.meta.profiles)) {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = `${name} — rated ${p.rating}`;
      els.profile.appendChild(opt);
    }
    els.profile.value = state.meta.defaultProfile;
    els.oppRating.value = state.meta.profiles[state.meta.defaultProfile]?.rating ?? 1000;
  }
  els.profile.addEventListener("change", () => {
    const p = state.meta?.profiles?.[els.profile.value];
    if (p) els.oppRating.value = p.rating;
  });

  async function loadModelFromBytes(bytes, metaRaw, label) {
    state.meta = normalizeMeta(metaRaw);
    state.moves = state.meta.moves;
    state.moveIndex = new Map(state.moves.map((m, i) => [m, i]));
    const ort = await loadOrt();
    const t0 = performance.now();
    state.session = await ort.InferenceSession.create(new Uint8Array(bytes),
      { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    fillProfiles();
    els.suggestBtn.disabled = false;
    els.loadStatus.textContent =
      `Loaded ${label}: ${state.meta.username}, ${(bytes.byteLength / 1e6).toFixed(1)} MB, in ${Math.round(performance.now() - t0)} ms.`;
    log(`model loaded (${label}) — press “Read board + spit out moves”.`, "ok");
  }

  async function onLoadModel() {
    const btn = $("#loadBtn"); btn.disabled = true;
    try {
      let bytes = null, metaRaw = null, label = "";
      const modelFile = $("#modelFile").files[0];
      const metaFile = $("#metaFile").files[0];
      if (modelFile) {
        bytes = await modelFile.arrayBuffer(); label = modelFile.name;
        if (metaFile) { try { metaRaw = JSON.parse(await metaFile.text()); } catch { log("meta.json unreadable — using fallback vocabulary.", "bad"); } }
      } else {
        const stored = await idbGet("modelBytes");
        if (stored) {
          bytes = stored; label = "stored model";
          const metaText = await idbGet("metaText");
          if (metaText) { try { metaRaw = JSON.parse(metaText); } catch { /* ignore */ } }
          log("using the model saved in this browser last time.");
        } else {
          const modelUrl = $("#modelUrl").value.trim();
          if (!modelUrl) throw new Error("Choose a model.onnx file, or set a model URL (e.g. serve the repo: http://127.0.0.1:8000/public/model/model.onnx).");
          log(`fetching ${modelUrl} …`);
          const res = await fetch(modelUrl);
          if (!res.ok) throw new Error(`fetch failed (${res.status}) for ${modelUrl} — train/export a clone first, or pick the file.`);
          bytes = await res.arrayBuffer(); label = modelUrl;
          const metaUrl = $("#metaUrl").value.trim();
          if (metaUrl) { try { const mr = await fetch(metaUrl); if (mr.ok) metaRaw = await mr.json(); } catch { /* optional */ } }
        }
      }
      await loadModelFromBytes(bytes, metaRaw, label);
      await idbSet("modelBytes", bytes);
      if (metaRaw) await idbSet("metaText", JSON.stringify(metaRaw));
    } catch (e) {
      log(`ERROR loading model: ${e.message}`, "bad");
      els.loadStatus.textContent = `Load failed: ${e.message}`;
    } finally { btn.disabled = false; }
  }
  $("#loadBtn").addEventListener("click", onLoadModel);

  // ----- reading a board from the page (best effort; Chess.com analysis) -----
  function pieceFromSquare(el) {
    const typeMap = { king: "k", queen: "q", rook: "r", bishop: "b", knight: "n", pawn: "p" };
    const nodes = [el, ...el.querySelectorAll("*")].slice(0, 8);
    for (const node of nodes) {
      const text = (node.textContent || "").trim();
      if (GLYPH_TO_FEN[text]) return GLYPH_TO_FEN[text];
      const hay = `${node.className?.baseVal ?? node.className ?? ""} ${node.getAttribute?.("aria-label") || ""} ${node.getAttribute?.("title") || ""} ${node.getAttribute?.("src") || ""} ${node.alt || ""}`.toLowerCase();
      let type = null, color = null;
      for (const tok of hay.split(/[^a-z]+/)) {
        if (typeMap[tok]) type = typeMap[tok];
        if (tok === "white" || tok === "w") color = "w";
        if (tok === "black" || tok === "b") color = "b";
      }
      if (type && color) return color === "w" ? type.toUpperCase() : type;
      if (type && node !== el) return type; // colour unknown; caller keeps it lower-case (rare fallback)
    }
    return "";
  }
  function readBoardFromPage() {
    const squares = [...document.querySelectorAll("[data-square]")]
      .filter(el => /^[a-h][1-8]$/.test(el.dataset.square || ""));
    if (squares.length < 32) {
      log(`page board read failed: only ${squares.length} [data-square] elements found (page layout changed?). Paste the FEN instead.`, "bad");
      return null;
    }
    const board = Array.from({ length: 8 }, () => Array(8).fill(""));
    let pieces = 0;
    for (const el of squares) {
      const f = el.dataset.square.charCodeAt(0) - 97, r = 8 - Number(el.dataset.square[1]);
      const piece = pieceFromSquare(el);
      board[r][f] = piece;
      if (piece) pieces++;
    }
    if (pieces < 2) { log("page board read found no pieces — paste the FEN instead.", "bad"); return null; }
    const placement = board.map(row => {
      let out = "", empty = 0;
      for (const p of row) { if (!p) empty++; else { if (empty) { out += empty; empty = 0; } out += p; } }
      return out + (empty || "");
    }).join("/");
    // Castling from home-square occupancy (best effort); en passant/ clocks reset.
    const at = (f, r) => board[r][f];
    let castling = "";
    if (at(4, 7) === "K" && at(7, 7) === "R") castling += "K";
    if (at(4, 7) === "K" && at(0, 7) === "R") castling += "Q";
    if (at(4, 0) === "k" && at(7, 0) === "r") castling += "k";
    if (at(4, 0) === "k" && at(0, 0) === "r") castling += "q";
    const fen = `${placement} ${$("#pageTurn").value} ${castling || "-"} - 0 1`;
    log(`read ${pieces} pieces from the page board. Check the FEN below before trusting it.`, "ok");
    return fen;
  }

  // ----- spitting out moves (read-only: nothing is played for you) ------------
  async function spitOutMoves() {
    if (!state.session || state.busy) return;
    state.busy = true; els.suggestBtn.disabled = true;
    try {
      const fen = state.currentFen;
      const { planes, flipped } = encodeFen(fen);
      const game = await syncGameToFen();
      const legal = game ? game.moves({ verbose: true }) : null;  // [{from,to,promotion,san,...}]
      const selfRating = state.meta.profiles[els.profile.value]?.rating ?? 1000;
      const cs = catForRating(selfRating), co = catForRating(Number(els.oppRating.value || selfRating));
      const { Tensor } = state.ort;
      const out = await state.session.run({
        boards: new Tensor("float32", planes, [1, 18, 8, 8]),
        elo_self: new Tensor("int64", new BigInt64Array([BigInt(cs)]), [1]),
        elo_oppo: new Tensor("int64", new BigInt64Array([BigInt(co)]), [1]),
      });
      const policy = out.policy.data;
      let entries;
      if (legal && legal.length) {
        const logits = legal.map(m => {
          const uci = m.from + m.to + (m.promotion || "");
          const canonical = flipped ? mirrorUci(uci) : uci;
          return { uci, san: m.san, logit: policy[state.moveIndex.get(canonical) ?? -1] ?? -1e9 };
        }).filter(e => Number.isFinite(e.logit));
        const max = Math.max(...logits.map(e => e.logit));
        const exps = logits.map(e => Math.exp(e.logit - max));
        const sum = exps.reduce((a, b) => a + b, 0) || 1;
        entries = logits.map((e, i) => ({ ...e, prob: exps[i] / sum })).sort((a, b) => b.prob - a.prob).slice(0, 5);
      } else {
        const idx = Array.from({ length: state.moves.length }, (_, i) => i).sort((a, b) => policy[b] - policy[a]).slice(0, 5);
        entries = idx.map(i => {
          const canonical = state.moves[i];
          return { uci: flipped ? mirrorUci(canonical) : canonical, san: "", prob: null };
        });
        log("warning: legal-move list unavailable (chess.js not synced) — top moves are unmasked and may include illegal moves.", "bad");
      }
      state.highlight = new Set(entries.flatMap(e => [e.uci.slice(0, 2), e.uci.slice(2, 4)]));
      renderBoard();
      const turn = turnOf(fen) === "w" ? "White" : "Black";
      els.topMoves.innerHTML = entries.map(e => {
        const pct = e.prob == null ? "" : ` — ${(100 * e.prob).toFixed(1)}%`;
        const bar = e.prob == null ? "" : `<span class="bar" style="width:${Math.round(90 * e.prob)}px"></span>`;
        return `<li><strong>${e.san || e.uci}</strong> <span style="color:#9d917d">(${e.uci})</span>${pct}${bar}</li>`;
      }).join("");
      log(`${turn} to move — clone's top moves listed above. (Nothing was played for you.)`, "ok");
      log(`position read: ${fen}`);
    } catch (e) {
      log(`ERROR: ${e.message}`, "bad");
    } finally {
      state.busy = false;
      els.suggestBtn.disabled = !state.session;
    }
  }
  els.suggestBtn.addEventListener("click", spitOutMoves);

  // ----- demo board interaction (YOUR moves on the panel board only) ----------
  els.board.addEventListener("click", async ev => {
    const btn = ev.target.closest("button[data-square]");
    if (!btn || state.busy) return;
    const sq = btn.dataset.square;
    const board = parseFenBoard(state.currentFen);
    const f = sq.charCodeAt(0) - 97, r = 8 - Number(sq[1]);
    const piece = board[r][f];
    const turn = turnOf(state.currentFen);
    const ownPiece = piece && (turn === "w" ? piece === piece.toUpperCase() : piece === piece.toLowerCase());
    if (!state.selected) {
      if (ownPiece) { state.selected = sq; renderBoard(); }
      return;
    }
    if (state.selected === sq) { state.selected = null; renderBoard(); return; }
    const from = state.selected; state.selected = null;
    const game = await syncGameToFen();
    if (!game) { log("demo clicks need chess.js — paste/edit the FEN instead.", "bad"); renderBoard(); return; }
    const result = game.move({ from, to: sq, promotion: "q" });
    if (result) {
      state.currentFen = game.fen();
      state.highlight.clear(); renderBoard();
      log(`your demo move: ${result.san} — press “Read board + spit out moves” for the clone's replies.`);
    } else {
      log(`${from}${sq} is not a legal move for ${turn === "w" ? "White" : "Black"} here.`);
      if (ownPiece) state.selected = sq;
      state.highlight.clear(); renderBoard();
    }
  });

  $("#resetBtn").addEventListener("click", async () => {
    state.game = null;
    if (await loadChess()) { try { state.game = new state.ChessCtor(); } catch { /* keep null */ } }
    setCurrentFen(state.game ? state.game.fen() : START_FEN, "demo reset");
  });
  $("#applyFenBtn").addEventListener("click", () => {
    const fen = els.fenInput.value.trim();
    if (!/^[^\s]+\s+[wb]\s/.test(fen)) { log("That does not look like a FEN (need placement + side to move).", "bad"); return; }
    setCurrentFen(fen, "pasted FEN");
  });
  $("#readPageBtn").addEventListener("click", () => {
    const fen = readBoardFromPage();
    if (fen) setCurrentFen(fen, "read from page");
  });

  // ----- toggle + init ----------------------------------------------------------
  $("#toggle").addEventListener("click", () => { els.panel.hidden = !els.panel.hidden; });
  if (isChessCom) $("#modelUrl").value = "";
  els.fenInput.value = START_FEN;
  renderBoard();
  loadChess(); // background; failures are logged when first needed
  log("ready. Load your model.onnx, set the position, then “Read board + spit out moves”.");
  if (isChessCom) log("Chess.com analysis page detected: live-game pages are intentionally not supported. Use this in analysis (or on the demo board) and play moves yourself.");
})();

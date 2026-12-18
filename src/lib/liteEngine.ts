/**
 * Tiny dependency-free fallback engine (material + piece-square-ish eval, depth-2 alpha-beta
 * with capture quiescence). Used only when neither the trained model nor Stockfish files are
 * reachable, e.g. when just index.html is hosted. `strength` 0..1 adds human-like noise.
 */
import { Chess, type Move } from "chess.js";

const VAL: Record<string, number> = { p: 100, n: 320, b: 330, r: 500, q: 900, k: 0 };

function evaluate(chess: Chess): number {
  // score from the point of view of the side to move
  let s = 0;
  const board = chess.board();
  for (let r = 0; r < 8; r++) {
    for (let f = 0; f < 8; f++) {
      const p = board[r][f];
      if (!p) continue;
      const centre = 3.5 - Math.max(Math.abs(f - 3.5), Math.abs(r - 3.5));
      let v = VAL[p.type] + (p.type === "n" || p.type === "b" ? centre * 8 : p.type === "p" ? centre * 3 : 0);
      if (p.type === "p") v += (p.color === "w" ? 7 - r : r) * 4; // advance pawns
      s += p.color === chess.turn() ? v : -v;
    }
  }
  return s;
}

function order(moves: Move[]): Move[] {
  return moves.sort((a, b) => score(b) - score(a));
  function score(m: Move) {
    return (m.captured ? 10 * VAL[m.captured] - VAL[m.piece] : 0) + (m.promotion ? 800 : 0) + (m.san.includes("+") ? 50 : 0);
  }
}

function quiesce(chess: Chess, alpha: number, beta: number, depth: number): number {
  const stand = evaluate(chess);
  if (depth === 0) return stand;
  if (stand >= beta) return beta;
  alpha = Math.max(alpha, stand);
  for (const m of order(chess.moves({ verbose: true }).filter((x) => x.captured))) {
    chess.move(m);
    const sc = -quiesce(chess, -beta, -alpha, depth - 1);
    chess.undo();
    if (sc >= beta) return beta;
    alpha = Math.max(alpha, sc);
  }
  return alpha;
}

function search(chess: Chess, depth: number, alpha: number, beta: number): number {
  if (chess.isCheckmate()) return -100000 - depth;
  if (chess.isDraw()) return 0;
  if (depth === 0) return quiesce(chess, alpha, beta, 3);
  for (const m of order(chess.moves({ verbose: true }))) {
    chess.move(m);
    const sc = -search(chess, depth - 1, -beta, -alpha);
    chess.undo();
    if (sc >= beta) return beta;
    alpha = Math.max(alpha, sc);
  }
  return alpha;
}

export async function liteMove(fen: string, strength = 0.5): Promise<{ uci: string; san: string; candidates: { uci: string; san: string; p: number }[] }> {
  const chess = new Chess(fen);
  const moves = chess.moves({ verbose: true });
  const scored: { m: Move; s: number }[] = [];
  for (const m of order(moves)) {
    chess.move(m);
    scored.push({ m, s: -search(chess, 1, -1e6, 1e6) });
    chess.undo();
    await new Promise((r) => setTimeout(r)); // keep the UI responsive
  }
  // softmax over centipawns; weaker => hotter
  const temp = 25 + (1 - strength) * 220;
  const best = Math.max(...scored.map((x) => x.s));
  const w = scored.map((x) => Math.exp((x.s - best) / temp));
  const z = w.reduce((a, b) => a + b, 0);
  const probs = w.map((x) => x / z);
  let r = Math.random();
  let pick = 0;
  for (let i = 0; i < probs.length; i++) {
    r -= probs[i];
    if (r <= 0) {
      pick = i;
      break;
    }
  }
  const cands = scored
    .map((x, i) => ({ uci: x.m.from + x.m.to + (x.m.promotion ?? ""), san: x.m.san, p: probs[i] }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 5);
  const m = scored[pick].m;
  return { uci: m.from + m.to + (m.promotion ?? ""), san: m.san, candidates: cands };
}

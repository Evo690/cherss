import { Chess } from "chess.js";
import type { LegalMove, MaiaModel } from "./maia";
import { argmax, sampleIndex, softmax, uciOf } from "./maia";
import { liteMove } from "./liteEngine";
import type { Stockfish } from "./stockfish";
import type { Candidate, GameRecord, GameReview, Thought } from "./types";

export const legalOf = (c: Chess): LegalMove[] => c.moves({ verbose: true }) as unknown as LegalMove[];

export function applyUci(c: Chess, uci: string) {
  return c.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci.length > 4 ? uci[4] : undefined });
}

export function sanOf(fen: string, uci: string): string {
  try {
    return applyUci(new Chess(fen), uci).san;
  } catch {
    return uci;
  }
}

export function pieceCount(fen: string): number {
  return (fen.split(" ")[0].match(/[a-zA-Z]/g) ?? []).length;
}

export function gameOutcome(c: Chess): { over: boolean; winner?: "w" | "b"; reason: string } {
  if (c.isCheckmate()) return { over: true, winner: c.turn() === "w" ? "b" : "w", reason: "checkmate" };
  if (c.isStalemate()) return { over: true, reason: "stalemate" };
  if (c.isThreefoldRepetition()) return { over: true, reason: "threefold repetition" };
  if (c.isInsufficientMaterial()) return { over: true, reason: "insufficient material" };
  if (c.isDrawByFiftyMoves()) return { over: true, reason: "50-move rule" };
  return { over: false, reason: "" };
}

// ----------------------------------------------------------------------------------------
// Bot move selection
// ----------------------------------------------------------------------------------------
export interface BotConfig {
  engine: "clone" | "stockfish" | "lite";
  maia: MaiaModel | null;
  sf: Stockfish | null;
  catSelf: number;
  catOppo: number;
  temperature: number; // 0 = always the most likely move
  sfElo: number;
}

export async function chooseMove(fen: string, cfg: BotConfig): Promise<Thought> {
  const t0 = performance.now();
  const chess = new Chess(fen);
  const legal = legalOf(chess);

  if (cfg.engine === "clone" && cfg.maia) {
    const [pred] = await cfg.maia.predict([{ fen, legal, catSelf: cfg.catSelf, catOppo: cfg.catOppo }]);
    const base = softmax(pred.logits, 1);
    const pick = cfg.temperature <= 0.05 ? argmax(pred.logits) : sampleIndex(softmax(pred.logits, cfg.temperature));
    const order = [...base.keys()].sort((a, b) => base[b] - base[a]).slice(0, 5);
    const candidates: Candidate[] = order.map((i) => ({ uci: pred.ucis[i], san: sanOf(fen, pred.ucis[i]), p: base[i] }));
    return { uci: pred.ucis[pick], san: sanOf(fen, pred.ucis[pick]), candidates, winProb: pred.winProb, source: "clone", ms: performance.now() - t0 };
  }

  if (cfg.engine === "stockfish" && cfg.sf) {
    await cfg.sf.setStrength(cfg.sfElo);
    const weak = cfg.sfElo < 1320;
    const res = await cfg.sf.analyse(fen, weak ? { depth: 1 + Math.floor(Math.max(0, cfg.sfElo - 400) / 400) } : { movetime: 150 });
    const candidates = res.lines.map((l) => ({ uci: l.pv[0], san: sanOf(fen, l.pv[0]), p: 1 }));
    return { uci: res.bestmove, san: sanOf(fen, res.bestmove), candidates, source: "stockfish", ms: performance.now() - t0 };
  }

  const r = await liteMove(fen, Math.min(1, Math.max(0, (cfg.sfElo - 400) / 1600)));
  return { uci: r.uci, san: r.san, candidates: r.candidates, source: "lite", ms: performance.now() - t0 };
}

// ----------------------------------------------------------------------------------------
// Rating maths
// ----------------------------------------------------------------------------------------
export function performance_(score: number, games: number, opp: number) {
  // Laplace-smoothed so 100% / 0% do not give infinity.
  const s = (score + 0.5) / (games + 1);
  const toElo = (x: number) => 400 * Math.log10(x / (1 - x));
  const sd = Math.sqrt((s * (1 - s)) / Math.max(1, games));
  const lo = Math.max(0.01, s - 1.96 * sd);
  const hi = Math.min(0.99, s + 1.96 * sd);
  return { rating: opp + toElo(s), low: opp + toElo(lo), high: opp + toElo(hi) };
}

/** Bot rating estimated from the human's results against it. */
export function botRatingFromRecords(recs: GameRecord[]) {
  if (!recs.length) return null;
  // the bot scored (1 - user's score) against opponents rated userRating
  const avgOpp = recs.reduce((a, r) => a + r.userRating, 0) / recs.length;
  const botScore = recs.reduce((a, r) => a + (r.result === "loss" ? 1 : r.result === "draw" ? 0.5 : 0), 0);
  return { ...performance_(botScore, recs.length, avgOpp), games: recs.length, score: botScore };
}

// ----------------------------------------------------------------------------------------
// Persistence
// ----------------------------------------------------------------------------------------
const KEY = "player-clone:games:v1";
export const loadRecords = (): GameRecord[] => {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? "[]");
  } catch {
    return [];
  }
};
export const saveRecords = (r: GameRecord[]) => localStorage.setItem(KEY, JSON.stringify(r.slice(-200)));

// ----------------------------------------------------------------------------------------
// Stockfish game review (average centipawn loss + blunder counts)
// ----------------------------------------------------------------------------------------
export async function reviewGame(sans: string[], sf: Stockfish, onProgress?: (done: number, total: number) => void): Promise<GameReview> {
  await sf.setOptions({ UCI_LimitStrength: false, "Skill Level": 20 });
  const chess = new Chess();
  const fens = [chess.fen()];
  for (const s of sans) {
    chess.move(s);
    fens.push(chess.fen());
  }
  const finalOver = new Chess(fens[fens.length - 1]);
  // e[i] = engine eval (cp) for the side to move at position i
  const e: number[] = [];
  for (let i = 0; i < fens.length; i++) {
    const c = new Chess(fens[i]);
    if (c.isCheckmate()) e.push(-1000);
    else if (c.isDraw() || c.isStalemate()) e.push(0);
    else e.push((await sf.analyse(fens[i], { depth: 9 })).lines[0]?.cp ?? 0);
    onProgress?.(i + 1, fens.length);
  }
  void finalOver;
  const losses = sans.map((_, i) => Math.max(0, Math.min(1000, e[i] + e[i + 1])));
  const side = (par: number) => {
    const l = losses.filter((_, i) => i % 2 === par);
    return {
      acpl: l.length ? l.reduce((a, b) => a + b, 0) / l.length : 0,
      c: {
        moves: l.length,
        inaccuracy: l.filter((x) => x >= 50 && x < 100).length,
        mistake: l.filter((x) => x >= 100 && x < 200).length,
        blunder: l.filter((x) => x >= 200).length,
      },
    };
  };
  const w = side(0);
  const b = side(1);
  return { acpl: { white: w.acpl, black: b.acpl }, counts: { white: w.c, black: b.c }, losses };
}

export { uciOf };

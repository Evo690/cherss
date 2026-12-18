/**
 * Browser-side Maia-2 inference.
 *
 * `encode()` is a TypeScript port of scripts/common.py::board_to_planes and MUST stay
 * bit-identical to it (tests/encoder_parity.ts checks this against Python fixtures).
 */
import type * as OrtNS from "onnxruntime-web";
import type { ModelMeta } from "./types";

type Ort = typeof OrtNS;

export interface LegalMove {
  from: string;
  to: string;
  promotion?: string;
  flags: string;
}

export const N_PLANES = 18;
export const PLANE_SIZE = N_PLANES * 64;
const PIECE_IDX: Record<string, number> = { p: 0, n: 1, b: 2, r: 3, q: 4, k: 5 };

export const uciOf = (m: { from: string; to: string; promotion?: string }) => m.from + m.to + (m.promotion ?? "");

export function mirrorSquare(sq: string): string {
  return sq[0] + String(9 - Number(sq[1]));
}
export function mirrorUci(u: string): string {
  return mirrorSquare(u.slice(0, 2)) + mirrorSquare(u.slice(2, 4)) + u.slice(4);
}

/** Same buckets as Maia-2: <1100, 1100-1199 ... 1900-1999, >=2000 (11 classes). */
export function eloCategory(elo: number): number {
  if (elo < 1100) return 0;
  if (elo >= 2000) return 10;
  return 1 + Math.floor((elo - 1100) / 100);
}

/** Position -> 18x8x8 planes from the side-to-move's point of view (Black positions are mirrored). */
export function encode(fen: string, legal: LegalMove[]): { planes: Float32Array; flipped: boolean } {
  const [placement, turn, castling] = fen.split(" ");
  const flipped = turn === "b";
  const planes = new Float32Array(PLANE_SIZE);

  const rows = placement.split("/"); // rank 8 first
  for (let i = 0; i < 8; i++) {
    const rank = 7 - i;
    let file = 0;
    for (const ch of rows[i]) {
      if (ch >= "1" && ch <= "8") {
        file += Number(ch);
        continue;
      }
      const isWhite = ch === ch.toUpperCase();
      const mine = flipped ? !isWhite : isWhite; // "white" = side to move after canonicalisation
      const r = flipped ? 7 - rank : rank;
      planes[((mine ? 0 : 6) + PIECE_IDX[ch.toLowerCase()]) * 64 + r * 8 + file] = 1;
      file++;
    }
  }
  planes.fill(1, 12 * 64, 13 * 64); // side-to-move plane (always 1 once canonical)

  const [K, Q, k, q] = flipped ? ["k", "q", "K", "Q"] : ["K", "Q", "k", "q"];
  [K, Q, k, q].forEach((c, i) => {
    if (castling.includes(c)) planes.fill(1, (13 + i) * 64, (14 + i) * 64);
  });

  // en-passant plane: only when a legal e.p. capture exists (python-chess `fen()` convention)
  const ep = legal.find((m) => m.flags.includes("e"));
  if (ep) {
    const file = ep.to.charCodeAt(0) - 97;
    const rank = Number(ep.to[1]) - 1;
    planes[17 * 64 + (flipped ? 7 - rank : rank) * 8 + file] = 1;
  }
  return { planes, flipped };
}

export interface PosQuery {
  fen: string;
  legal: LegalMove[];
  catSelf: number;
  catOppo: number;
}
export interface PosPred {
  ucis: string[]; // legal moves, real-board orientation
  logits: Float32Array; // aligned with ucis
  winProb: number; // for the side to move (value head), 0..1
}

export function softmax(logits: ArrayLike<number>, temperature = 1): Float64Array {
  const t = Math.max(temperature, 1e-3);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i] / t);
  const out = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    out[i] = Math.exp(logits[i] / t - max);
    sum += out[i];
  }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

export function sampleIndex(probs: ArrayLike<number>): number {
  let r = Math.random();
  for (let i = 0; i < probs.length; i++) {
    r -= probs[i];
    if (r <= 0) return i;
  }
  return probs.length - 1;
}

export function argmax(a: ArrayLike<number>): number {
  let b = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i;
  return b;
}

// ---------------------------------------------------------------------------------------
// ONNX Runtime Web is loaded at runtime (not bundled) so index.html stays small. It is served
// from ./ort/ next to the page, with a CDN fallback for when only index.html is hosted.
// ---------------------------------------------------------------------------------------
const ORT_VERSION = "1.31.1";
let ortPromise: Promise<Ort> | null = null;
export function loadOrt(): Promise<Ort> {
  if (ortPromise) return ortPromise;
  ortPromise = (async () => {
    const bases = [new URL("ort/", document.baseURI).href, `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`];
    let lastErr: unknown;
    for (const base of bases) {
      try {
        const mod = (await import(/* @vite-ignore */ base + "ort.wasm.min.mjs")) as Ort;
        mod.env.wasm.wasmPaths = base;
        mod.env.wasm.numThreads = 1; // GitHub Pages has no cross-origin isolation -> single thread
        return mod;
      } catch (e) {
        lastErr = e;
      }
    }
    ortPromise = null;
    throw new Error("Could not load onnxruntime-web: " + String(lastErr));
  })();
  return ortPromise;
}

export class MaiaModel {
  private vocab: Map<string, number>;
  constructor(
    public meta: ModelMeta,
    private session: OrtNS.InferenceSession,
    private ort: Ort,
  ) {
    this.vocab = new Map(meta.moves.map((m, i) => [m, i]));
  }

  /** chess.com-style rating -> Maia Elo bucket (same shift that was used for training). */
  ratingToCat(rating: number) {
    return eloCategory(rating + this.meta.eloShift);
  }

  async predict(queries: PosQuery[]): Promise<PosPred[]> {
    const B = queries.length;
    const boards = new Float32Array(B * PLANE_SIZE);
    const es = new BigInt64Array(B);
    const eo = new BigInt64Array(B);
    const idx: number[][] = [];
    const ucis: string[][] = [];
    queries.forEach((q, b) => {
      const { planes, flipped } = encode(q.fen, q.legal);
      boards.set(planes, b * PLANE_SIZE);
      es[b] = BigInt(q.catSelf);
      eo[b] = BigInt(q.catOppo);
      const u = q.legal.map(uciOf);
      ucis.push(u);
      idx.push(u.map((m) => this.vocab.get(flipped ? mirrorUci(m) : m) ?? -1));
    });
    const { Tensor } = this.ort;
    const out = await this.session.run({
      boards: new Tensor("float32", boards, [B, N_PLANES, 8, 8]),
      elo_self: new Tensor("int64", es, [B]),
      elo_oppo: new Tensor("int64", eo, [B]),
    });
    const policy = out.policy.data as Float32Array;
    const value = out.value.data as Float32Array;
    const V = policy.length / B;
    return queries.map((_, b) => ({
      ucis: ucis[b],
      logits: Float32Array.from(idx[b], (i) => (i < 0 ? -1e9 : policy[b * V + i])),
      winProb: Math.min(1, Math.max(0, value[b] / 2 + 0.5)),
    }));
  }

  /** Re-runs the exporter's self-test positions; verifies the TS encoder + ONNX file agree with PyTorch. */
  async selfTest(chessFactory: (fen: string) => { moves: (o: { verbose: true }) => LegalMove[] }) {
    let ok = 0;
    const cases = this.meta.selftest ?? [];
    for (const c of cases) {
      const legal = chessFactory(c.fen).moves({ verbose: true });
      const [pred] = await this.predict([{ fen: c.fen, legal, catSelf: c.catSelf, catOppo: c.catOppo }]);
      if (ucisTop(pred) === c.top[0][0]) ok++;
    }
    return { ok, total: cases.length };
  }
}

function ucisTop(p: PosPred) {
  return p.ucis[argmax(p.logits)];
}

export async function loadMaia(src: { metaUrl: string; modelUrl: string } | { metaFile: File; modelFile: File }, onStatus?: (s: string) => void): Promise<MaiaModel> {
  onStatus?.("Loading runtime…");
  const ort = await loadOrt();
  let meta: ModelMeta;
  let bytes: Uint8Array;
  if ("metaUrl" in src) {
    onStatus?.("Downloading model…");
    const [m, r] = await Promise.all([fetch(src.metaUrl), fetch(src.modelUrl)]);
    if (!m.ok || !r.ok) throw new Error("model files not found");
    meta = (await m.json()) as ModelMeta;
    bytes = new Uint8Array(await r.arrayBuffer());
    if (bytes.length < 1e5) throw new Error("model file looks truncated (Git LFS pointer?)");
  } else {
    meta = JSON.parse(await src.metaFile.text()) as ModelMeta;
    bytes = new Uint8Array(await src.modelFile.arrayBuffer());
  }
  onStatus?.("Initialising network…");
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  return new MaiaModel(meta, session, ort);
}

/**
 * Checks that the browser encoder (src/lib/maia.ts) produces exactly the tensors and legal-move
 * labels that the Python pipeline (scripts/common.py, verified against maia2) produces.
 *
 *   python scripts/test_encoding.py        # writes tests/encoder_fixtures.json
 *   npx tsx tests/encoder_parity.ts
 */
import { readFileSync } from "node:fs";
import { Chess } from "chess.js";
import { encode, mirrorUci, uciOf, type LegalMove } from "../src/lib/maia";

interface Fixture {
  fen: string;
  flipped: boolean;
  ones: number[];
  legal: string[];
}
const fixtures: Fixture[] = JSON.parse(readFileSync(new URL("./encoder_fixtures.json", import.meta.url), "utf8"));

let bad = 0;
for (const f of fixtures) {
  const c = new Chess(f.fen);
  const legal = c.moves({ verbose: true }) as unknown as LegalMove[];
  const { planes, flipped } = encode(f.fen, legal);
  const ones: number[] = [];
  planes.forEach((v, i) => v !== 0 && ones.push(i));
  const jsLegal = legal.map((m) => (flipped ? mirrorUci(uciOf(m)) : uciOf(m))).sort();
  const sameOnes = ones.length === f.ones.length && ones.every((v, i) => v === f.ones[i]);
  const sameLegal = jsLegal.length === f.legal.length && jsLegal.every((v, i) => v === [...f.legal].sort()[i]);
  if (flipped !== f.flipped || !sameOnes || !sameLegal) {
    if (bad++ < 5) console.error("MISMATCH", f.fen, { flipped, sameOnes, sameLegal });
  }
}
if (bad) {
  console.error(`${bad} / ${fixtures.length} positions differ`);
  process.exit(1);
}
console.log(`OK - TypeScript encoder matches Python on ${fixtures.length} positions (planes + legal-move labels)`);

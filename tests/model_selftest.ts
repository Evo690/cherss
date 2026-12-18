/**
 * End-to-end check of the browser inference stack, run in Node:
 *   shipped ORT-web loader + wasm (public/ort)  +  public/model/model.onnx  +  TypeScript encoder
 * must reproduce the top moves PyTorch/onnxruntime-python produced at export time (meta.json -> selftest).
 *
 *   npx tsx tests/model_selftest.ts
 */
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";
import { Chess } from "chess.js";
import { MaiaModel, softmax, type LegalMove } from "../src/lib/maia";
import type { ModelMeta } from "../src/lib/types";

const ortDir = resolve("public/ort") + "/";
const ort = await import(pathToFileURL(ortDir + "ort.wasm.min.mjs").href);
ort.env.wasm.wasmPaths = pathToFileURL(ortDir).href;
ort.env.wasm.numThreads = 1;

const meta = JSON.parse(readFileSync("public/model/meta.json", "utf8")) as ModelMeta;
const session = await ort.InferenceSession.create(new Uint8Array(readFileSync("public/model/model.onnx")), { executionProviders: ["wasm"] });
const model = new MaiaModel(meta, session, ort);

const t0 = performance.now();
const { ok, total } = await model.selfTest((fen) => new Chess(fen) as unknown as { moves: (o: { verbose: true }) => LegalMove[] });
console.log(`self-test top-1 agreement with PyTorch export: ${ok}/${total}  (${((performance.now() - t0) / total).toFixed(0)} ms / position)`);

// show what the clone plays from the start position (as White, bullet-rated)
const c = new Chess();
const legal = c.moves({ verbose: true }) as unknown as LegalMove[];
const [p] = await model.predict([{ fen: c.fen(), legal, catSelf: model.ratingToCat(meta.profiles[meta.defaultProfile].rating), catOppo: model.ratingToCat(1000) }]);
const probs = softmax(p.logits, 1);
const top = [...probs.keys()].sort((a, b) => probs[b] - probs[a]).slice(0, 5);
console.log("opening move distribution:", top.map((i) => `${p.ucis[i]} ${(probs[i] * 100).toFixed(0)}%`).join(", "), "| win prob", p.winProb.toFixed(2));
if (ok < total - 1) {
  console.error("FAIL: browser stack disagrees with Python");
  process.exit(1);
}

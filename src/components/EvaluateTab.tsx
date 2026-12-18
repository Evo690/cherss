import { useEffect, useRef, useState } from "react";
import { Chess } from "chess.js";
import type { Engines } from "../hooks/useEngines";
import { botRatingFromRecords, legalOf, pieceCount, saveRecords } from "../lib/game";
import { softmax, uciOf } from "../lib/maia";
import type { GameRecord, HeldoutGame } from "../lib/types";
import { cn } from "../utils/cn";
import { Bar, Btn, Card, Pill, Stat, pct } from "./ui";

interface Row {
  game: number;
  moveNo: number;
  ply: number;
  san: string;
  rank: number;
  p: number;
  legalCount: number;
  top: { san: string; p: number }[];
  phase: "opening" | "middlegame" | "endgame";
}

interface Summary {
  n: number;
  top1: number;
  top3: number;
  top5: number;
  ppl: number;
  randomTop1: number;
  phases: Record<string, { n: number; top1: number }>;
  perGame: Record<number, { n: number; top1: number }>;
  ms: number;
}

interface Report {
  generatedAt: string;
  heldoutGames: number;
  heldoutPositions: number;
  trainPositions: number;
  baseModel: string;
  base: { top1: number; top3: number; top5: number; perplexity: number; by_phase: Record<string, { n: number; top1?: number }> };
  finetuned: { top1: number; top3: number; top5: number; perplexity: number; by_phase: Record<string, { n: number; top1?: number }> };
  strength?: Record<string, { n: number; acpl: number; inaccuracy: number; mistake: number; blunder: number } | number>;
}

type Strength = { n: number; acpl: number; inaccuracy: number; mistake: number; blunder: number };

export default function EvaluateTab({ eng, records, setRecords }: { eng: Engines; records: GameRecord[]; setRecords: (r: GameRecord[]) => void }) {
  const [games, setGames] = useState<HeldoutGame[] | null>(null);
  const [rows, setRows] = useState<Row[]>([]);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [progress, setProgress] = useState<[number, number] | null>(null);
  const [open, setOpen] = useState<number | null>(null);
  const [report, setReport] = useState<Report | null>(null);
  const [err, setErr] = useState("");
  const cancel = useRef(false);

  useEffect(() => {
    fetch("data/heldout.json")
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((j) => setGames(j.games as HeldoutGame[]))
      .catch(() => setGames(null));
    fetch("data/eval_report.json")
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((j) => setReport(j as Report))
      .catch(() => setReport(null));
  }, []);

  const run = async () => {
    if (!eng.maia || !games) return;
    cancel.current = false;
    setErr("");
    setRows([]);
    setSummary(null);
    const maia = eng.maia;
    // 1. collect the positions where the player was to move
    const jobs: { game: number; fen: string; legal: ReturnType<typeof legalOf>; actual: string; san: string; ply: number; moveNo: number; catSelf: number; catOppo: number }[] = [];
    games.forEach((g, gi) => {
      const c = new Chess();
      const me = g.color === "white" ? "w" : "b";
      g.moves.forEach((san, ply) => {
        if (c.turn() === me) {
          const fen = c.fen();
          const legal = legalOf(c);
          const mv = c.move(san);
          jobs.push({ game: gi, fen, legal, actual: uciOf(mv), san, ply, moveNo: Math.floor(ply / 2) + 1, catSelf: maia.ratingToCat(g.playerRating), catOppo: maia.ratingToCat(g.opponent.rating) });
        } else c.move(san);
      });
    });
    // 2. run the network in small batches (keeps the page responsive)
    const t0 = performance.now();
    const out: Row[] = [];
    const B = 16;
    setProgress([0, jobs.length]);
    try {
      for (let i = 0; i < jobs.length; i += B) {
        if (cancel.current) break;
        const chunk = jobs.slice(i, i + B);
        const preds = await maia.predict(chunk.map((j) => ({ fen: j.fen, legal: j.legal, catSelf: j.catSelf, catOppo: j.catOppo })));
        chunk.forEach((j, k) => {
          const pr = preds[k];
          const probs = softmax(pr.logits, 1);
          const ai = pr.ucis.indexOf(j.actual);
          const order = [...probs.keys()].sort((a, b) => probs[b] - probs[a]);
          const sanOf = (u: string) => {
            const cc = new Chess(j.fen);
            try {
              return cc.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] }).san;
            } catch {
              return u;
            }
          };
          const n = pieceCount(j.fen);
          out.push({
            game: j.game,
            moveNo: j.moveNo,
            ply: j.ply,
            san: j.san,
            rank: order.indexOf(ai) + 1,
            p: probs[ai],
            legalCount: pr.ucis.length,
            top: order.slice(0, 3).map((o) => ({ san: sanOf(pr.ucis[o]), p: probs[o] })),
            phase: j.ply < 20 ? "opening" : n <= 14 ? "endgame" : "middlegame",
          });
        });
        setProgress([Math.min(i + B, jobs.length), jobs.length]);
        await new Promise((r) => setTimeout(r));
      }
    } catch (e) {
      setErr((e as Error).message);
    }
    setRows(out);
    setProgress(null);
    if (!out.length) return;
    const phases: Summary["phases"] = {};
    const perGame: Summary["perGame"] = {};
    for (const r of out) {
      (phases[r.phase] ??= { n: 0, top1: 0 }).n++;
      phases[r.phase].top1 += r.rank === 1 ? 1 : 0;
      (perGame[r.game] ??= { n: 0, top1: 0 }).n++;
      perGame[r.game].top1 += r.rank === 1 ? 1 : 0;
    }
    for (const v of [...Object.values(phases), ...Object.values(perGame)]) v.top1 /= v.n;
    setSummary({
      n: out.length,
      top1: out.filter((r) => r.rank <= 1).length / out.length,
      top3: out.filter((r) => r.rank <= 3).length / out.length,
      top5: out.filter((r) => r.rank <= 5).length / out.length,
      ppl: Math.exp(-out.reduce((a, r) => a + Math.log(Math.max(r.p, 1e-9)), 0) / out.length),
      randomTop1: out.reduce((a, r) => a + 1 / r.legalCount, 0) / out.length,
      phases,
      perGame,
      ms: performance.now() - t0,
    });
  };

  const meta = eng.maia?.meta;
  const bot = botRatingFromRecords(records);
  const tr = meta?.training;

  return (
    <div className="grid gap-6">
      {/* ---------------- model card ---------------- */}
      <Card title="Model" right={eng.selfTest && <Pill tone={eng.selfTest.ok === eng.selfTest.total ? "good" : "warn"}>browser ↔ PyTorch self-test {eng.selfTest.ok}/{eng.selfTest.total}</Pill>}>
        {meta ? (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <Stat label="Base network" value={meta.baseModel.replace(/^Maia-2 \((.*)\)$/, "Maia-2 · $1")} sub={`${(meta.params / 1e6).toFixed(1)}M params · ${meta.quantized ? "int8" : "fp32"} · ${(meta.sizeBytes / 1e6).toFixed(0)} MB`} />
            <Stat label="Fine-tuned on" value={tr?.finetuned ? `${((tr.trainPositions ?? 0) / 1000).toFixed(1)}k moves` : "— (stock)"} sub={tr?.finetuned ? `${meta.username} · ${tr.device ?? ""} ${tr.trainSeconds ? Math.round(tr.trainSeconds / 60) + " min" : ""}` : "no player data"} />
            <Stat
              label="Validation top-1"
              value={tr?.valFinetuned ? pct(tr.valFinetuned.top1) : "–"}
              sub={tr?.valBase ? `stock Maia-2: ${pct(tr.valBase.top1)}` : undefined}
              tone={tr?.valFinetuned && tr.valBase && tr.valFinetuned.top1 > tr.valBase.top1 ? "good" : undefined}
            />
            <Stat label="Validation perplexity" value={tr?.valFinetuned ? tr.valFinetuned.perplexity.toFixed(2) : "–"} sub={tr?.valBase ? `stock Maia-2: ${tr.valBase.perplexity.toFixed(2)} (lower is better)` : undefined} />
          </div>
        ) : (
          <p className="text-sm text-parch-300">No model loaded yet. Train one with the Colab notebook (Train tab) and put <code className="rounded bg-ink-900 px-1">model.onnx</code> + <code className="rounded bg-ink-900 px-1">meta.json</code> in <code className="rounded bg-ink-900 px-1">public/model/</code>, or load them from disk with the banner at the top.</p>
        )}
      </Card>

      {/* ---------------- held-out run ---------------- */}
      <Card
        title="Held-out games · does it move like them?"
        right={
          progress ? (
            <Btn onClick={() => (cancel.current = true)}>Stop</Btn>
          ) : (
            <Btn variant="primary" onClick={run} disabled={!eng.maia || !games}>▶ Run on {games ? games.length : 0} unseen games</Btn>
          )
        }
      >
        <p className="mb-3 text-sm text-parch-300">
          These are the player's most recent games, removed before training. For every position where the player had to move, the bot predicts their move; we count how often it picks the move they really played.
          {games && <span className="text-parch-500"> ({games.length} games, ≈{games.reduce((a, g) => a + Math.ceil(g.moves.length / 2), 0)} candidate positions)</span>}
        </p>
        {!games && <p className="text-sm text-amber-200">data/heldout.json not found — run <code>scripts/prepare_dataset.py</code>.</p>}
        {err && <p className="text-sm text-crimson-400">{err}</p>}
        {progress && (
          <div className="mb-3">
            <Bar value={progress[0]} max={progress[1]} />
            <div className="mt-1 text-xs text-parch-500">{progress[0]} / {progress[1]} positions</div>
          </div>
        )}
        {summary && (
          <>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <Stat label="Top-1 match" value={pct(summary.top1)} sub={`random legal move: ${pct(summary.randomTop1)}`} tone="good" />
              <Stat label="Top-3 match" value={pct(summary.top3)} sub="real move among bot's 3 favourites" />
              <Stat label="Top-5 match" value={pct(summary.top5)} />
              <Stat label="Perplexity" value={summary.ppl.toFixed(2)} sub={`effective # of moves it's torn between · ${(summary.ms / 1000).toFixed(0)}s`} />
            </div>
            <div className="mt-4 grid gap-4 md:grid-cols-3">
              {(["opening", "middlegame", "endgame"] as const).map((p) => (
                <div key={p} className="rounded-xl border border-ink-600/70 bg-ink-900/50 p-3">
                  <div className="flex justify-between text-xs text-parch-500">
                    <span className="uppercase tracking-wider">{p}</span>
                    <span>{summary.phases[p]?.n ?? 0} moves</span>
                  </div>
                  <div className="mt-1 text-xl font-semibold tabular-nums">{summary.phases[p] ? pct(summary.phases[p].top1) : "–"}</div>
                  <Bar className="mt-2" value={summary.phases[p]?.top1 ?? 0} />
                </div>
              ))}
            </div>
            <ul className="mt-4 divide-y divide-ink-600/60 rounded-xl border border-ink-600/70 bg-ink-900/40">
              {games!.map((g, gi) => {
                const s = summary.perGame[gi];
                if (!s) return null;
                const gr = rows.filter((r) => r.game === gi);
                return (
                  <li key={g.id}>
                    <button onClick={() => setOpen(open === gi ? null : gi)} className="grid w-full grid-cols-[5.5rem_1fr_4rem_4rem] items-center gap-3 px-3 py-2 text-left text-sm hover:bg-ink-700/40">
                      <span className="text-xs text-parch-500">{new Date(g.endTime * 1000).toLocaleDateString()}</span>
                      <span className="truncate">
                        <i className={cn("mr-1.5 inline-block h-2.5 w-2.5 rounded-sm ring-1 ring-parch-500", g.color === "white" ? "bg-parch-100" : "bg-ink-950")} /> vs {g.opponent.name} <span className="text-parch-500">({g.opponent.rating}) · {g.timeClass}</span>
                      </span>
                      <span className={cn("text-xs", g.playerResult === "win" ? "text-emerald-400" : g.playerResult === "timeout" || g.playerResult === "resigned" || g.playerResult === "checkmated" ? "text-crimson-400" : "text-amber-300")}>{g.playerResult}</span>
                      <span className="text-right font-semibold tabular-nums">{pct(s.top1, 0)}</span>
                    </button>
                    {open === gi && (
                      <div className="flex flex-wrap gap-1 border-t border-ink-600/60 bg-ink-950/50 p-3">
                        {gr.map((r) => (
                          <span
                            key={r.ply}
                            title={`Move ${r.moveNo}: played ${r.san} (bot rank ${r.rank}, ${pct(r.p, 0)}). Bot's picks: ${r.top.map((t) => `${t.san} ${pct(t.p, 0)}`).join(", ")}`}
                            className={cn("cursor-help rounded px-1.5 py-0.5 font-mono text-[11px]", r.rank === 1 ? "bg-emerald-500/20 text-emerald-300" : r.rank <= 3 ? "bg-amber-400/15 text-amber-200" : "bg-crimson-500/15 text-crimson-400")}
                          >
                            {r.moveNo}.{r.san}
                          </span>
                        ))}
                        <a href={g.url} target="_blank" rel="noreferrer" className="ml-auto text-xs text-crimson-400 hover:underline">open on chess.com ↗</a>
                        <div className="w-full pt-1 text-[11px] text-parch-500">
                          <span className="text-emerald-300">■</span> bot's #1 pick · <span className="text-amber-200">■</span> in its top 3 · <span className="text-crimson-400">■</span> surprised the bot — hover for details
                        </div>
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          </>
        )}
      </Card>

      {/* ---------------- offline report ---------------- */}
      {report && (
        <Card title="Offline report (scripts/evaluate.py, incl. Stockfish check)" right={<Pill>{new Date(report.generatedAt).toLocaleString()}</Pill>}>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-left text-[11px] uppercase tracking-wider text-parch-500">
                <tr><th className="py-1 pr-4">held-out ({report.heldoutPositions} moves)</th><th>top-1</th><th>top-3</th><th>top-5</th><th>perplexity</th></tr>
              </thead>
              <tbody className="tabular-nums">
                {([["Stock " + report.baseModel, report.base], ["Fine-tuned clone", report.finetuned]] as const).map(([name, r], i) => (
                  <tr key={name} className={cn("border-t border-ink-600/60", i === 1 && "font-semibold text-emerald-300")}>
                    <td className="py-1.5 pr-4">{name}</td><td>{pct(r.top1)}</td><td>{pct(r.top3)}</td><td>{pct(r.top5)}</td><td>{r.perplexity.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {report.strength && (
            <div className="mt-5">
              <h4 className="mb-1 text-sm font-semibold">Same strength? Stockfish's verdict on the moves <span className="font-normal text-parch-500">(depth {String(report.strength.depth)}, {String((report.strength.player as Strength).n)} positions, bot sampled at T={String(report.strength.temperature)})</span></h4>
              <p className="mb-2 text-xs text-parch-500">Lower centipawn loss = stronger. If the sampled bot matches the real player's numbers, it plays at their level.</p>
              <table className="w-full text-sm">
                <thead className="text-left text-[11px] uppercase tracking-wider text-parch-500">
                  <tr><th className="py-1 pr-4">who</th><th>avg cp loss</th><th>inaccuracies</th><th>mistakes</th><th>blunders</th></tr>
                </thead>
                <tbody className="tabular-nums">
                  {([["player", "Real player (held-out games)"], ["bot_sampled", "Clone (sampled)"], ["bot_best_guess", "Clone (top guess)"], ["base_sampled", "Stock Maia-2 (sampled)"]] as const).map(([k, label]) => {
                    const v = report.strength![k] as Strength | undefined;
                    return v ? (
                      <tr key={k} className={cn("border-t border-ink-600/60", k === "player" && "text-parch-100", k === "bot_sampled" && "font-semibold text-emerald-300")}>
                        <td className="py-1.5 pr-4">{label}</td><td>{v.acpl.toFixed(0)}</td><td>{pct(v.inaccuracy)}</td><td>{pct(v.mistake)}</td><td>{pct(v.blunder)}</td>
                      </tr>
                    ) : null;
                  })}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      )}

      {/* ---------------- your results ---------------- */}
      <Card title="You vs. the bot · estimated bot rating" right={records.length > 0 && <Btn onClick={() => { saveRecords([]); setRecords([]); }}>Clear</Btn>}>
        {bot ? (
          <>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <Stat label="Games" value={bot.games} sub={`bot scored ${bot.score} / ${bot.games}`} />
              <Stat label="Bot performance rating" value={Math.round(bot.rating)} sub={`95% range ≈ ${Math.round(bot.low)}–${Math.round(bot.high)} (needs ≥ 20 games)`} tone="good" />
              <Stat label="Your wins" value={records.filter((r) => r.result === "win").length} />
              <Stat label="Your losses / draws" value={`${records.filter((r) => r.result === "loss").length} / ${records.filter((r) => r.result === "draw").length}`} />
            </div>
            <p className="mt-2 text-xs text-parch-500">Rating = your entered rating + Elo-formula adjustment from the bot's score. Compare it with the player's real rating (see Train tab) to judge "same rating".</p>
            <ul className="mt-3 max-h-56 divide-y divide-ink-600/60 overflow-y-auto text-sm scroll-thin">
              {[...records].reverse().slice(0, 30).map((r) => (
                <li key={r.id} className="flex items-center justify-between gap-3 py-1.5">
                  <span className="text-xs text-parch-500">{new Date(r.date).toLocaleString()}</span>
                  <span className="flex-1 truncate"><i className={cn("mr-1.5 inline-block h-2.5 w-2.5 rounded-sm ring-1 ring-parch-500", r.userColor === "white" ? "bg-parch-100" : "bg-ink-950")} /> {r.botLabel}</span>
                  {r.review && <span className="text-xs text-parch-500">ACPL you {r.review.acpl[r.userColor].toFixed(0)} · bot {r.review.acpl[r.userColor === "white" ? "black" : "white"].toFixed(0)}</span>}
                  <span className={cn("w-24 text-right", r.result === "win" ? "text-emerald-400" : r.result === "loss" ? "text-crimson-400" : "text-amber-300")}>{r.result} · {r.reason}</span>
                </li>
              ))}
            </ul>
          </>
        ) : (
          <p className="text-sm text-parch-500">Play a few games on the Play tab. Results are stored in your browser and turned into a Elo performance estimate for the bot.</p>
        )}
      </Card>
    </div>
  );
}

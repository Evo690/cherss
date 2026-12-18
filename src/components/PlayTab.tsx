import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { Chess, type Square } from "chess.js";
import { Chessboard } from "react-chessboard";
import type { Engines } from "../hooks/useEngines";
import { applyUci, chooseMove, gameOutcome, reviewGame, type BotConfig } from "../lib/game";
import type { GameRecord, Thought } from "../lib/types";
import { cn } from "../utils/cn";
import { Bar, Btn, Card, Pill, Segmented, pct } from "./ui";

interface Props {
  eng: Engines;
  onRecord: (r: GameRecord) => void;
  onReview: (id: string, review: GameRecord["review"]) => void;
  records: GameRecord[];
}

type Engine = "clone" | "stockfish" | "lite";
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const PIECES: Record<string, string> = { q: "♛", r: "♜", b: "♝", n: "♞" };

export default function PlayTab({ eng, onRecord, onReview, records }: Props) {
  const [chess] = useState(() => new Chess());
  const [, bump] = useReducer((x: number) => x + 1, 0);
  const version = chess.history().length;

  const [userColor, setUserColor] = useState<"white" | "black">("white");
  const [engine, setEngine] = useState<Engine>("clone");
  const [profile, setProfile] = useState<string>("");
  const [temperature, setTemperature] = useState(1.0); // 1.0 = sample from the model's real distribution
  const [userRating, setUserRating] = useState(1000);
  const [sfElo, setSfElo] = useState(1200);
  const [selected, setSelected] = useState<string | null>(null);
  const [promo, setPromo] = useState<{ from: string; to: string } | null>(null);
  const [thinking, setThinking] = useState(false);
  const [thought, setThought] = useState<Thought | null>(null);
  const [lastMove, setLastMove] = useState<{ from: string; to: string } | null>(null);
  const [outcome, setOutcome] = useState<{ text: string; result: GameRecord["result"]; reason: string; id: string } | null>(null);
  const [peek, setPeek] = useState(false);
  const [error, setError] = useState("");
  const [reviewing, setReviewing] = useState<[number, number] | null>(null);
  const gameId = useRef(0);
  const busy = useRef(false);

  // pick sensible defaults once engines are known
  useEffect(() => {
    if (eng.maia && !profile) setProfile(eng.maia.meta.defaultProfile);
    if (eng.maia) setEngine("clone");
    else if (eng.sfStatus === "ready") setEngine("stockfish");
    else if (eng.maiaStatus !== "loading" && eng.maiaStatus !== "idle") setEngine(eng.sf ? "stockfish" : "lite");
  }, [eng.maia, eng.sf, eng.sfStatus, eng.maiaStatus, profile]);

  const meta = eng.maia?.meta;
  const botRating = meta && profile ? meta.profiles[profile]?.rating : undefined;
  const effective: Engine = engine === "clone" && !eng.maia ? (eng.sf ? "stockfish" : "lite") : engine === "stockfish" && !eng.sf ? "lite" : engine;

  const cfgRef = useRef<BotConfig>(null as unknown as BotConfig);
  cfgRef.current = {
    engine: effective,
    maia: eng.maia,
    sf: eng.sf,
    catSelf: eng.maia && botRating ? eng.maia.ratingToCat(botRating) : 0,
    catOppo: eng.maia ? eng.maia.ratingToCat(userRating) : 0,
    temperature,
    sfElo,
  };

  const botTurn = userColor === "white" ? "b" : "w";
  const userTurn = chess.turn() === userColor[0];

  const finish = useCallback(() => {
    const o = gameOutcome(chess);
    if (!o.over) return false;
    const userWon = o.winner === userColor[0];
    const result: GameRecord["result"] = o.winner ? (userWon ? "win" : "loss") : "draw";
    const text = o.winner ? `${o.winner === "w" ? "White" : "Black"} wins by ${o.reason}` : `Draw by ${o.reason}`;
    const id = `${Date.now()}`;
    setOutcome({ text, result, reason: o.reason, id });
    onRecord({
      id,
      date: Date.now(),
      userColor,
      result,
      reason: o.reason,
      plies: chess.history().length,
      sans: chess.history(),
      userRating,
      botLabel: effective === "clone" ? `clone (${profile}${botRating ? " " + botRating : ""}) T=${temperature}` : effective === "stockfish" ? `Stockfish ~${sfElo}` : `lite ~${sfElo}`,
      engine: effective,
    });
    return true;
  }, [chess, userColor, userRating, effective, profile, botRating, temperature, sfElo, onRecord]);

  // ---- bot's turn -------------------------------------------------------------------
  useEffect(() => {
    if (outcome || chess.turn() !== botTurn || busy.current || chess.isGameOver()) return;
    if (eng.maiaStatus === "loading" && engine === "clone") return; // wait for the net
    busy.current = true;
    setThinking(true);
    const id = gameId.current;
    (async () => {
      try {
        const [th] = await Promise.all([chooseMove(chess.fen(), cfgRef.current), sleep(380)]);
        if (id !== gameId.current) return;
        const mv = applyUci(chess, th.uci);
        setThought(th);
        setLastMove({ from: mv.from, to: mv.to });
        finish();
      } catch (e) {
        if (id === gameId.current) setError((e as Error).message);
      } finally {
        if (id === gameId.current) {
          // a stale search (after "New game"/resign) must not clobber the new game's state
          busy.current = false;
          setThinking(false);
          bump();
        }
      }
    })();
  }, [version, botTurn, outcome, chess, eng.maiaStatus, engine, finish]);

  const newGame = (color: "white" | "black" | "random") => {
    gameId.current++;
    busy.current = false;
    chess.reset();
    const c = color === "random" ? (Math.random() < 0.5 ? "white" : "black") : color;
    setUserColor(c);
    setOutcome(null);
    setThought(null);
    setLastMove(null);
    setSelected(null);
    setPromo(null);
    setThinking(false);
    setError("");
    bump();
  };

  const playUser = (from: string, to: string, promotion?: string) => {
    try {
      const mv = chess.move({ from, to, promotion });
      setLastMove({ from: mv.from, to: mv.to });
      setSelected(null);
      setPromo(null);
      finish();
      bump();
      return true;
    } catch {
      return false;
    }
  };

  const tryMove = (from: string, to: string): boolean => {
    if (outcome || thinking || !userTurn) return false;
    const cands = chess.moves({ square: from as Square, verbose: true }).filter((m) => m.to === to);
    if (!cands.length) return false;
    if (cands[0].promotion) {
      setPromo({ from, to });
      return false;
    }
    return playUser(from, to);
  };

  const onSquareClick = (square: string) => {
    if (outcome || thinking || !userTurn) return;
    if (selected && selected !== square && tryMove(selected, square)) return;
    const piece = chess.get(square as Square);
    setSelected(piece && piece.color === userColor[0] && square !== selected ? square : null);
  };

  const takeBack = () => {
    if (thinking || !chess.history().length) return;
    gameId.current++;
    const n = chess.turn() === userColor[0] ? 2 : 1;
    for (let i = 0; i < n && chess.history().length; i++) chess.undo();
    const h = chess.history({ verbose: true });
    setLastMove(h.length ? { from: h[h.length - 1].from, to: h[h.length - 1].to } : null);
    setOutcome(null);
    setSelected(null);
    bump();
  };

  const resign = () => {
    if (outcome || !chess.history().length) return;
    gameId.current++;
    const id = `${Date.now()}`;
    setOutcome({ text: "You resigned", result: "loss", reason: "resignation", id });
    onRecord({ id, date: Date.now(), userColor, result: "loss", reason: "resignation", plies: chess.history().length, sans: chess.history(), userRating, botLabel: `${effective} (${profile})`, engine: effective });
    setThinking(false);
    busy.current = false;
  };

  const analyse = async () => {
    if (!eng.sf || !outcome) return;
    setReviewing([0, 1]);
    try {
      const rv = await reviewGame(chess.history(), eng.sf, (d, t) => setReviewing([d, t]));
      onReview(outcome.id, rv);
    } finally {
      setReviewing(null);
    }
  };

  const copyPgn = () => {
    const c = new Chess();
    c.setHeader("White", userColor === "white" ? "You" : "PlayerClone");
    c.setHeader("Black", userColor === "black" ? "You" : "PlayerClone");
    chess.history().forEach((s) => c.move(s));
    navigator.clipboard?.writeText(c.pgn());
  };

  // ---- board decorations --------------------------------------------------------------
  const squareStyles = useMemo(() => {
    const s: Record<string, React.CSSProperties> = {};
    if (lastMove) {
      s[lastMove.from] = { background: "rgba(255, 196, 61, .38)" };
      s[lastMove.to] = { background: "rgba(255, 196, 61, .5)" };
    }
    if (chess.isCheck()) {
      const king = chess.board().flat().find((p) => p && p.type === "k" && p.color === chess.turn());
      if (king) s[king.square] = { background: "radial-gradient(circle, rgba(224,57,62,.85) 0%, rgba(224,57,62,0) 70%)" };
    }
    if (selected) {
      s[selected] = { background: "rgba(224, 57, 62, .55)" };
      for (const m of chess.moves({ square: selected as Square, verbose: true })) {
        s[m.to] = {
          ...s[m.to],
          background: m.captured ? "radial-gradient(circle, transparent 58%, rgba(0,0,0,.35) 60%)" : "radial-gradient(circle, rgba(0,0,0,.3) 20%, transparent 23%)",
        };
      }
    }
    return s;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lastMove, selected, version, chess]);

  const arrows = peek && thought ? thought.candidates.slice(0, 3).map((c, i) => ({ startSquare: c.uci.slice(0, 2), endSquare: c.uci.slice(2, 4), color: ["#e0393e", "#f59e0b", "#94a3b8"][i] })) : [];
  const history = chess.history();
  const rows = Array.from({ length: Math.ceil(history.length / 2) }, (_, i) => [history[2 * i], history[2 * i + 1]]);
  const review = records.find((r) => r.id === outcome?.id)?.review;
  const botName = meta ? meta.username : "uchihamadara_169";

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,660px)_minmax(0,1fr)]">
      {/* ------------------------- board ------------------------- */}
      <div className="mx-auto w-full max-w-[660px]">
        <div className="mb-2 flex items-center justify-between px-1 text-sm">
          <div className="flex items-center gap-2">
            <span className="grid h-7 w-7 place-items-center rounded-full bg-crimson-500/15 text-crimson-400 ring-1 ring-crimson-500/40">☯</span>
            <div>
              <div className="font-semibold leading-tight">{botName} <span className="font-normal text-parch-500">· clone</span></div>
              <div className="text-xs text-parch-500">
                {effective === "clone" ? `${profile || "…"} ${botRating ?? ""}` : effective === "stockfish" ? `Stockfish ~${sfElo}` : `built-in lite engine`}
              </div>
            </div>
          </div>
          <div className="flex items-center gap-2 text-parch-300">
            {thinking && (
              <span className="flex items-center gap-1 text-xs text-parch-500">
                thinking <i className="think-dot h-1 w-1 rounded-full bg-crimson-400" /><i className="think-dot h-1 w-1 rounded-full bg-crimson-400" /><i className="think-dot h-1 w-1 rounded-full bg-crimson-400" />
              </span>
            )}
            {thought?.winProb !== undefined && effective === "clone" && <Pill>bot sees itself at {pct(chess.turn() === botTurn ? thought.winProb : 1 - thought.winProb, 0)}</Pill>}
          </div>
        </div>

        <div className="relative overflow-hidden rounded-xl shadow-2xl shadow-black/50 ring-1 ring-ink-600">
          <Chessboard
            options={{
              id: "play",
              position: chess.fen(),
              boardOrientation: userColor,
              allowDragging: !outcome && !thinking && userTurn,
              onPieceDrop: ({ sourceSquare, targetSquare }) => (targetSquare ? tryMove(sourceSquare, targetSquare) : false),
              onSquareClick: ({ square }) => onSquareClick(square),
              squareStyles,
              arrows,
              lightSquareStyle: { backgroundColor: "#e8dcc6" },
              darkSquareStyle: { backgroundColor: "#a45f57" },
              animationDurationInMs: 180,
              allowDrawingArrows: true,
              clearArrowsOnClick: true,
            }}
          />
          {promo && (
            <div className="absolute inset-0 z-10 grid place-items-center bg-black/60 backdrop-blur-[2px]">
              <div className="rounded-xl border border-ink-600 bg-ink-800 p-4 text-center">
                <div className="mb-2 text-sm text-parch-300">Promote to</div>
                <div className="flex gap-2">
                  {(["q", "r", "b", "n"] as const).map((p) => (
                    <button key={p} onClick={() => playUser(promo.from, promo.to, p)} className="grid h-14 w-14 place-items-center rounded-lg bg-parch-100 text-4xl text-ink-900 hover:bg-white">
                      {PIECES[p]}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>

        <div className="mt-2 flex items-center justify-between px-1 text-sm">
          <div className="font-semibold">You <span className="font-normal text-parch-500">· {userRating}</span></div>
          <div className="text-xs text-parch-500">{outcome ? "Game over" : userTurn ? "Your move" : thinking ? "Bot is thinking" : "Waiting…"}</div>
        </div>

        {outcome && (
          <div className={cn("mt-3 rounded-xl border p-4", outcome.result === "win" ? "border-emerald-500/40 bg-emerald-500/10" : outcome.result === "loss" ? "border-crimson-500/40 bg-crimson-500/10" : "border-amber-400/40 bg-amber-400/10")}>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="text-lg font-semibold">{outcome.result === "win" ? "You won!" : outcome.result === "loss" ? "The clone wins" : "Draw"}</div>
                <div className="text-sm text-parch-300">{outcome.text} · saved to your record</div>
              </div>
              <div className="flex gap-2">
                <Btn variant="ghost" onClick={analyse} disabled={!eng.sf || !!reviewing || !!review}>
                  {reviewing ? `Analysing ${reviewing[0]}/${reviewing[1]}…` : review ? "Analysed ✓" : "Analyse with Stockfish"}
                </Btn>
                <Btn variant="primary" onClick={() => newGame(userColor)}>Play again</Btn>
              </div>
            </div>
            {review && (
              <div className="mt-3 grid grid-cols-2 gap-3 text-sm">
                {(["white", "black"] as const).map((c) => (
                  <div key={c} className="rounded-lg bg-ink-900/60 p-3">
                    <div className="text-xs text-parch-500">{c === userColor ? "You" : "Clone"} ({c})</div>
                    <div className="text-xl font-semibold tabular-nums">{review.acpl[c].toFixed(0)} <span className="text-xs font-normal text-parch-500">avg centipawn loss</span></div>
                    <div className="text-xs text-parch-300">
                      {review.counts[c].inaccuracy} inaccuracies · {review.counts[c].mistake} mistakes · {review.counts[c].blunder} blunders
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
        {error && <div className="mt-3 rounded-lg border border-crimson-500/40 bg-crimson-500/10 p-3 text-sm text-crimson-400">Engine error: {error}</div>}
      </div>

      {/* ------------------------- side panel ------------------------- */}
      <div className="flex min-w-0 flex-col gap-4">
        <Card title="Game">
          <div className="grid grid-cols-3 gap-2">
            <Btn variant="primary" onClick={() => newGame("white")}>♔ As White</Btn>
            <Btn variant="primary" onClick={() => newGame("black")}>♚ As Black</Btn>
            <Btn onClick={() => newGame("random")}>Random side</Btn>
          </div>
          <div className="mt-2 grid grid-cols-4 gap-2">
            <Btn onClick={takeBack} disabled={thinking || !history.length}>↶ Undo</Btn>
            <Btn variant="danger" onClick={resign} disabled={!!outcome || !history.length}>Resign</Btn>
            <Btn onClick={() => setUserColor((c) => (c === "white" ? "black" : "white"))}>⇅ Flip</Btn>
            <Btn onClick={copyPgn} disabled={!history.length}>PGN</Btn>
          </div>
        </Card>

        <Card title="Opponent">
          <div className="space-y-3 text-sm">
            <Segmented<Engine>
              value={effective}
              onChange={setEngine}
              options={[
                { value: "clone", label: "Player clone", disabled: !eng.maia, hint: "Maia-2 fine-tuned on the player's games" },
                { value: "stockfish", label: "Stockfish", disabled: !eng.sf },
                { value: "lite", label: "Lite" },
              ]}
            />
            {effective === "clone" && meta && (
              <>
                <label className="block">
                  <span className="mb-1 block text-xs text-parch-500">Rating profile the bot imitates</span>
                  <Segmented
                    value={profile}
                    onChange={setProfile}
                    options={Object.entries(meta.profiles)
                      .sort((a, b) => b[1].positions - a[1].positions)
                      .map(([k, v]) => ({ value: k, label: `${k} ${v.rating}`, hint: `${v.games} training games` }))}
                  />
                  {profile && meta.profiles[profile] && meta.profiles[profile].games < 200 && (
                    <span className="mt-1 block text-[11px] text-amber-200">
                      Only {meta.profiles[profile].games} training games at this time control, so the bot falls back to generic Maia-2 behaviour at that rating. Use the top profile for the most faithful clone.
                    </span>
                  )}
                </label>
                <label className="block">
                  <span className="mb-1 flex justify-between text-xs text-parch-500">
                    <span>Temperature — {temperature <= 0.05 ? "always its top guess" : temperature < 0.9 ? "mostly its top guesses" : "plays like the real distribution"}</span>
                    <b className="text-parch-100">{temperature.toFixed(2)}</b>
                  </span>
                  <input type="range" min={0} max={1.5} step={0.05} value={temperature} onChange={(e) => setTemperature(+e.target.value)} className="w-full" />
                </label>
              </>
            )}
            {effective !== "clone" && (
              <label className="block">
                <span className="mb-1 flex justify-between text-xs text-parch-500">
                  <span>{effective === "stockfish" ? "Stockfish strength (Elo)" : "Lite engine strength"}</span>
                  <b className="text-parch-100">{sfElo}</b>
                </span>
                <input type="range" min={400} max={2400} step={50} value={sfElo} onChange={(e) => setSfElo(+e.target.value)} className="w-full" />
              </label>
            )}
            <label className="flex items-center justify-between gap-3">
              <span className="text-xs text-parch-500">Your rating (conditions the bot, used for strength estimate)</span>
              <input type="number" min={300} max={2800} value={userRating} onChange={(e) => setUserRating(Math.max(100, +e.target.value || 1000))} className="w-20 rounded-md border border-ink-600 bg-ink-900 px-2 py-1 text-right tabular-nums" />
            </label>
            <label className="flex items-center gap-2 text-xs text-parch-300">
              <input type="checkbox" checked={peek} onChange={(e) => setPeek(e.target.checked)} className="accent-[#e0393e]" />
              Draw the bot's top-3 candidate moves on the board after it moves
            </label>
          </div>
        </Card>

        <Card title="What the bot considered" right={thought && <Pill>{thought.source} · {thought.ms.toFixed(0)} ms</Pill>}>
          {thought ? (
            <ul className="space-y-1.5">
              {thought.candidates.map((c) => (
                <li key={c.uci} className="grid grid-cols-[3.5rem_1fr_3rem] items-center gap-2 text-sm">
                  <span className={cn("font-mono", c.uci === thought.uci && "font-bold text-crimson-400")}>{c.san}</span>
                  <Bar value={thought.source === "clone" || thought.source === "lite" ? c.p : 0.0} color={c.uci === thought.uci ? "bg-crimson-500" : "bg-parch-500/60"} />
                  <span className="text-right text-xs tabular-nums text-parch-300">{thought.source === "stockfish" ? "" : pct(c.p, 0)}</span>
                </li>
              ))}
              <li className="pt-1 text-xs text-parch-500">
                Played <b className="text-parch-100">{thought.san}</b>
                {thought.source === "clone" && " — percentages are the model's estimate of how likely the real player is to choose each move."}
              </li>
            </ul>
          ) : (
            <p className="text-sm text-parch-500">Make a move — the bot's top candidates and their probabilities appear here.</p>
          )}
        </Card>

        <Card title={`Moves${history.length ? ` · ${Math.ceil(history.length / 2)}` : ""}`}>
          <div className="scroll-thin max-h-48 overflow-y-auto font-mono text-sm">
            {rows.length === 0 && <p className="font-sans text-parch-500">No moves yet.</p>}
            <div className="grid grid-cols-[2rem_1fr_1fr] gap-x-2 gap-y-0.5">
              {rows.map((r, i) => (
                <div key={i} className="contents">
                  <span className="text-parch-500">{i + 1}.</span>
                  <span>{r[0]}</span>
                  <span>{r[1] ?? ""}</span>
                </div>
              ))}
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
}

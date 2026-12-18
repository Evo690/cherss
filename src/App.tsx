import { useCallback, useRef, useState } from "react";
import EvaluateTab from "./components/EvaluateTab";
import PlayTab from "./components/PlayTab";
import TrainTab from "./components/TrainTab";
import { Pill } from "./components/ui";
import { useEngines, type Status } from "./hooks/useEngines";
import { loadRecords, saveRecords } from "./lib/game";
import type { GameRecord } from "./lib/types";
import { cn } from "./utils/cn";

type Tab = "play" | "evaluate" | "train";
const TABS: { id: Tab; label: string }[] = [
  { id: "play", label: "Play" },
  { id: "evaluate", label: "Evaluate" },
  { id: "train", label: "Train" },
];

const tone = (s: Status) => (s === "ready" ? "good" : s === "loading" || s === "idle" ? "neutral" : s === "missing" ? "warn" : "bad");

export default function App() {
  const [tab, setTab] = useState<Tab>("play");
  const eng = useEngines();
  const [records, setRecordsState] = useState<GameRecord[]>(loadRecords);
  const metaRef = useRef<HTMLInputElement>(null);
  const modelRef = useRef<HTMLInputElement>(null);

  const setRecords = useCallback((r: GameRecord[]) => setRecordsState(r), []);
  const onRecord = useCallback((r: GameRecord) => {
    setRecordsState((prev) => {
      const next = [...prev, r];
      saveRecords(next);
      return next;
    });
  }, []);
  const onReview = useCallback((id: string, review: GameRecord["review"]) => {
    setRecordsState((prev) => {
      const next = prev.map((r) => (r.id === id ? { ...r, review } : r));
      saveRecords(next);
      return next;
    });
  }, []);

  const pickFiles = () => {
    const meta = metaRef.current?.files?.[0];
    const model = modelRef.current?.files?.[0];
    if (meta && model) void eng.loadFiles(meta, model);
  };

  return (
    <div className="mx-auto min-h-screen max-w-[1280px] px-4 pb-16 pt-5 sm:px-6">
      <header className="mb-6 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="relative grid h-11 w-11 place-items-center rounded-full bg-crimson-500 shadow-lg shadow-crimson-500/30">
            <div className="absolute h-3.5 w-3.5 rounded-full bg-ink-950" />
            {[0, 120, 240].map((a) => (
              <i key={a} className="absolute h-2 w-2 rounded-full bg-ink-950" style={{ transform: `rotate(${a}deg) translateY(-12px)` }} />
            ))}
          </div>
          <div>
            <h1 className="text-xl font-semibold leading-tight tracking-tight">Player Clone Chess Bot</h1>
            <p className="text-xs text-parch-500">Maia-2 fine-tuned on <a className="text-parch-300 underline decoration-ink-600 underline-offset-2 hover:text-white" href="https://www.chess.com/member/uchihamadara_169" target="_blank" rel="noreferrer">uchihamadara_169</a>'s games</p>
          </div>
        </div>

        <nav className="flex rounded-xl border border-ink-600 bg-ink-900/80 p-1">
          {TABS.map((t) => (
            <button key={t.id} onClick={() => setTab(t.id)} className={cn("rounded-lg px-5 py-1.5 text-sm font-medium transition", tab === t.id ? "bg-crimson-500 text-white shadow" : "text-parch-300 hover:text-white")}>
              {t.label}
            </button>
          ))}
        </nav>

        <div className="flex flex-wrap items-center gap-2">
          <Pill tone={tone(eng.maiaStatus)}>
            <i className={cn("h-1.5 w-1.5 rounded-full", eng.maiaStatus === "ready" ? "bg-emerald-400" : eng.maiaStatus === "loading" ? "think-dot bg-parch-300" : "bg-amber-300")} />
            clone model: {eng.maiaStatus === "ready" ? (eng.maia?.meta.training.finetuned ? "fine-tuned" : "stock Maia-2") : eng.maiaStatus === "loading" ? eng.maiaMsg || "loading" : eng.maiaStatus}
          </Pill>
          <Pill tone={tone(eng.sfStatus)}>Stockfish: {eng.sfStatus}</Pill>
        </div>
      </header>

      {(eng.maiaStatus === "missing" || eng.maiaStatus === "error") && (
        <div className="mb-6 rounded-xl border border-amber-400/30 bg-amber-400/5 p-4 text-sm">
          <div className="font-semibold text-amber-200">{eng.maiaStatus === "error" ? "The model could not be loaded" : "No trained model is bundled with this build yet"}</div>
          <p className="mt-1 text-parch-300">
            {eng.maiaStatus === "error" ? eng.maiaMsg : "You can still play Stockfish or the lite engine. Train the clone with the Colab notebook (Train tab), commit"} {eng.maiaStatus === "missing" && <><code className="rounded bg-ink-900 px-1">public/model/model.onnx</code> + <code className="rounded bg-ink-900 px-1">meta.json</code>, or load them from disk right now:</>}
          </p>
          <div className="mt-2 flex flex-wrap items-center gap-3 text-xs text-parch-300">
            <label>meta.json <input ref={metaRef} type="file" accept=".json" onChange={pickFiles} className="ml-1 max-w-[210px] text-xs file:mr-2 file:rounded file:border-0 file:bg-ink-700 file:px-2 file:py-1 file:text-parch-100" /></label>
            <label>model.onnx <input ref={modelRef} type="file" accept=".onnx" onChange={pickFiles} className="ml-1 max-w-[210px] text-xs file:mr-2 file:rounded file:border-0 file:bg-ink-700 file:px-2 file:py-1 file:text-parch-100" /></label>
          </div>
        </div>
      )}

      {/* all tabs stay mounted so a game in progress survives tab switches */}
      <div className={cn(tab !== "play" && "hidden")}>
        <PlayTab eng={eng} onRecord={onRecord} onReview={onReview} records={records} />
      </div>
      <div className={cn(tab !== "evaluate" && "hidden")}>
        <EvaluateTab eng={eng} records={records} setRecords={setRecords} />
      </div>
      <div className={cn(tab !== "train" && "hidden")}>
        <TrainTab eng={eng} />
      </div>

      <footer className="mt-12 border-t border-ink-600/60 pt-4 text-xs text-parch-500">
        Built on <a className="underline" href="https://github.com/CSSLab/maia2" target="_blank" rel="noreferrer">Maia-2</a> (CSSLab, MIT) · <a className="underline" href="https://github.com/nmrugg/stockfish.js" target="_blank" rel="noreferrer">Stockfish.js</a> · onnxruntime-web · chess.js. Games from the public chess.com API. Not affiliated with chess.com.
      </footer>
    </div>
  );
}

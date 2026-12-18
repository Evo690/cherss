import { useCallback, useEffect, useRef, useState } from "react";
import { Chess } from "chess.js";
import { loadMaia, type MaiaModel, type LegalMove } from "../lib/maia";
import { Stockfish } from "../lib/stockfish";

export type Status = "idle" | "loading" | "ready" | "missing" | "error";

export interface Engines {
  maia: MaiaModel | null;
  maiaStatus: Status;
  maiaMsg: string;
  selfTest: { ok: number; total: number } | null;
  sf: Stockfish | null;
  sfStatus: Status;
  loadFiles: (meta: File, model: File) => Promise<void>;
}

const chessFactory = (fen: string) => new Chess(fen) as unknown as { moves: (o: { verbose: true }) => LegalMove[] };

/** Loads the fine-tuned ONNX model (./model/) and Stockfish (./engine/) in the background. */
export function useEngines(): Engines {
  const [maia, setMaia] = useState<MaiaModel | null>(null);
  const [maiaStatus, setMaiaStatus] = useState<Status>("idle");
  const [maiaMsg, setMaiaMsg] = useState("");
  const [selfTest, setSelfTest] = useState<{ ok: number; total: number } | null>(null);
  const [sf, setSf] = useState<Stockfish | null>(null);
  const [sfStatus, setSfStatus] = useState<Status>("idle");
  const started = useRef(false);

  const adopt = useCallback(async (m: MaiaModel) => {
    setMaia(m);
    setMaiaStatus("ready");
    setMaiaMsg("");
    try {
      setSelfTest(await m.selfTest(chessFactory));
    } catch {
      setSelfTest(null);
    }
  }, []);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    setMaiaStatus("loading");
    loadMaia({ metaUrl: "model/meta.json", modelUrl: "model/model.onnx" }, setMaiaMsg)
      .then(adopt)
      .catch((e: Error) => {
        const missing = /not found|JSON|Unexpected token|truncated/i.test(e.message);
        setMaiaStatus(missing ? "missing" : "error");
        setMaiaMsg(missing ? "" : e.message);
      });
    setSfStatus("loading");
    Stockfish.create()
      .then((s) => {
        setSf(s);
        setSfStatus("ready");
      })
      .catch(() => setSfStatus("missing"));
  }, [adopt]);

  const loadFiles = useCallback(
    async (meta: File, model: File) => {
      setMaiaStatus("loading");
      try {
        await adopt(await loadMaia({ metaFile: meta, modelFile: model }, setMaiaMsg));
      } catch (e) {
        setMaiaStatus("error");
        setMaiaMsg((e as Error).message);
      }
    },
    [adopt],
  );

  return { maia, maiaStatus, maiaMsg, selfTest, sf, sfStatus, loadFiles };
}

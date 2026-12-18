/** Thin promise-based UCI client around the Stockfish 19 (lite, single-thread) WASM worker. */

export interface SfLine {
  multipv: number;
  depth: number;
  cp: number; // centipawns for the side to move (mate scores are mapped to ±1000)
  mate?: number;
  pv: string[];
}
export interface SfResult {
  bestmove: string;
  lines: SfLine[];
}

const clampCp = (cp: number) => Math.max(-1000, Math.min(1000, cp));

export class Stockfish {
  private worker: Worker;
  private chain: Promise<unknown> = Promise.resolve();
  private listener: ((line: string) => void) | null = null;

  private constructor(worker: Worker) {
    this.worker = worker;
    worker.onmessage = (e: MessageEvent) => {
      const line = typeof e.data === "string" ? e.data : String(e.data?.data ?? e.data);
      this.listener?.(line);
    };
  }

  static async create(): Promise<Stockfish> {
    const url = new URL("engine/stockfish-19-lite-single.js", document.baseURI).href;
    const head = await fetch(url, { method: "HEAD" }).catch(() => null);
    if (!head || !head.ok) throw new Error("Stockfish files not found next to the page");
    const sf = new Stockfish(new Worker(url));
    const ready = (async () => {
      await sf.waitFor("uci", (l) => l === "uciok");
      await sf.waitFor("isready", (l) => l === "readyok");
    })();
    const timeout = new Promise<never>((_, rej) => setTimeout(() => rej(new Error("Stockfish did not start")), 20000));
    try {
      await Promise.race([ready, timeout]);
    } catch (e) {
      sf.terminate();
      throw e;
    }
    return sf;
  }

  private waitFor(cmd: string, done: (line: string) => boolean): Promise<void> {
    return new Promise((resolve) => {
      this.listener = (line) => {
        if (done(line)) {
          this.listener = null;
          resolve();
        }
      };
      this.worker.postMessage(cmd);
    });
  }

  private enqueue<T>(job: () => Promise<T>): Promise<T> {
    const run = this.chain.then(job, job);
    this.chain = run.catch(() => undefined);
    return run;
  }

  setOptions(opts: Record<string, string | number | boolean>) {
    return this.enqueue(async () => {
      for (const [k, v] of Object.entries(opts)) this.worker.postMessage(`setoption name ${k} value ${v}`);
      await this.waitFor("isready", (l) => l === "readyok");
    });
  }

  analyse(fen: string, o: { depth?: number; movetime?: number; multipv?: number; searchmoves?: string[] } = {}): Promise<SfResult> {
    return this.enqueue(
      () =>
        new Promise<SfResult>((resolve) => {
          const lines = new Map<number, SfLine>();
          this.listener = (line) => {
            if (line.startsWith("info") && line.includes(" score ") && line.includes(" pv ")) {
              const g = (re: RegExp) => line.match(re)?.[1];
              const mpv = Number(g(/multipv (\d+)/) ?? 1);
              const cpS = g(/score cp (-?\d+)/);
              const mateS = g(/score mate (-?\d+)/);
              const mate = mateS !== undefined ? Number(mateS) : undefined;
              const cp = mate !== undefined ? (mate > 0 ? 1000 : -1000) : clampCp(Number(cpS ?? 0));
              lines.set(mpv, { multipv: mpv, depth: Number(g(/depth (\d+)/) ?? 0), cp, mate, pv: line.split(" pv ")[1].trim().split(" ") });
            } else if (line.startsWith("bestmove")) {
              this.listener = null;
              resolve({ bestmove: line.split(" ")[1], lines: [...lines.values()].sort((a, b) => a.multipv - b.multipv) });
            }
          };
          this.worker.postMessage(`setoption name MultiPV value ${o.multipv ?? 1}`);
          this.worker.postMessage(`position fen ${fen}`);
          const sm = o.searchmoves?.length ? ` searchmoves ${o.searchmoves.join(" ")}` : "";
          this.worker.postMessage(`go ${o.movetime ? `movetime ${o.movetime}` : `depth ${o.depth ?? 10}`}${sm}`);
        }),
    );
  }

  /** Make the engine weaker: UCI_Elo (>=1320) or, below that, Skill Level 0 + shallow search. */
  async setStrength(elo: number) {
    if (elo >= 1320) await this.setOptions({ UCI_LimitStrength: true, UCI_Elo: Math.min(3190, Math.round(elo)), "Skill Level": 20 });
    else await this.setOptions({ UCI_LimitStrength: false, "Skill Level": 0 });
  }

  terminate() {
    this.worker.terminate();
  }
}

import type { Engines } from "../hooks/useEngines";
import { Card, Code, Pill } from "./ui";

function colabUrl() {
  const host = location.hostname;
  const m = host.match(/^(.+)\.github\.io$/);
  const repo = location.pathname.split("/").filter(Boolean)[0];
  const slug = m && repo ? `${m[1]}/${repo}` : "YOUR_GITHUB_USER/YOUR_REPO";
  return { slug, url: `https://colab.research.google.com/github/${slug}/blob/main/notebooks/train_colab.ipynb` };
}

export default function TrainTab({ eng }: { eng: Engines }) {
  const { slug, url } = colabUrl();
  const meta = eng.maia?.meta;
  const profiles = meta ? Object.entries(meta.profiles) : [];
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <div className="grid content-start gap-6">
        <Card title="Why Maia-2 (and Stockfish for judging)">
          <div className="space-y-3 text-sm leading-relaxed text-parch-300">
            <p>
              <b className="text-parch-100">Stockfish</b> plays the <i>best</i> move. Even when you cap its Elo it fails in an un-human way (perfect tactics, then a random blunder), and it can't be taught a person's habits.
            </p>
            <p>
              <b className="text-parch-100">Maia-2</b> (CSSLab, NeurIPS 2024) is a 23M-parameter network trained on millions of human games to predict <i>which move a person of a given rating would play</i>. That is exactly the shape of the problem, so we <b className="text-parch-100">continue training it on one player's moves</b> instead of starting from scratch. It's small enough to run in your browser.
            </p>
            <p>
              Stockfish still has a job: it is the referee. It scores the moves of the real player and of the bot, so we can check the clone makes mistakes at the same rate, i.e. plays at the same <i>rating</i>, not only the same <i>style</i>.
            </p>
          </div>
        </Card>

        <Card title="Pipeline" right={<Pill>Python 3.10+</Pill>}>
          <ol className="space-y-4 text-sm text-parch-300">
            <li>
              <div className="mb-1 font-semibold text-parch-100">1 · Download the games (chess.com public API)</div>
              <Code>{`python scripts/download_games.py --user uchihamadara_169 --out data/raw`}</Code>
            </li>
            <li>
              <div className="mb-1 font-semibold text-parch-100">2 · Split by game — newest games are held out</div>
              <Code>{`python scripts/prepare_dataset.py --user uchihamadara_169 --holdout-games 25`}</Code>
            </li>
            <li>
              <div className="mb-1 font-semibold text-parch-100">3 · Fine-tune Maia-2 (auto: CUDA GPU → TPU → CPU)</div>
              <Code>{`pip install maia2 --no-deps && pip install -r requirements.txt
python scripts/finetune.py --base blitz --epochs 4          # GPU / TPU
python scripts/finetune.py --freeze trunk --max-train 30000 # slow CPU`}</Code>
            </li>
            <li>
              <div className="mb-1 font-semibold text-parch-100">4 · Evaluate on the held-out games (+ Stockfish strength check)</div>
              <Code>{`sudo apt-get install stockfish
python scripts/evaluate.py --stockfish /usr/games/stockfish`}</Code>
            </li>
            <li>
              <div className="mb-1 font-semibold text-parch-100">5 · Export for this website</div>
              <Code>{`python scripts/export_onnx.py     # -> public/model/{model.onnx,meta.json}
git add public && git commit -m "trained model" && git push`}</Code>
            </li>
          </ol>
        </Card>
      </div>

      <div className="grid content-start gap-6">
        <Card title="Train in Google Colab (free GPU / TPU / CPU)">
          <p className="mb-3 text-sm text-parch-300">
            The notebook runs all five steps, detects the hardware automatically and gives you a zip with the trained model. A free T4 GPU fine-tunes on the full ~85k moves in a few minutes.
          </p>
          <a href={url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-2 rounded-lg bg-crimson-500 px-4 py-2 text-sm font-semibold text-white hover:bg-crimson-400">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M16.9 6.6a5.4 5.4 0 0 0-3.9 1.7 5.4 5.4 0 0 0 0 7.4 5.4 5.4 0 0 0 7.5.3l-1.7-1.7a3 3 0 1 1 0-4.3l1.7-1.7a5.3 5.3 0 0 0-3.6-1.7zM7.1 6.6a5.4 5.4 0 0 0-3.6 1.7 5.4 5.4 0 0 0 0 7.4 5.4 5.4 0 0 0 7.5 0L9.300 14a3 3 0 1 1 0-4.300z" /></svg>
            Open notebook in Colab
          </a>
          <a href={url.replace("train_colab.ipynb", "colab_full_maia_speed.ipynb")} target="_blank" rel="noreferrer" className="mt-3 inline-block rounded-lg border border-parch-500/40 px-4 py-2 text-sm font-semibold text-parch-100 transition hover:border-crimson-500 hover:text-crimson-400">
            ⚡ Or the simple full-Maia speed notebook (set username, Run All)
          </a>
          <a href={`${import.meta.env.BASE_URL}model-speed-check.html`} target="_blank" rel="noreferrer" className="mt-3 inline-block rounded-lg border border-parch-500/40 px-4 py-2 text-sm font-semibold text-parch-100 transition hover:border-crimson-500 hover:text-crimson-400">
            ⏱️ Check how fast your PC runs the model in the browser
          </a>
          <div className="mt-1 text-xs text-parch-500">{slug.includes("YOUR_") ? "Replace YOUR_GITHUB_USER/YOUR_REPO after you push this repo." : `repo: ${slug}`}</div>
          <table className="mt-4 w-full text-left text-sm">
            <thead className="text-[11px] uppercase tracking-wider text-parch-500">
              <tr><th className="py-1">Runtime</th><th>~time for 4 epochs</th><th>notes</th></tr>
            </thead>
            <tbody className="divide-y divide-ink-600/60 text-parch-300">
              <tr><td className="py-1.5">GPU (T4)</td><td>3–6 min</td><td>fp16 autocast, batch 512</td></tr>
              <tr><td className="py-1.5">TPU (v5e/v6e)</td><td>3–6 min</td><td>torch_xla + bf16, fixed shapes</td></tr>
              <tr><td className="py-1.5">CPU</td><td>60–90 min</td><td>use <code>--freeze trunk --max-train 30000</code></td></tr>
            </tbody>
          </table>
        </Card>

        <Card title="Player data">
          {profiles.length ? (
            <table className="w-full text-left text-sm">
              <thead className="text-[11px] uppercase tracking-wider text-parch-500">
                <tr><th className="py-1">Time class</th><th>chess.com rating</th><th>train games</th><th>moves</th></tr>
              </thead>
              <tbody className="divide-y divide-ink-600/60 tabular-nums text-parch-300">
                {profiles.map(([k, v]) => (
                  <tr key={k}><td className="py-1.5 capitalize">{k}</td><td>{v.rating}</td><td>{v.games}</td><td>{v.positions.toLocaleString()}</td></tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="text-sm text-parch-500">Load a trained model to see which games it was fitted on.</p>
          )}
          <p className="mt-3 text-xs leading-relaxed text-parch-500">
            Only public games from <a className="text-crimson-400 hover:underline" href="https://www.chess.com/member/uchihamadara_169" target="_blank" rel="noreferrer">chess.com/member/uchihamadara_169</a> (official published-data API). Ratings are fed to the net as an input,
            shifted by +{meta?.eloShift ?? 250} to approximate the Lichess scale Maia-2 was pretrained on.
          </p>
        </Card>

        <Card title="Publish on GitHub Pages">
          <ol className="list-decimal space-y-1.5 pl-5 text-sm text-parch-300">
            <li>Push this repo to GitHub (branch <code>main</code>).</li>
            <li>Settings → Pages → Source: <b>GitHub Actions</b>.</li>
            <li>The included workflow builds the site and deploys it on every push.</li>
            <li>After training, commit <code>public/model/*</code> and <code>public/data/*</code> to update the bot.</li>
          </ol>
          <p className="mt-2 text-xs text-parch-500">The int8 model is ≈ 40 MB (GitHub's per-file limit is 100 MB). If you export fp32 (≈ 90 MB) use Git LFS or a Release asset and the "load from disk" option.</p>
        </Card>
      </div>
    </div>
  );
}

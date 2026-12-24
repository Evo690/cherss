"""Tests for colab_fast_train.py (repo-root, standalone Colab trainer).

Run:  python -m unittest tests.test_colab_fast_train -v
Needs numpy + python-chess for most tests (pip install numpy python-chess).
The end-to-end test additionally needs torch (+onnx for the export part) and
uses a tiny fake network with the Maia-2 interface, so it runs on CPU in
seconds wherever torch exists (e.g. Colab) and skips cleanly elsewhere.
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))  # for common.py parity checks

spec = importlib.util.spec_from_file_location("colab_fast_train", ROOT / "colab_fast_train.py")
cf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cf)  # must import without torch/numpy installed


class DepsMixin:
    @classmethod
    def setUpClass(cls):
        try:
            cf.ensure_deps(need_model=False, need_onnx=False, install=False)
        except SystemExit as e:
            raise unittest.SkipTest(f"numpy/python-chess not installed: {e}")
        cf.ensure_vocab()


class ConfigTests(unittest.TestCase):
    def cfg(self, argv):
        return cf.resolve_config(cf.build_parser().parse_args(argv))

    def test_preset_defaults(self):
        c = self.cfg(["--username", "Foo", "--preset", "quick"])
        self.assertEqual((c["username"], c["max_games"], c["epochs"], c["freeze"]),
                         ("foo", 300, 2, "trunk"))
        c = self.cfg(["--username", "Foo", "--preset", "full"])
        self.assertEqual((c["max_games"], c["epochs"], c["freeze"]), (0, 6, "none"))

    def test_explicit_overrides_win(self):
        c = self.cfg(["--username", "Foo", "--max-games", "7", "--time-classes", "blitz, rapid",
                      "--color", "black", "--epochs", "9", "--batch-size", "128"])
        self.assertEqual((c["max_games"], c["time_classes"], c["color"], c["epochs"], c["batch_size"]),
                         (7, ["blitz", "rapid"], "black", 9, 128))
        self.assertEqual(c["out_dir"], "output/foo_clone")

    def test_fastfull_is_full_weight_fast_recipe(self):
        c = self.cfg(["--username", "Foo", "--preset", "fastfull"])
        self.assertEqual((c["freeze"], c["epochs"], c["max_games"], c["compile"]),
                         ("none", 3, 1500, True))  # full Maia-2: nothing frozen/weakened
        c = self.cfg(["--username", "Foo", "--preset", "fastfull", "--no-compile"])
        self.assertFalse(c["compile"])

    def test_bad_inputs_fail_cleanly(self):
        for argv in (["--username", "x", "--time-classes", "hyperbullet"],
                     ["--username", "x", "--since", "2024-13-01"],
                     ["--max-games", "5"]):
            with self.assertRaises(SystemExit):
                self.cfg(argv)


class FilterSplitTests(DepsMixin, unittest.TestCase):
    def base_cfg(self, **kw):
        c = cf.resolve_config(cf.build_parser().parse_args(
            ["--username", "someone", "--time-classes", "bullet,blitz"]))
        c.update(kw)
        return c

    @staticmethod
    def rec(tc="blitz", colour="white", end=1000, rated=True, rating=900):
        me, opp = {"username": "someone", "rating": rating}, {"username": "opp", "rating": 950}
        return {"time_class": tc, "rules": "chess", "pgn": "x", "rated": rated, "end_time": end,
                colour: me, "black" if colour == "white" else "white": opp}

    def test_record_filters(self):
        cfg = self.base_cfg()
        self.assertTrue(cf.record_passes(self.rec(), cfg, "someone")[0])
        self.assertFalse(cf.record_passes(self.rec(tc="rapid"), cfg, "someone")[0])
        self.assertFalse(cf.record_passes(self.rec(colour="black"), self.base_cfg(color="white"), "someone")[0])
        self.assertFalse(cf.record_passes(self.rec(rated=False), self.base_cfg(rated_only=True), "someone")[0])
        self.assertFalse(cf.record_passes(self.rec(rating=500), self.base_cfg(min_player_rating=800), "someone")[0])

    def test_game_limit_newest_and_oldest(self):
        recs = [dict(self.rec(end=i)) for i in range(100)]
        got = cf.apply_game_limit(recs, self.base_cfg(max_games=5, game_selection="newest"))
        self.assertEqual([r["end_time"] for r in got], [95, 96, 97, 98, 99])
        got = cf.apply_game_limit(recs, self.base_cfg(max_games=3, game_selection="oldest"))
        self.assertEqual([r["end_time"] for r in got], [0, 1, 2])
        got = cf.apply_game_limit(recs, self.base_cfg(max_games=5, game_selection="random", seed=3))
        self.assertEqual(len(got), 5)
        self.assertEqual([r["end_time"] for r in got], sorted(r["end_time"] for r in got))

    def test_split_holds_out_newest_games(self):
        tr, va, he = cf.compute_game_split(100, self.base_cfg(holdout_games=10, val_frac=0.1, seed=1))
        self.assertEqual(he, list(range(90, 100)))
        self.assertEqual((len(tr), len(va)), (81, 9))
        self.assertFalse(set(tr) & set(va) or set(tr) & set(he) or set(va) & set(he))

    def test_metrics_math(self):
        import math
        m = cf.metrics_from_arrays(cf.np.array([1, 2, 5, 9]), cf.np.array([0.0, 1.0, 2.0, 3.0]))
        self.assertEqual((m["top1"], m["top3"], m["top5"]), (0.25, 0.5, 0.75))
        self.assertAlmostEqual(m["perplexity"], math.exp(1.5))


class EncodingParityTests(DepsMixin, unittest.TestCase):
    def test_vocab_and_fixtures_match_repo_encoder(self):
        import common as cm  # scripts/common.py — the reference implementation
        self.assertEqual(cf.ALL_MOVES, cm.ALL_MOVES)
        fixtures = json.loads((ROOT / "tests" / "encoder_fixtures.json").read_text())
        for f in fixtures:
            planes, legal, flipped = cf.encode_position(f["fen"])
            self.assertEqual(flipped, f["flipped"], f["fen"])
            self.assertEqual(cf.np.flatnonzero(planes).tolist(), f["ones"], f["fen"])
            self.assertEqual(sorted(cf.ALL_MOVES[i] for i in legal), sorted(f["legal"]), f["fen"])


class FakeModelEndToEndTests(DepsMixin, unittest.TestCase):
    """train -> benchmark -> (optional) ONNX export with a tiny fake Maia-2."""

    def test_train_benchmark_export_on_cpu(self):
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            raise unittest.SkipTest("torch not installed (runs in Colab / a torch env)")
        cf.torch = torch
        n_moves = len(cf.ALL_MOVES)

        class FakeMaia(nn.Module):
            def __init__(self):
                super().__init__()
                self.chess_cnn = nn.Sequential(nn.Conv2d(18, 8, 3, padding=1), nn.ReLU(), nn.Flatten())
                self.to_patch_embedding = nn.Linear(8 * 64, 32)
                self.pos_embedding = nn.Parameter(torch.zeros(1, 4))
                self.transformer = nn.Sequential(nn.Linear(32, 32), nn.ReLU())
                self.fc_1 = nn.Linear(32, n_moves)
                self.fc_2 = nn.Linear(32, 1)

            def forward(self, boards, elo_self, elo_oppo):
                h = self.transformer(self.to_patch_embedding(self.chess_cnn(boards.float())))
                return self.fc_1(h), None, self.fc_2(h).squeeze(1)

        rng = cf.np.random.default_rng(0)

        def make_split(n, start_game, keep_text=False):
            planes = (rng.random((n, 18, 8, 8)) < 0.03).astype(cf.np.uint8)
            legal = cf.np.full((n, 256), -1, dtype=cf.np.int16)
            move = cf.np.zeros(n, dtype=cf.np.int64)
            for i in range(n):
                mv = int(rng.integers(0, n_moves))
                others = rng.choice(n_moves, size=19, replace=False)
                legal[i, :20] = cf.np.append(others, mv)
                rng.shuffle(legal[i, :20])
                move[i] = mv
            d = dict(planes=planes, move=move, legal=legal,
                     elo_self=cf.np.full(n, 900), elo_oppo=cf.np.full(n, 950),
                     value=rng.choice([-1.0, 0.0, 1.0], size=n).astype(cf.np.float32),
                     ply=rng.integers(0, 80, size=n), game=cf.np.arange(start_game, start_game + n),
                     clock=cf.np.full(n, -1, dtype=cf.np.float32),
                     is_white=rng.random(n) < 0.5, time_class=cf.np.array(["bullet"] * n))
            if keep_text:
                d["fen"] = cf.np.array(["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"] * n)
                d["uci"] = cf.np.array(["e2e4"] * n)
            return d

        splits = {"train": make_split(64, 0), "val": make_split(32, 100),
                  "heldout": make_split(32, 200, keep_text=True)}
        cfg = cf.resolve_config(cf.build_parser().parse_args(
            ["--username", "someone", "--preset", "quick", "--epochs", "1",
             "--batch-size", "16", "--device", "cpu", "--prepare-only"]))
        cfg.update(epochs=1, batch_size=16, bench_stockfish="off", export_onnx=False)
        orig_load, orig_build = cf.load_base, cf.build_maia2
        cf.load_base = lambda c: FakeMaia()
        cf.build_maia2 = lambda: FakeMaia()
        try:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td)
                summary = {"profiles": {"bullet": {"rating": 900, "games": 60, "positions": 64}}}
                clone = cf.train_clone(cfg, splits, summary, out)
                self.assertTrue((out / "best.pt").exists())
                self.assertTrue((out / "train_log.json").exists())
                report = cf.build_benchmark(cfg, clone, splits, summary, out)
                self.assertIn("finetuned", report)
                md = (out / "benchmark.md").read_text()
                self.assertIn("Clone benchmark", md)
                try:
                    import onnx  # noqa: F401
                    import onnxruntime  # noqa: F401
                except ImportError:
                    raise unittest.SkipTest("compiled clone+benchmark OK; onnx missing, export skipped")
                cfg["export_onnx"] = True
                info = cf.export_onnx(cfg, clone, splits, summary, out)
                meta = json.loads(Path(info["meta"]).read_text())
                for key in ("username", "moves", "profiles", "defaultProfile", "eloShift", "selftest"):
                    self.assertIn(key, meta)
                self.assertEqual(len(meta["moves"]), 1880)
                self.assertTrue(meta["selftest"])
        finally:
            cf.load_base, cf.build_maia2 = orig_load, orig_build


class FullNotebookTests(unittest.TestCase):
    """notebooks/colab_full_maia_speed.ipynb: standalone, simple, full-Maia."""

    def test_full_notebook_is_self_contained_and_unfrozen(self):
        path = ROOT / "notebooks" / "colab_full_maia_speed.ipynb"
        nb = json.loads(path.read_text())
        joined = "\n".join("".join(c["source"]) for c in nb["cells"])
        for token in ('"fastfull"', '"--freeze", "none"', "def train_clone",
                      "def build_benchmark", "def export_onnx", "USERNAME"):
            self.assertIn(token, joined)
        self.assertNotIn('if __name__ == "__main__":', joined)  # runner cell calls main()
        for c in nb["cells"]:  # every code cell must at least compile
            if c["cell_type"] == "code":
                compile("".join(c["source"]), "colab_full_maia_speed.ipynb", "exec")


if __name__ == "__main__":
    unittest.main()

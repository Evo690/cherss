"""Fast unit tests for the standalone Maia-2 player-clone pipeline.

Run from the repository root with:
    python -m unittest tests.test_maia2_clone
No network, PyTorch installation, or model download is required for these tests.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import ast
import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import maia2_clone as clone  # noqa: E402


START_TIME = 1735689600  # 2025-01-01 UTC


def synthetic_game(
    index: int,
    *,
    player_white: bool = True,
    time_class: str = "blitz",
    rated: bool = True,
    clock: str = "0:05:00",
) -> dict:
    """A valid, short PGN with chess.com-style API metadata."""
    board = chess.Board()
    sans = []
    for san in ("e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6", "O-O", "Be7"):
        move = board.parse_san(san)
        sans.append(san)
        board.push(move)
    user = "Test_Player"
    opponent = f"opponent_{index}"
    white = user if player_white else opponent
    black = opponent if player_white else user
    date = f"2025.01.{min(index + 1, 28):02d}"
    headers = (
        f'[Event "Live Chess"]\n[Site "Chess.com"]\n[Date "{date}"]\n'
        f'[White "{white}"]\n[Black "{black}"]\n[Result "1-0"]\n'
        '[WhiteElo "1200"]\n[BlackElo "1210"]\n'
    )
    movetext = []
    for ply, san in enumerate(sans):
        if ply % 2 == 0:
            movetext.append(f"{ply // 2 + 1}. {san}")
        else:
            movetext.append(san)
        movetext.append(f"{{[%clk {clock}]}}")
    movetext.append("1-0")
    pgn = headers + "\n" + " ".join(movetext)
    return {
        "uuid": f"game-{index}",
        "url": f"https://www.chess.com/game/live/{index}",
        "end_time": START_TIME + index * 86400,
        "time_class": time_class,
        "time_control": "300",
        "rules": "chess",
        "rated": rated,
        "white": {"username": white, "rating": 1200, "result": "win"},
        "black": {"username": black, "rating": 1210, "result": "loss"},
        "pgn": pgn,
    }


class FakeChessComClient:
    def __init__(self):
        self.calls = []

    def get_json(self, url, allow_not_found=False):
        self.calls.append(url)
        root = "https://api.chess.com/pub/player/test_player"
        if url == root:
            return {
                "username": "Test_Player",
                "url": "https://www.chess.com/member/Test_Player",
            }
        if url == root + "/stats":
            return {
                "chess_blitz": {
                    "last": {"rating": 1234},
                    "record": {"win": 20, "loss": 10, "draw": 2},
                }
            }
        if url == root + "/games/archives":
            return {
                "archives": [
                    f"{root}/games/2025/01",
                    f"{root}/games/2025/02",
                    f"{root}/games/2025/03",
                ]
            }
        month = int(url.rstrip("/").split("/")[-1])
        index = month - 1
        return {"games": [synthetic_game(index)]}


class ConfigTests(unittest.TestCase):
    def test_config_parses_categories_and_rejects_bad_values(self):
        config = clone.CloneConfig.from_mapping(
            {"username": "Test_Player", "time_classes": "blitz, rapid"}
        )
        self.assertEqual(config.time_classes, ("blitz", "rapid"))
        with self.assertRaises(clone.CloneError):
            clone.CloneConfig.from_mapping({"username": "bad/name"})
        with self.assertRaises(clone.CloneError):
            clone.CloneConfig.from_mapping(
                {"username": "player", "time_classes": "chess960"}
            )
        with self.assertRaises(clone.CloneError):
            clone.CloneConfig.from_mapping(
                {"username": "player", "validation_fraction": 0}
            )
        with self.assertRaises(clone.CloneError):
            clone.CloneConfig.from_mapping(
                {"username": "player", "stockfish_positions": 10}
            )

    def test_date_bounds_include_entire_end_day(self):
        start = clone.parse_date("2025-01-02", end=False)
        end = clone.parse_date("2025-01-02", end=True)
        self.assertGreater(end, start)
        self.assertAlmostEqual(end - start, 86399.999999, places=5)


class EncodingAndSplitTests(unittest.TestCase):
    def test_vocabulary_and_canonical_black_encoding(self):
        self.assertEqual(clone.N_MOVES, 1880)
        self.assertEqual(len(set(clone.ALL_MOVES)), 1880)
        black_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
        board, flipped = clone.canonical_board(black_fen)
        self.assertTrue(flipped)
        self.assertEqual(board.turn, chess.WHITE)
        planes, legal, _ = clone.encode_position(black_fen)
        self.assertEqual(planes.shape, (18, 8, 8))
        self.assertTrue(np.all(planes[12] == 1))
        self.assertEqual(len(legal), len(list(board.legal_moves)))
        self.assertEqual(clone.mirror_move("e7e5"), "e2e4")
        self.assertEqual(clone.mirror_move("e1g1"), "e8g8")
        self.assertEqual(clone.elo_to_category(1099), 0)
        self.assertEqual(clone.elo_to_category(1200), 2)
        self.assertEqual(clone.elo_to_category(2000), 10)

    def test_split_is_by_game_and_newest_are_held_out(self):
        train, val, heldout = clone.split_game_indices(8, 2, 0.1, 42)
        self.assertEqual(heldout, [6, 7])
        self.assertFalse(set(train) & set(val))
        self.assertFalse(set(train) & set(heldout))
        self.assertFalse(set(val) & set(heldout))
        self.assertGreaterEqual(len(train), 1)
        self.assertGreaterEqual(len(val), 1)
        small_train, small_val, small_heldout = clone.split_game_indices(3, 25, 0.1, 42)
        self.assertEqual(
            (len(small_train), len(small_val), len(small_heldout)), (1, 1, 1)
        )

    def test_player_only_positions_and_clock_filter(self):
        games = [synthetic_game(i, player_white=i % 2 == 0) for i in range(8)]
        config = clone.CloneConfig.from_mapping(
            {
                "username": "test_player",
                "min_usable_games": 5,
                "holdout_games": 2,
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            splits, summary, _web, _pgn = clone.prepare_dataset(
                games, config, Path(directory)
            )
        self.assertEqual(summary["games"]["heldout"], 2)
        self.assertEqual(
            summary["games"]["train"]
            + summary["games"]["val"]
            + summary["games"]["heldout"],
            8,
        )
        self.assertEqual(
            summary["holdout_urls"][-1], "https://www.chess.com/game/live/7"
        )
        for split in splits.values():
            for index in range(len(split["move"])):
                legal = split["legal"][index]
                self.assertIn(
                    int(split["move"][index]), set(legal[legal >= 0].tolist())
                )
        heldout_games = set(splits["heldout"]["game"].tolist())
        self.assertTrue(heldout_games.isdisjoint(splits["train"]["game"].tolist()))
        self.assertTrue(heldout_games.isdisjoint(splits["val"]["game"].tolist()))
        # A white player contributes plies 0,2,4,6; a black player contributes 1,3,5,7.
        self.assertEqual(
            len(splits["train"]["move"])
            + len(splits["val"]["move"])
            + len(splits["heldout"]["move"]),
            32,
        )

        strict = clone.CloneConfig.from_mapping(
            {
                "username": "test_player",
                "min_usable_games": 3,
                "min_clock_seconds": 10,
            }
        )
        extracted, reason = clone.extract_player_game(
            synthetic_game(0, clock="0:00:05"), "test_player", strict
        )
        self.assertIsNone(extracted)
        self.assertEqual(reason, "no usable player moves")

    def test_date_range_rejects_reversed_interval(self):
        with self.assertRaises(clone.CloneError):
            clone.CloneConfig.from_mapping(
                {
                    "username": "test_player",
                    "start_date": "2025-02-01",
                    "end_date": "2025-01-01",
                }
            )


class DownloadTests(unittest.TestCase):
    def test_download_stops_at_limit_and_caches_selected_games(self):
        config = clone.CloneConfig.from_mapping(
            {
                "username": "test_player",
                "time_classes": "blitz",
                "max_games": 3,
                "refresh_recent_months": 0,
            }
        )
        client = FakeChessComClient()
        with tempfile.TemporaryDirectory() as directory:
            records, profile = clone.download_player_games(
                config, Path(directory), client
            )
            self.assertEqual(len(records), 3)
            self.assertEqual(
                [r["end_time"] for r in records],
                [START_TIME, START_TIME + 86400, START_TIME + 2 * 86400],
            )
            manifest = json.loads(
                (Path(directory) / "download_manifest.json").read_text()
            )
            self.assertEqual(
                manifest["archive_months_scanned"], ["2025-03", "2025-02", "2025-01"]
            )
            self.assertFalse(any(call.endswith("2024/12") for call in client.calls))
            self.assertTrue((Path(directory) / "games.jsonl").exists())
        self.assertEqual(profile["ratings"]["blitz"]["rating"], 1234)

    def test_filter_rejects_variant_unrated_and_other_color(self):
        config = clone.CloneConfig.from_mapping(
            {"username": "test_player", "player_color": "white"}
        )
        self.assertEqual(
            clone.game_filter_reason(
                synthetic_game(0), "test_player", config, None, None
            ),
            None,
        )
        variant = synthetic_game(1)
        variant["rules"] = "chess960"
        self.assertEqual(
            clone.game_filter_reason(variant, "test_player", config, None, None),
            "not standard chess",
        )
        self.assertEqual(
            clone.game_filter_reason(
                synthetic_game(2, rated=False), "test_player", config, None, None
            ),
            "unrated",
        )
        self.assertEqual(
            clone.game_filter_reason(
                synthetic_game(3, player_white=False), "test_player", config, None, None
            ),
            "player color",
        )


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_metrics_and_game_cluster_interval(self):
        games = [synthetic_game(i) for i in range(4)]
        config = clone.CloneConfig.from_mapping(
            {"username": "test_player", "min_usable_games": 3}
        )
        with tempfile.TemporaryDirectory() as directory:
            splits, summary, _web, _pgn = clone.prepare_dataset(
                games, config, Path(directory)
            )
        data = splits["heldout"]
        n = len(data["move"])
        data["elo_self_cat"] = np.zeros(n, dtype=np.int16)
        data["elo_oppo_cat"] = np.zeros(n, dtype=np.int16)
        base_ranks = np.full(n, 4)
        clone_ranks = np.ones(n, dtype=np.int64)
        clone_ranks[::2] = 2
        base_details = {"ranks": base_ranks, "nll": np.full(n, 2.0)}
        clone_details = {"ranks": clone_ranks, "nll": np.full(n, 1.0)}
        report = clone.run_benchmark(
            base_details, clone_details, data, summary, "blitz", config
        )
        self.assertAlmostEqual(report["models"]["base"]["top1"], 0.0)
        self.assertAlmostEqual(report["models"]["clone"]["top1"], 0.5)
        self.assertAlmostEqual(report["clone_minus_base"]["nll_reduction"], 1.0)
        self.assertGreater(report["models"]["clone"]["perplexity"], 0)
        markdown = clone.benchmark_markdown(report)
        self.assertIn("Fine-tuned clone", markdown)
        self.assertIn("not an Elo rating", markdown)
        with tempfile.TemporaryDirectory() as directory:
            clone.write_benchmark_outputs(report, Path(directory))
            self.assertTrue((Path(directory) / "benchmark.json").exists())
            self.assertTrue((Path(directory) / "benchmark.csv").exists())


class NotebookTests(unittest.TestCase):
    def test_self_contained_notebook_is_valid_and_in_sync(self):
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads(
            (root / "notebooks/maia2_player_clone_colab.ipynb").read_text()
        )
        self.assertEqual(notebook["nbformat"], 4)
        cell_ids = [cell["id"] for cell in notebook["cells"]]
        self.assertEqual(len(cell_ids), len(set(cell_ids)))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                if source.startswith("%%writefile"):
                    source = source.split("\n", 1)[1]
                ast.parse(source)
        pipeline_cell = next(
            cell for cell in notebook["cells"] if cell["id"] == "pipeline-source"
        )
        embedded = "".join(pipeline_cell["source"]).split("\n", 1)[1]
        self.assertEqual(embedded, (root / "scripts/maia2_clone.py").read_text())
        self.assertNotIn("YOUR_USER/YOUR_REPO", json.dumps(notebook))


if __name__ == "__main__":
    unittest.main()

"""Tests for model-speed-check.html (repo top directory) and docs/MODEL_USAGE.md.

Run:  python -m unittest tests.test_model_speed_check -v
Stdlib only — no browser or model file needed. (The page's FEN encoder is
verified against tests/encoder_fixtures.json by extracting its JS in Node;
see docs/MODEL_USAGE.md.)
"""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML = ROOT / "model-speed-check.html"
DOCS = ROOT / "docs" / "MODEL_USAGE.md"


class SpeedCheckHtmlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = HTML.read_text(encoding="utf-8")

    def test_single_file_has_all_controls(self):
        for token in ('id="modelFile"', 'id="metaFile"', 'id="profile"', 'id="oppRating"',
                      'id="loadBtn"', 'id="benchBtn"', 'id="downloadBtn"', 'id="benchBody"',
                      'id="envInfo"', 'id="topMoves"'):
            self.assertIn(token, self.html)

    def test_benchmarks_batch_sizes_and_verdict(self):
        self.assertIn("[1, 8, 32]", self.html)
        for token in ("msPerPosition", "positionsPerSec", "runSelfTest", "encodeFen",
                      "Verdict:", "graphOptimizationLevel"):
            self.assertIn(token, self.html)

    def test_ort_pinned_and_local_first(self):
        self.assertIn('const ORT_VERSION = "1.31.1"', self.html)
        self.assertIn('"./public/ort/"', self.html)  # repo-root layout first, then ./ort/, CDN fallback

    def test_embedded_fallback_vocabulary_matches_meta(self):
        m = re.search(r"const DEFAULT_MOVES = (\[.*?\]);", self.html, re.S)
        self.assertIsNotNone(m, "DEFAULT_MOVES array not found / not terminated")
        moves = json.loads(m.group(1))
        meta_moves = json.loads((ROOT / "public" / "model" / "meta.json").read_text())["moves"]
        self.assertEqual(moves, meta_moves)
        self.assertEqual(len(moves), 1880)

    def test_no_build_step_or_local_module_dependencies(self):
        # Single file: the only external fetch is the pinned ORT CDN at runtime.
        self.assertNotIn('src="', self.html)
        self.assertNotIn("type=\"module\" src", self.html)


class ModelUsageDocsTests(unittest.TestCase):
    def test_docs_cover_all_usage_paths(self):
        docs = DOCS.read_text(encoding="utf-8")
        for token in ("best.pt", "model.onnx", "meta.json", "model-speed-check.html",
                      "public/model", "eloShift", "temperature", "T = 1",
                      "boards", "elo_self", "elo_oppo", "policy", "value",
                      "load_finetuned", "Troubleshooting"):
            self.assertIn(token, docs)


if __name__ == "__main__":
    unittest.main()

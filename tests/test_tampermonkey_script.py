"""Tests for tampermonkey/maia-clone-assistant.user.js and docs/TAMPERMONKEY.md.

Run:  python -m unittest tests.test_tampermonkey_script -v
Stdlib only (plus Node, if present, for a syntax check). Key property under
test: the script is READ-ONLY — it reads a board and lists moves; it must
never auto-play or auto-click a move, and must never run on live-game pages.
"""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tampermonkey" / "maia-clone-assistant.user.js"
DOCS = ROOT / "docs" / "TAMPERMONKEY.md"


class TampermonkeyScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.js = SCRIPT.read_text(encoding="utf-8")

    def test_metadata_targets(self):
        for token in ("@match        http://127.0.0.1:*/*",
                      "@match        http://localhost:*/*",
                      "@match        file:///*",
                      "@match        https://www.chess.com/analysis*"):
            self.assertIn(token, self.js)
        # No broad/live Chess.com match patterns.
        self.assertNotIn("@match        https://www.chess.com/*", self.js)
        self.assertNotIn("@match        https://*.chess.com/*", self.js)

    def test_live_game_guard_present(self):
        self.assertIn('location.pathname.startsWith("/analysis")', self.js)
        self.assertIn("isChessCom", self.js)

    def test_no_auto_click_or_auto_play(self):
        # The whole point: suggest only. No synthetic clicks anywhere, and no
        # function that applies the model's move on the user's behalf.
        self.assertNotIn(".click(", self.js)
        self.assertNotIn("cloneMove", self.js)
        self.assertNotIn("autoReply", self.js)
        self.assertIn("never plays or clicks a move for you", self.js)
        self.assertIn("Nothing was played for you", self.js)

    def test_reads_board_and_spits_out_moves(self):
        for token in ("readBoardFromPage", "data-square", "encodeFen",
                      "spitOutMoves", "topMoves", "Read board + spit out moves",
                      "parseFenBoard"):
            self.assertIn(token, self.js)

    def test_model_loading(self):
        for token in ("onnxruntime-web@1.31.1", "InferenceSession.create",
                      "indexedDB", "eloCategory", "mirrorUci"):
            self.assertIn(token, self.js)

    def test_embedded_fallback_vocabulary_matches_meta(self):
        m = re.search(r"const DEFAULT_MOVES = (\[.*?\]);", self.js, re.S)
        self.assertIsNotNone(m)
        moves = json.loads(m.group(1))
        meta_moves = json.loads((ROOT / "public" / "model" / "meta.json").read_text())["moves"]
        self.assertEqual(moves, meta_moves)

    @unittest.skipUnless(shutil.which("node"), "node not available for JS syntax check")
    def test_js_syntax(self):
        proc = subprocess.run(["node", "--check", str(SCRIPT)],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


class TampermonkeyDocsTests(unittest.TestCase):
    def test_docs_cover_install_use_and_limits(self):
        docs = DOCS.read_text(encoding="utf-8")
        for token in ("Tampermonkey", "Load model", "Read board from page",
                      "spit out moves", "never", "analysis", "IndexedDB",
                      "model-speed-check.html"):
            self.assertIn(token, docs)


if __name__ == "__main__":
    unittest.main()

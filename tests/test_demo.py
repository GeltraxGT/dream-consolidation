"""Slice C demo checks: files exist, honest label, self-contained, key ids.

Stdlib only. These tests read the demo as text; they never execute its
JavaScript and never touch the network.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB_INDEX = ROOT / "web" / "index.html"
ROOT_INDEX = ROOT / "index.html"

KEY_IDS = [
    "loading",
    "honest-label",
    "status",
    "phase-detail",
    "run-btn",
    "step-btn",
    "reset-btn",
    "dream-toggle",
    "memory-size",
    "episode-count",
    "prototype-count",
    "accuracy",
    "replayed-count",
    "pruned-count",
    "rehearsed-count",
    "protected-count",
    "context-grid",
    "episode-strip",
    "prototype-list",
    "log-list",
]


class TestDemoFiles(unittest.TestCase):
    def test_web_index_exists(self):
        self.assertTrue(WEB_INDEX.is_file(), "web/index.html must exist")

    def test_root_index_exists_and_links_to_web(self):
        self.assertTrue(ROOT_INDEX.is_file(), "root index.html must exist")
        html = ROOT_INDEX.read_text(encoding="utf-8")
        self.assertIn("web/", html)

    def test_honest_label_present(self):
        html = WEB_INDEX.read_text(encoding="utf-8").lower()
        self.assertIn("in-browser simulation, toy tasks", html)

    def test_no_external_resources(self):
        for path in (WEB_INDEX, ROOT_INDEX):
            html = path.read_text(encoding="utf-8")
            # No absolute http(s) resources of any kind (src/href/url/import).
            self.assertNotRegex(
                html, r"https?://", f"{path.name} must not reference external URLs"
            )
            self.assertNotRegex(html, r"""<script[^>]+src=""")
            self.assertNotRegex(html, r"""<link[^>]+href=["'](?!web/)""")
            self.assertNotRegex(html, r"@import")
            self.assertNotRegex(html, r"url\(\s*['\"]?https?:")

    def test_key_element_ids_present(self):
        html = WEB_INDEX.read_text(encoding="utf-8")
        for element_id in KEY_IDS:
            self.assertIn(f'id="{element_id}"', html, f"missing id={element_id}")

    def test_dream_phases_named_in_words(self):
        html = WEB_INDEX.read_text(encoding="utf-8").lower()
        for word in ("awake", "dreaming", "replay", "prun", "rehears",
                     "prototype", "re-test", "no-dream"):
            self.assertIn(word, html, f"demo must mention {word!r} in words")

    def test_accessibility_hooks(self):
        html = WEB_INDEX.read_text(encoding="utf-8")
        self.assertIn("prefers-reduced-motion", html)
        self.assertIn('aria-live="polite"', html)
        # Status conveyed in words, not colour alone.
        self.assertIn("correct", html)
        self.assertIn("wrong", html)
        self.assertIn("unknown yet", html)
        # Native buttons keep keyboard support; shortcuts documented.
        self.assertGreaterEqual(len(re.findall(r"<button", html)), 3)
        self.assertIn("<kbd>N</kbd>", html)

    def test_loading_state_present(self):
        html = WEB_INDEX.read_text(encoding="utf-8")
        self.assertIn('id="loading"', html)
        self.assertIn("Loading", html)


if __name__ == "__main__":
    unittest.main()
